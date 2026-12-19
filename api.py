import os
import re
import time
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_core import (
    DEFAULT_TEST_SUITE,
    DocumentChunk,
    FixedSizeChunker,
    HuggingFaceEmbedder,
    OpenAIEmbedder,
    RAGPipeline,
    RecursiveCharacterChunker,
    RetrievalEngine,
    SimpleSemanticChunker,
    SwappableVectorStore,
    evaluate_test_queries,
    get_paper_info,
    load_with_pdfplumber,
    load_with_pypdf,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
WEB_DIST_DIR = BASE_DIR / "web" / "dist"

DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="PaperLens — Research Paper Answer Bot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# In-memory app state
# ---------------------------------------------------------------------------
class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.embedder_provider = os.getenv("DEFAULT_EMBEDDING_PROVIDER", "huggingface")
        self.vector_provider = "chroma"
        self.chunk_strategy = "recursive"
        self.loader = "pypdf"
        self.embedder = None
        self.vector_store: Optional[SwappableVectorStore] = None
        self.engine: Optional[RetrievalEngine] = None
        self.pipeline: Optional[RAGPipeline] = None
        self.page_cache: Dict[str, List[DocumentChunk]] = {}
        self.paper_chunk_counts: Dict[str, int] = {}
        self.indexed_full = False
        self.status = "initializing"
        self.last_indexed_at: Optional[str] = None

    def _build_embedder(self, provider: str):
        if provider == "openai" and os.getenv("OPENAI_API_KEY"):
            return OpenAIEmbedder()
        return HuggingFaceEmbedder()

    def _build_chunker(self, strategy: str):
        if strategy == "fixed":
            return FixedSizeChunker(chunk_size=500, chunk_overlap=60)
        if strategy == "semantic":
            return SimpleSemanticChunker(max_chunk_size=900)
        return RecursiveCharacterChunker(chunk_size=850, chunk_overlap=130)

    def _load_pdf_pages(self, filepath: Path, loader: str = "pypdf") -> List[DocumentChunk]:
        if loader == "pdfplumber":
            try:
                return load_with_pdfplumber(str(filepath))
            except Exception:
                return load_with_pypdf(str(filepath))
        return load_with_pypdf(str(filepath))

    def get_pages_for_paper(self, filename: str) -> List[DocumentChunk]:
        if filename in self.page_cache:
            return self.page_cache[filename]
        filepath = DATA_DIR / filename
        if not filepath.exists():
            raise FileNotFoundError(filename)
        pages = self._load_pdf_pages(filepath, loader="pypdf")
        self.page_cache[filename] = pages
        return pages

    def _recompute_chunk_counts(self):
        counts: Dict[str, int] = {}
        if self.vector_store:
            for c in self.vector_store.chunks:
                src = c.metadata.get("source", "")
                if src:
                    counts[src] = counts.get(src, 0) + 1
        self.paper_chunk_counts = counts

    def ensure_initialized(self):
        with self.lock:
            if self.pipeline is not None:
                return
            self.status = "loading"
            self.embedder = self._build_embedder(self.embedder_provider)
            self.vector_store = SwappableVectorStore(
                provider="chroma",
                persist_dir=str(CHROMA_DIR),
                embedder=self.embedder,
                collection_name="research_papers_full",
            )
            existing = self.vector_store.load_existing()
            if existing == 0:
                self._index_all_unlocked(chunk_strategy=self.chunk_strategy, loader=self.loader, reset=False)
            else:
                self._recompute_chunk_counts()
                self.engine = RetrievalEngine(self.vector_store)
                llm_provider = "openai" if os.getenv("OPENAI_API_KEY") else "local"
                self.pipeline = RAGPipeline(self.engine, llm_provider=llm_provider)
                self.indexed_full = True
                self.status = "ready"
                self.last_indexed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def _index_all_unlocked(self, chunk_strategy: str = "recursive", loader: str = "pypdf", reset: bool = True):
        self.status = "indexing"
        self.chunk_strategy = chunk_strategy
        self.loader = loader
        if reset and self.vector_store:
            self.vector_store.reset_collection()

        pdf_files = sorted(f for f in DATA_DIR.iterdir() if f.suffix.lower() == ".pdf")
        chunker = self._build_chunker(chunk_strategy)
        all_chunks: List[DocumentChunk] = []

        for fpath in pdf_files:
            pages = self._load_pdf_pages(fpath, loader=loader)
            self.page_cache[fpath.name] = pages
            chunks = chunker.split_documents(pages)
            all_chunks.extend(chunks)

        if self.vector_store and all_chunks:
            self.vector_store.add_documents(all_chunks)

        self._recompute_chunk_counts()
        self.engine = RetrievalEngine(self.vector_store)
        llm_provider = "openai" if os.getenv("OPENAI_API_KEY") else "local"
        self.pipeline = RAGPipeline(self.engine, llm_provider=llm_provider)
        self.indexed_full = True
        self.status = "ready"
        self.last_indexed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return len(pdf_files), len(all_chunks)

    def reindex(self, chunk_strategy: str = "recursive", loader: str = "pypdf", vector_provider: str = "chroma"):
        with self.lock:
            if vector_provider != self.vector_provider or self.vector_store is None:
                self.vector_provider = vector_provider
                self.embedder = self.embedder or self._build_embedder(self.embedder_provider)
                self.vector_store = SwappableVectorStore(
                    provider=vector_provider,
                    persist_dir=str(CHROMA_DIR),
                    embedder=self.embedder,
                    collection_name="research_papers_full",
                )
            return self._index_all_unlocked(chunk_strategy=chunk_strategy, loader=loader, reset=True)

    def add_single_pdf(self, filepath: Path) -> Dict[str, Any]:
        self.ensure_initialized()
        with self.lock:
            pages = self._load_pdf_pages(filepath, loader=self.loader)
            self.page_cache[filepath.name] = pages
            chunker = self._build_chunker(self.chunk_strategy)
            chunks = chunker.split_documents(pages)
            if self.vector_store and chunks:
                self.vector_store.add_documents(chunks)
            self._recompute_chunk_counts()
            if self.engine:
                self.engine.rebuild_bm25()
            return {"pages": len(pages), "chunks": len(chunks)}


state = AppState()


@app.on_event("startup")
def on_startup():
    # Initialize eagerly so first request is snappy
    state.ensure_initialized()


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: List[ChatMessage] = Field(default_factory=list)
    strategy: str = Field(default="rerank")
    k: int = Field(default=4, ge=1, le=8)
    web_fallback: bool = Field(default=False)
    paper_filter: Optional[str] = Field(default=None)


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(default=4, ge=1, le=8)
    paper_filter: Optional[str] = Field(default=None)


class EvaluateRequest(BaseModel):
    strategy: str = Field(default="rerank")
    queries: Optional[List[Dict[str, Any]]] = None


class ReindexRequest(BaseModel):
    chunk_strategy: str = Field(default="recursive")
    loader: str = Field(default="pypdf")
    vector_provider: str = Field(default="chroma")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def _safe_pdf_path(filename: str) -> Path:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = (DATA_DIR / filename).resolve()
    if path.parent != DATA_DIR.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail="Paper not found")
    return path


def _count_pdf_pages(filepath: Path) -> int:
    try:
        from pypdf import PdfReader
        return len(PdfReader(str(filepath)).pages)
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    state.ensure_initialized()
    pdf_count = len([f for f in DATA_DIR.iterdir() if f.suffix.lower() == ".pdf"])
    chunk_count = len(state.vector_store.chunks) if state.vector_store else 0
    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    return {
        "status": state.status,
        "paper_count": pdf_count,
        "chunk_count": chunk_count,
        "vector_provider": state.vector_provider,
        "chunk_strategy": state.chunk_strategy,
        "embedder": getattr(state.embedder, "name", "unknown"),
        "embedder_fallback": getattr(state.embedder, "using_fallback", False),
        "llm_mode": "openai:gpt-4o-mini" if has_openai else "local-extractive",
        "openai_configured": has_openai,
        "last_indexed_at": state.last_indexed_at,
    }


@app.get("/api/papers")
def list_papers():
    state.ensure_initialized()
    papers = []
    for fpath in sorted(DATA_DIR.iterdir()):
        if fpath.suffix.lower() != ".pdf":
            continue
        info = get_paper_info(fpath.name)
        pages = state.page_cache.get(fpath.name)
        page_count = len(pages) if pages else _count_pdf_pages(fpath)
        info["pages"] = page_count
        info["chunks"] = state.paper_chunk_counts.get(fpath.name, 0)
        info["size_kb"] = round(fpath.stat().st_size / 1024, 1)
        papers.append(info)
    return {"papers": papers, "total": len(papers)}


@app.get("/api/papers/{filename}/page/{page_num}")
def get_paper_page(filename: str, page_num: int):
    _safe_pdf_path(filename)
    try:
        pages = state.get_pages_for_paper(filename)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Paper not found")
    total_pages = len(pages)
    if page_num < 1 or page_num > total_pages:
        raise HTTPException(status_code=404, detail=f"Page {page_num} out of range (1-{total_pages})")
    page_doc = pages[page_num - 1]
    info = get_paper_info(filename)
    return {
        "filename": filename,
        "title": info["title"],
        "authors": info["authors"],
        "year": info["year"],
        "page": page_num,
        "total_pages": total_pages,
        "text": page_doc.page_content,
    }


@app.get("/api/papers/{filename}/pdf")
def serve_pdf(filename: str):
    path = _safe_pdf_path(filename)
    return FileResponse(path, media_type="application/pdf", filename=path.name)


@app.post("/api/papers/upload")
async def upload_paper(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", os.path.basename(file.filename)).lower()
    if not safe_name.endswith(".pdf"):
        safe_name += ".pdf"
    dest = DATA_DIR / safe_name
    content = await file.read()
    if len(content) < 500:
        raise HTTPException(status_code=400, detail="Uploaded PDF appears to be empty or invalid.")
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="PDF exceeds 50MB limit.")

    dest.write_bytes(content)
    try:
        stats = state.add_single_pdf(dest)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to index PDF: {e}")

    info = get_paper_info(safe_name)
    info["pages"] = stats["pages"]
    info["chunks"] = stats["chunks"]
    info["size_kb"] = round(len(content) / 1024, 1)
    return {"paper": info, "indexed": stats}


@app.post("/api/chat")
def chat(req: ChatRequest):
    state.ensure_initialized()
    if not state.pipeline:
        raise HTTPException(status_code=503, detail="RAG pipeline not ready")
    paper_filter = req.paper_filter if req.paper_filter and req.paper_filter != "all" else None
    history = [{"role": m.role, "content": m.content} for m in req.history]
    result = state.pipeline.query(
        question=req.question.strip(),
        strategy=req.strategy,
        k=req.k,
        history=history,
        web_fallback=req.web_fallback,
        paper_filter=paper_filter,
    )
    return result


@app.post("/api/compare")
def compare_strategies(req: CompareRequest):
    state.ensure_initialized()
    if not state.engine:
        raise HTTPException(status_code=503, detail="Retrieval engine not ready")
    paper_filter = req.paper_filter if req.paper_filter and req.paper_filter != "all" else None
    strategies = [
        ("dense", "Dense Cosine", lambda: state.engine.search_dense(req.question, k=req.k, paper_filter=paper_filter)),
        ("mmr", "MMR Diversity", lambda: state.engine.search_mmr(req.question, k=req.k, paper_filter=paper_filter)),
        ("hybrid", "Hybrid (BM25 + Dense)", lambda: state.engine.search_hybrid(req.question, k=req.k, paper_filter=paper_filter)),
        ("rerank", "Cross-Encoder Rerank", lambda: state.engine.search_reranked(req.question, k=req.k, paper_filter=paper_filter)),
    ]
    outputs = []
    for key, label, fn in strategies:
        t0 = time.perf_counter()
        chunks_scored = fn()
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        items = []
        for idx, (chunk, score) in enumerate(chunks_scored):
            snippet_raw = chunk.page_content.replace("\n", " ").strip()
            items.append({
                "rank": idx + 1,
                "title": chunk.metadata.get("title", "Unknown"),
                "source": chunk.metadata.get("source", ""),
                "page": chunk.metadata.get("page", 1),
                "score": round(float(score), 4),
                "snippet": snippet_raw[:220] + ("..." if len(snippet_raw) > 220 else ""),
                "text": chunk.page_content,
            })
        top_score = items[0]["score"] if items else 0.0
        unique_papers = len({it["source"] for it in items})
        outputs.append({
            "strategy": key,
            "label": label,
            "latency_ms": latency_ms,
            "top_score": top_score,
            "unique_papers": unique_papers,
            "results": items,
        })
    return {"question": req.question, "strategies": outputs}


@app.post("/api/evaluate")
def evaluate(req: EvaluateRequest):
    state.ensure_initialized()
    if not state.pipeline:
        raise HTTPException(status_code=503, detail="RAG pipeline not ready")
    test_set = req.queries if req.queries else DEFAULT_TEST_SUITE
    results = evaluate_test_queries(state.pipeline, test_set=test_set, strategy=req.strategy)
    total = len(results)
    refusal_correct = sum(1 for r in results if r["refusal_correct"])
    in_domain = [r for r in results if not r["expected_refusal"]]
    out_domain = [r for r in results if r["expected_refusal"]]
    citation_ok = sum(1 for r in in_domain if r["has_citations"])
    out_refused = sum(1 for r in out_domain if r["is_refusal"])
    avg_latency = round(sum(r["latency_ms"] for r in results) / max(1, total), 1)
    avg_conf = round(sum(r["confidence"] for r in in_domain) / max(1, len(in_domain)), 4)

    return {
        "strategy": req.strategy,
        "summary": {
            "total_queries": total,
            "refusal_accuracy": round((refusal_correct / max(1, total)) * 100, 1),
            "out_of_domain_refusal_rate": round((out_refused / max(1, len(out_domain))) * 100, 1) if out_domain else 100.0,
            "citation_coverage": round((citation_ok / max(1, len(in_domain))) * 100, 1) if in_domain else 100.0,
            "avg_latency_ms": avg_latency,
            "avg_in_domain_confidence": avg_conf,
        },
        "results": results,
    }


@app.post("/api/reindex")
def reindex(req: ReindexRequest):
    t0 = time.perf_counter()
    if req.chunk_strategy not in ("fixed", "recursive", "semantic"):
        raise HTTPException(status_code=400, detail="Invalid chunk_strategy")
    if req.loader not in ("pypdf", "pdfplumber"):
        raise HTTPException(status_code=400, detail="Invalid loader")
    if req.vector_provider not in ("chroma", "faiss"):
        raise HTTPException(status_code=400, detail="Invalid vector_provider")
    papers, chunks = state.reindex(
        chunk_strategy=req.chunk_strategy,
        loader=req.loader,
        vector_provider=req.vector_provider,
    )
    elapsed_sec = round(time.perf_counter() - t0, 2)
    return {
        "papers_indexed": papers,
        "chunks_indexed": chunks,
        "chunk_strategy": req.chunk_strategy,
        "loader": req.loader,
        "vector_provider": req.vector_provider,
        "elapsed_sec": elapsed_sec,
    }


# ---------------------------------------------------------------------------
# Serve built frontend (optional single-server mode)
# ---------------------------------------------------------------------------
if WEB_DIST_DIR.exists():
    assets_dir = WEB_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        target = WEB_DIST_DIR / full_path
        if full_path and target.exists() and target.is_file():
            return FileResponse(target)
        return FileResponse(WEB_DIST_DIR / "index.html")
