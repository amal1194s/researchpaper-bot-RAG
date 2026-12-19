import math
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Cached heavy models (avoid reloading per query)
# ---------------------------------------------------------------------------
_MODEL_CACHE: Dict[str, Any] = {}

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "about", "that", "this", "these", "those", "it", "its", "they", "their",
    "them", "and", "or", "but", "if", "then", "than", "so", "because", "while",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "does", "do", "did", "can", "could", "will", "would", "shall", "should",
    "may", "might", "must", "have", "has", "had", "not", "no", "very", "also",
    "more", "most", "some", "any", "such", "many", "much", "give", "me", "explain",
    "tell", "describe", "paper", "papers", "model", "models", "use", "used", "using",
}

# Rich metadata for curated seminal papers
PAPER_METADATA: Dict[str, Dict[str, Any]] = {
    "attention_is_all_you_need.pdf": {
        "title": "Attention Is All You Need",
        "authors": "Vaswani et al.",
        "year": 2017,
        "arxiv_id": "1706.03762",
        "category": "Architecture",
        "summary": "Introduces the Transformer architecture built purely on self-attention mechanisms, replacing recurrence and convolutions.",
    },
    "gpt3_few_shot.pdf": {
        "title": "Language Models are Few-Shot Learners",
        "authors": "Brown et al.",
        "year": 2020,
        "arxiv_id": "2005.14165",
        "category": "Foundation Models",
        "summary": "Demonstrates that scaling autoregressive language models (GPT-3, 175B) unlocks strong in-context few-shot learning.",
    },
    "rag_lewis.pdf": {
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "authors": "Lewis et al.",
        "year": 2020,
        "arxiv_id": "2005.11401",
        "category": "RAG",
        "summary": "Combines parametric seq2seq memory with non-parametric dense retrieval over Wikipedia for grounded generation.",
    },
    "lora.pdf": {
        "title": "LoRA: Low-Rank Adaptation of Large Language Models",
        "authors": "Hu et al.",
        "year": 2021,
        "arxiv_id": "2106.09685",
        "category": "Fine-Tuning",
        "summary": "Freezes pre-trained weights and injects trainable low-rank matrices into Transformer layers to slash fine-tuning cost.",
    },
    "chain_of_thought.pdf": {
        "title": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
        "authors": "Wei et al.",
        "year": 2022,
        "arxiv_id": "2201.11903",
        "category": "Reasoning",
        "summary": "Shows that prompting with intermediate reasoning steps significantly improves arithmetic, commonsense, and symbolic reasoning.",
    },
    "instruct_gpt.pdf": {
        "title": "Training Language Models to Follow Instructions with Human Feedback",
        "authors": "Ouyang et al.",
        "year": 2022,
        "arxiv_id": "2203.02155",
        "category": "Alignment",
        "summary": "Aligns GPT-3 to user intent via supervised fine-tuning and RLHF (PPO), forming the blueprint for InstructGPT.",
    },
    "rlhf_christiano.pdf": {
        "title": "Deep Reinforcement Learning from Human Preferences",
        "authors": "Christiano et al.",
        "year": 2017,
        "arxiv_id": "1706.03741",
        "category": "Alignment",
        "summary": "Trains deep RL agents from human pairwise comparisons instead of hand-engineered reward functions.",
    },
    "qlora.pdf": {
        "title": "QLoRA: Efficient Finetuning of Quantized LLMs",
        "authors": "Dettmers et al.",
        "year": 2023,
        "arxiv_id": "2305.14314",
        "category": "Fine-Tuning",
        "summary": "Introduces 4-bit NormalFloat (NF4), double quantization, and paged optimizers to fine-tune 65B models on a single GPU.",
    },
}


# Base Data Model
@dataclass
class DocumentChunk:
    page_content: str
    metadata: Dict[str, Any]
    chunk_id: Optional[str] = None


def clean_pdf_text(text: str) -> str:
    """Clean common PDF extraction artifacts (ligatures, hyphenated line wraps, noisy whitespace)."""
    if not text:
        return ""
    text = text.replace("\x00", "")
    # Expand common typographic ligatures from academic LaTeX PDFs
    for lig, plain in (("\ufb00", "ff"), ("\ufb01", "fi"), ("\ufb02", "fl"), ("\ufb03", "ffi"), ("\ufb04", "ffl")):
        text = text.replace(lig, plain)
    # Join words broken across lines: "multi-\nhead" -> "multi-head" (or drop hyphen for plain wraps)
    text = re.sub(r"([a-zA-Z])-\n([a-zA-Z])", r"\1\2", text)
    # Normalize runs of spaces/tabs while preserving paragraph breaks
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _sigmoid(x: float) -> float:
    x = max(min(x, 20.0), -20.0)
    return 1.0 / (1.0 + math.exp(-x))


def _tokenize_keywords(text: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-']{1,}", text.lower())
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


def _get_hf_model(model_name: str):
    key = f"st::{model_name}"
    if key not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer
        _MODEL_CACHE[key] = SentenceTransformer(model_name)
    return _MODEL_CACHE[key]


def _get_cross_encoder(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    key = f"ce::{model_name}"
    if key not in _MODEL_CACHE:
        from sentence_transformers import CrossEncoder
        _MODEL_CACHE[key] = CrossEncoder(model_name)
    return _MODEL_CACHE[key]


# ---------------------------------------------------------------------------
# 1. Data Collection & Loading
# ---------------------------------------------------------------------------

def get_paper_title_from_filename(filename: str) -> str:
    basename = os.path.basename(filename)
    if basename in PAPER_METADATA:
        return PAPER_METADATA[basename]["title"]
    return basename.replace(".pdf", "").replace("_", " ").replace("-", " ").title()


def get_paper_info(filename: str) -> Dict[str, Any]:
    basename = os.path.basename(filename)
    meta = PAPER_METADATA.get(basename, {})
    return {
        "filename": basename,
        "title": meta.get("title", get_paper_title_from_filename(basename)),
        "authors": meta.get("authors", "Uploaded Paper"),
        "year": meta.get("year"),
        "arxiv_id": meta.get("arxiv_id"),
        "category": meta.get("category", "Uploaded"),
        "summary": meta.get("summary", "User-uploaded research paper PDF indexed into the local corpus."),
    }


def load_with_pypdf(filepath: str) -> List[DocumentChunk]:
    """Load PDF using pypdf / PyPDFLoader logic."""
    from pypdf import PdfReader
    chunks = []
    reader = PdfReader(filepath)
    title = get_paper_title_from_filename(filepath)
    basename = os.path.basename(filepath)

    for idx, page in enumerate(reader.pages):
        raw_text = page.extract_text() or ""
        text = clean_pdf_text(raw_text)
        if text:
            chunks.append(DocumentChunk(
                page_content=text,
                metadata={
                    "source": basename,
                    "title": title,
                    "page": idx + 1,
                    "loader": "PyPDF",
                },
            ))
    return chunks


def load_with_pdfplumber(filepath: str) -> List[DocumentChunk]:
    """Load PDF using pdfplumber logic."""
    import pdfplumber
    chunks = []
    title = get_paper_title_from_filename(filepath)
    basename = os.path.basename(filepath)

    with pdfplumber.open(filepath) as pdf:
        for idx, page in enumerate(pdf.pages):
            raw_text = page.extract_text() or ""
            text = clean_pdf_text(raw_text)
            if text:
                chunks.append(DocumentChunk(
                    page_content=text,
                    metadata={
                        "source": basename,
                        "title": title,
                        "page": idx + 1,
                        "loader": "PDFPlumber",
                    },
                ))
    return chunks


def compare_loaders(filepath: str) -> Dict[str, Any]:
    """Compares PyPDF vs PDFPlumber extraction quality and execution time."""
    start_py = time.time()
    pypdf_docs = load_with_pypdf(filepath)
    pypdf_time = time.time() - start_py
    pypdf_chars = sum(len(d.page_content) for d in pypdf_docs)

    start_pl = time.time()
    plumber_docs = load_with_pdfplumber(filepath)
    plumber_time = time.time() - start_pl
    plumber_chars = sum(len(d.page_content) for d in plumber_docs)

    return {
        "file": os.path.basename(filepath),
        "pypdf": {
            "pages": len(pypdf_docs),
            "char_count": pypdf_chars,
            "extraction_time_sec": round(pypdf_time, 4),
            "sample_snippet": pypdf_docs[0].page_content[:300] if pypdf_docs else "",
        },
        "pdfplumber": {
            "pages": len(plumber_docs),
            "char_count": plumber_chars,
            "extraction_time_sec": round(plumber_time, 4),
            "sample_snippet": plumber_docs[0].page_content[:300] if plumber_docs else "",
        },
    }


# ---------------------------------------------------------------------------
# 2. Chunking Strategies
# ---------------------------------------------------------------------------

class FixedSizeChunker:
    """Fixed-size character chunker with overlap."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = min(chunk_overlap, max(0, chunk_size - 1))

    def split_documents(self, docs: List[DocumentChunk]) -> List[DocumentChunk]:
        chunks = []
        for doc in docs:
            text = doc.page_content
            start = 0
            sub_id = 0
            while start < len(text):
                end = start + self.chunk_size
                chunk_text = text[start:end].strip()
                if chunk_text:
                    meta = dict(doc.metadata)
                    meta["chunk_strategy"] = "fixed"
                    meta["chunk_sub_id"] = sub_id
                    cid = f"{meta.get('source', 'doc')}__p{meta.get('page', 0)}__f{sub_id}"
                    chunks.append(DocumentChunk(page_content=chunk_text, metadata=meta, chunk_id=cid))
                start += self.chunk_size - self.chunk_overlap
                sub_id += 1
        return chunks


class RecursiveCharacterChunker:
    """Recursive character text splitter prioritizing natural boundaries with overlap."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120):
        self.chunk_size = chunk_size
        self.chunk_overlap = min(chunk_overlap, max(0, chunk_size // 2))
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def _split_recursive(self, text: str, sep_idx: int = 0) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []
        if sep_idx >= len(self.separators):
            step = max(1, self.chunk_size - self.chunk_overlap)
            return [text[i:i + self.chunk_size] for i in range(0, len(text), step)]

        sep = self.separators[sep_idx]
        if sep == "":
            step = max(1, self.chunk_size - self.chunk_overlap)
            return [text[i:i + self.chunk_size] for i in range(0, len(text), step)]

        parts = text.split(sep)
        if len(parts) == 1:
            return self._split_recursive(text, sep_idx + 1)

        # Recurse on any individual part that still exceeds chunk_size
        refined_parts: List[str] = []
        for p in parts:
            if not p:
                continue
            if len(p) > self.chunk_size:
                refined_parts.extend(self._split_recursive(p, sep_idx + 1))
            else:
                refined_parts.append(p)

        # Merge small pieces up to chunk_size with overlap
        chunks: List[str] = []
        current = ""
        for part in refined_parts:
            joiner = sep if current else ""
            if len(current) + len(joiner) + len(part) <= self.chunk_size:
                current = current + joiner + part
            else:
                if current.strip():
                    chunks.append(current.strip())
                if self.chunk_overlap > 0 and current:
                    tail = current[-self.chunk_overlap:].lstrip()
                    # Prefer starting overlap on a word boundary
                    space_idx = tail.find(" ")
                    if 0 < space_idx < len(tail) - 10:
                        tail = tail[space_idx + 1:]
                    candidate = f"{tail}{sep}{part}" if tail else part
                    if len(candidate) <= self.chunk_size:
                        current = candidate
                    else:
                        current = part
                else:
                    current = part
        if current.strip():
            chunks.append(current.strip())
        return chunks

    def split_documents(self, docs: List[DocumentChunk]) -> List[DocumentChunk]:
        chunks = []
        for doc in docs:
            sub_splits = self._split_recursive(doc.page_content)
            for idx, split_text in enumerate(sub_splits):
                if split_text.strip():
                    meta = dict(doc.metadata)
                    meta["chunk_strategy"] = "recursive"
                    meta["chunk_sub_id"] = idx
                    cid = f"{meta.get('source', 'doc')}__p{meta.get('page', 0)}__r{idx}"
                    chunks.append(DocumentChunk(page_content=split_text.strip(), metadata=meta, chunk_id=cid))
        return chunks


class SimpleSemanticChunker:
    """Group paragraphs based on size limits and natural breaks."""

    def __init__(self, max_chunk_size: int = 900):
        self.max_chunk_size = max_chunk_size

    def split_documents(self, docs: List[DocumentChunk]) -> List[DocumentChunk]:
        chunks = []
        for doc in docs:
            paragraphs = doc.page_content.split("\n\n")
            curr_chunk = ""
            sub_id = 0
            for p in paragraphs:
                if len(curr_chunk) + len(p) <= self.max_chunk_size:
                    curr_chunk += ("\n\n" if curr_chunk else "") + p
                else:
                    if curr_chunk:
                        meta = dict(doc.metadata)
                        meta["chunk_strategy"] = "semantic"
                        meta["chunk_sub_id"] = sub_id
                        cid = f"{meta.get('source', 'doc')}__p{meta.get('page', 0)}__s{sub_id}"
                        chunks.append(DocumentChunk(page_content=curr_chunk.strip(), metadata=meta, chunk_id=cid))
                        sub_id += 1
                    curr_chunk = p
            if curr_chunk:
                meta = dict(doc.metadata)
                meta["chunk_strategy"] = "semantic"
                meta["chunk_sub_id"] = sub_id
                cid = f"{meta.get('source', 'doc')}__p{meta.get('page', 0)}__s{sub_id}"
                chunks.append(DocumentChunk(page_content=curr_chunk.strip(), metadata=meta, chunk_id=cid))
        return chunks


# ---------------------------------------------------------------------------
# 3. Embeddings Wrappers
# ---------------------------------------------------------------------------

class BaseEmbedder:
    name: str = "base"

    def embed_query(self, text: str) -> List[float]:
        raise NotImplementedError

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError


class HuggingFaceEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.name = model_name
        self.model = None
        self.using_fallback = False
        try:
            self.model = _get_hf_model(model_name)
        except Exception:
            self.using_fallback = True

    def _hash_embed(self, text: str) -> List[float]:
        import hashlib
        import numpy as np
        vec = np.zeros(384, dtype=np.float32)
        for word in text.lower().split():
            digest = hashlib.md5(word.encode("utf-8")).hexdigest()
            idx = int(digest, 16) % 384
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        return (vec / (norm if norm > 0 else 1.0)).tolist()

    def embed_query(self, text: str) -> List[float]:
        if self.model is not None:
            return self.model.encode(text, convert_to_numpy=True, normalize_embeddings=True).tolist()
        return self._hash_embed(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if self.model is not None:
            return self.model.encode(
                texts,
                convert_to_numpy=True,
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()
        return [self._hash_embed(t) for t in texts]


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "text-embedding-3-small", api_key: Optional[str] = None):
        self.model_name = model_name
        self.name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._fallback: Optional[HuggingFaceEmbedder] = None
        if self.api_key:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None
            self._fallback = HuggingFaceEmbedder()

    def embed_query(self, text: str) -> List[float]:
        if not self.client:
            return self._fallback.embed_query(text)
        res = self.client.embeddings.create(input=[text], model=self.model_name)
        return res.data[0].embedding

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if not self.client:
            return self._fallback.embed_documents(texts)
        all_embs: List[List[float]] = []
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            res = self.client.embeddings.create(input=texts[i:i + batch_size], model=self.model_name)
            all_embs.extend([item.embedding for item in res.data])
        return all_embs


# ---------------------------------------------------------------------------
# 4. Swappable Vector Store Abstraction (ChromaDB + FAISS)
# ---------------------------------------------------------------------------

class SwappableVectorStore:
    def __init__(
        self,
        provider: str = "chroma",
        persist_dir: str = "./chroma_db",
        embedder: Optional[BaseEmbedder] = None,
        collection_name: str = "research_papers",
    ):
        self.provider = provider
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedder = embedder or HuggingFaceEmbedder()
        self.chunks: List[DocumentChunk] = []
        self.embeddings: List[List[float]] = []
        self.chroma_client = None
        self.chroma_collection = None
        self.faiss_index = None

    def _ensure_chroma(self):
        if self.chroma_collection is None:
            import chromadb
            os.makedirs(self.persist_dir, exist_ok=True)
            self.chroma_client = chromadb.PersistentClient(path=self.persist_dir)
            self.chroma_collection = self.chroma_client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self.chroma_collection

    def load_existing(self) -> int:
        """Load already-persisted documents from ChromaDB into memory for BM25/hybrid search."""
        if self.provider != "chroma":
            return 0
        col = self._ensure_chroma()
        count = col.count()
        if count == 0:
            return 0
        data = col.get(include=["documents", "metadatas"])
        self.chunks = []
        ids = data.get("ids", [])
        docs = data.get("documents", [])
        metas = data.get("metadatas", [])
        for cid, doc_str, meta in zip(ids, docs, metas):
            if doc_str:
                self.chunks.append(DocumentChunk(page_content=doc_str, metadata=meta or {}, chunk_id=cid))
        return len(self.chunks)

    def reset_collection(self):
        """Delete existing persisted Chroma collection or reset FAISS index."""
        self.chunks = []
        self.embeddings = []
        if self.provider == "chroma":
            import chromadb
            os.makedirs(self.persist_dir, exist_ok=True)
            self.chroma_client = chromadb.PersistentClient(path=self.persist_dir)
            try:
                self.chroma_client.delete_collection(self.collection_name)
            except Exception:
                pass
            self.chroma_collection = self.chroma_client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        elif self.provider == "faiss":
            self.faiss_index = None

    def add_documents(self, chunks: List[DocumentChunk]):
        if not chunks:
            return
        start_idx = len(self.chunks)
        texts = [c.page_content for c in chunks]
        embeddings = self.embedder.embed_documents(texts)

        ids = [c.chunk_id or f"doc_{start_idx + i}" for i, c in enumerate(chunks)]
        for c, cid in zip(chunks, ids):
            c.chunk_id = cid

        self.chunks.extend(chunks)
        self.embeddings.extend(embeddings)

        if self.provider == "chroma":
            col = self._ensure_chroma()
            metadatas = [c.metadata for c in chunks]
            batch_size = 400
            for i in range(0, len(chunks), batch_size):
                end = i + batch_size
                col.upsert(
                    ids=ids[i:end],
                    documents=texts[i:end],
                    embeddings=embeddings[i:end],
                    metadatas=metadatas[i:end],
                )
        elif self.provider == "faiss":
            import faiss
            import numpy as np
            emb_np = np.array(embeddings, dtype=np.float32)
            faiss.normalize_L2(emb_np)
            if self.faiss_index is None:
                dim = emb_np.shape[1]
                self.faiss_index = faiss.IndexFlatIP(dim)
            self.faiss_index.add(emb_np)

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        paper_filter: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        if not self.chunks:
            return []
        q_emb = self.embedder.embed_query(query)
        if self.provider == "chroma":
            col = self._ensure_chroma()
            count = col.count()
            if count == 0:
                return []
            where = {"source": paper_filter} if paper_filter else None
            n_results = min(max(1, k), count)
            try:
                res = col.query(
                    query_embeddings=[q_emb],
                    n_results=n_results,
                    where=where,
                )
            except Exception:
                # If filtered count < n_results or filter edge case
                return []
            results: List[Tuple[DocumentChunk, float]] = []
            if res and res["documents"] and res["documents"][0]:
                ids_list = res.get("ids", [[]])[0]
                for idx_r, (doc_str, meta, dist) in enumerate(
                    zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
                ):
                    # Works for both cosine distance [0,2] and L2 distance
                    space = (col.metadata or {}).get("hnsw:space", "l2")
                    if space == "cosine":
                        sim = max(0.0, min(1.0, 1.0 - float(dist)))
                    else:
                        sim = 1.0 / (1.0 + max(0.0, float(dist)))
                    cid = ids_list[idx_r] if idx_r < len(ids_list) else None
                    results.append((DocumentChunk(page_content=doc_str, metadata=meta or {}, chunk_id=cid), round(sim, 4)))
            return results
        elif self.provider == "faiss":
            import faiss
            import numpy as np
            if self.faiss_index is None:
                return []
            q_np = np.array([q_emb], dtype=np.float32)
            faiss.normalize_L2(q_np)
            fetch = len(self.chunks) if paper_filter else min(max(1, k), len(self.chunks))
            scores, indices = self.faiss_index.search(q_np, fetch)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if 0 <= idx < len(self.chunks):
                    chunk = self.chunks[idx]
                    if paper_filter and chunk.metadata.get("source") != paper_filter:
                        continue
                    sim = max(0.0, min(1.0, float(score)))
                    results.append((chunk, round(sim, 4)))
                    if len(results) >= k:
                        break
            return results
        return []


# ---------------------------------------------------------------------------
# 5. Multi-Strategy Retrieval Engines (Dense, MMR, Hybrid BM25, Reranker)
# ---------------------------------------------------------------------------

class RetrievalEngine:
    def __init__(self, vector_store: SwappableVectorStore):
        self.vector_store = vector_store
        self.bm25 = None
        self.rebuild_bm25()

    def rebuild_bm25(self):
        if self.vector_store.chunks:
            from rank_bm25 import BM25Okapi
            corpus = [re.findall(r"[a-zA-Z0-9]+", c.page_content.lower()) for c in self.vector_store.chunks]
            self.bm25 = BM25Okapi(corpus)
        else:
            self.bm25 = None

    def _init_bm25(self):
        self.rebuild_bm25()

    def search_dense(
        self,
        query: str,
        k: int = 4,
        paper_filter: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        return self.vector_store.similarity_search(query, k=k, paper_filter=paper_filter)

    def search_mmr(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.7,
        paper_filter: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Maximal Marginal Relevance to balance relevance and diversity."""
        candidates = self.vector_store.similarity_search(query, k=fetch_k, paper_filter=paper_filter)
        if not candidates:
            return []

        selected = [candidates[0]]
        unselected = candidates[1:]
        word_sets = {id(c[0]): set(c[0].page_content.lower().split()) for c in candidates}

        while len(selected) < min(k, len(candidates)) and unselected:
            best_score = -999.0
            best_idx = 0
            for idx, (cand_chunk, cand_sim) in enumerate(unselected):
                c_words = word_sets[id(cand_chunk)]
                max_sim_selected = max(
                    len(c_words & word_sets[id(s[0])]) / max(1, len(c_words | word_sets[id(s[0])]))
                    for s in selected
                )
                mmr_score = lambda_mult * cand_sim - (1 - lambda_mult) * max_sim_selected
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx
            selected.append(unselected.pop(best_idx))
        return selected

    def search_hybrid(
        self,
        query: str,
        k: int = 4,
        alpha: float = 0.55,
        paper_filter: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Hybrid BM25 Lexical + Dense Vector Retrieval."""
        if not self.vector_store.chunks:
            return []
        if self.bm25 is None:
            self.rebuild_bm25()

        tokenized_q = re.findall(r"[a-zA-Z0-9]+", query.lower())
        bm25_scores = self.bm25.get_scores(tokenized_q)
        max_bm25 = float(max(bm25_scores)) if len(bm25_scores) and max(bm25_scores) > 0 else 1.0

        # Retrieve top dense candidates (capped for speed)
        pool_k = min(len(self.vector_store.chunks), max(60, k * 10))
        dense_results = self.vector_store.similarity_search(query, k=pool_k, paper_filter=paper_filter)
        dense_dict: Dict[str, float] = {}
        for chunk, score in dense_results:
            key = chunk.chunk_id or chunk.page_content[:120]
            dense_dict[key] = score

        hybrid_scores: List[Tuple[DocumentChunk, float]] = []
        for idx, chunk in enumerate(self.vector_store.chunks):
            if paper_filter and chunk.metadata.get("source") != paper_filter:
                continue
            lex_score = float(bm25_scores[idx]) / max_bm25
            key = chunk.chunk_id or chunk.page_content[:120]
            vec_score = dense_dict.get(key, 0.0)
            if lex_score == 0.0 and vec_score == 0.0:
                continue
            combined = (1.0 - alpha) * lex_score + alpha * vec_score
            hybrid_scores.append((chunk, round(combined, 4)))

        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        return hybrid_scores[:k]

    def search_reranked(
        self,
        query: str,
        k: int = 4,
        top_n_fetch: int = 16,
        paper_filter: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Cross-Encoder Reranker over top hybrid candidate chunks (scores normalized to 0..1)."""
        candidates = self.search_hybrid(query, k=top_n_fetch, paper_filter=paper_filter)
        if not candidates:
            return []

        try:
            model = _get_cross_encoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            pairs = [[query, c[0].page_content] for c in candidates]
            logits = model.predict(pairs)

            reranked = []
            for logit, cand in zip(logits, candidates):
                norm_score = _sigmoid(float(logit))
                reranked.append((cand[0], round(norm_score, 4)))
            reranked.sort(key=lambda x: x[1], reverse=True)
            return reranked[:k]
        except Exception:
            return candidates[:k]


# ---------------------------------------------------------------------------
# 6. Corrective Web Search Fallback (DuckDuckGo)
# ---------------------------------------------------------------------------

def web_search_fallback(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Run a live DuckDuckGo search when local papers lack sufficient context."""
    try:
        from duckduckgo_search import DDGS
        results: List[Dict[str, str]] = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                })
        return results
    except Exception:
        return []


# ---------------------------------------------------------------------------
# 7. RAG Pipeline & Refusal Logic
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = """You are an expert AI Research Assistant answering questions strictly based on provided paper excerpts.

STRICT INSTRUCTIONS:
1. Answer the question ONLY using factual information from the Context below.
2. If the answer cannot be determined from the provided context, state explicitly: "I don't know based on the provided papers." Do NOT use outside knowledge or hallucinate.
3. Cite supporting sources inline using bracket numbers matching the Source labels, e.g. [1], [2], [3].
4. Write a concise, well-structured answer in plain prose or short bullet points.

{history_block}CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""


class RAGPipeline:
    def __init__(self, retrieval_engine: RetrievalEngine, llm_provider: str = "openai", api_key: Optional[str] = None):
        self.retriever = retrieval_engine
        self.llm_provider = llm_provider
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

    def format_context(self, chunks_with_scores: List[Tuple[DocumentChunk, float]]) -> str:
        ctx_parts = []
        for idx, (chunk, score) in enumerate(chunks_with_scores):
            title = chunk.metadata.get("title", "Unknown Paper")
            page = chunk.metadata.get("page", "?")
            ctx_parts.append(f"[{idx + 1}] Source: '{title}', Page {page} (score={score})\n{chunk.page_content}")
        return "\n\n---\n\n".join(ctx_parts)

    def _format_history(self, history: Optional[List[Dict[str, str]]]) -> str:
        if not history:
            return ""
        lines = []
        for msg in history[-6:]:
            role = msg.get("role", "user").capitalize()
            content = (msg.get("content") or "").strip()
            if content:
                lines.append(f"{role}: {content[:500]}")
        if not lines:
            return ""
        return "CONVERSATION HISTORY:\n" + "\n".join(lines) + "\n\n"

    def _should_refuse(
        self,
        question: str,
        chunks_scored: List[Tuple[DocumentChunk, float]],
        strategy: str,
    ) -> bool:
        if not chunks_scored:
            return True
        max_score = max(s for _, s in chunks_scored)
        min_thresh = 0.22 if strategy == "rerank" else 0.20
        if max_score < min_thresh:
            return True

        # Check keyword grounding in top chunks to catch clearly out-of-domain queries
        q_keywords = _tokenize_keywords(question)
        if q_keywords:
            combined_text = " ".join(c.page_content.lower() for c, _ in chunks_scored[:4])
            hits = sum(1 for kw in q_keywords if kw in combined_text)
            if hits == 0 and max_score < (0.65 if strategy == "rerank" else 0.50):
                return True
        return False

    def query(
        self,
        question: str,
        strategy: str = "rerank",
        k: int = 4,
        history: Optional[List[Dict[str, str]]] = None,
        web_fallback: bool = False,
        paper_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        # 1. Retrieve chunks based on strategy
        if strategy == "dense":
            chunks_scored = self.retriever.search_dense(question, k=k, paper_filter=paper_filter)
        elif strategy == "mmr":
            chunks_scored = self.retriever.search_mmr(question, k=k, paper_filter=paper_filter)
        elif strategy == "hybrid":
            chunks_scored = self.retriever.search_hybrid(question, k=k, paper_filter=paper_filter)
        else:
            strategy = "rerank"
            chunks_scored = self.retriever.search_reranked(question, k=k, paper_filter=paper_filter)

        max_score = round(max((s for _, s in chunks_scored), default=0.0), 4)
        low_confidence = self._should_refuse(question, chunks_scored, strategy)

        context_str = self.format_context(chunks_scored)
        history_block = self._format_history(history)
        prompt = PROMPT_TEMPLATE.format(
            history_block=history_block,
            context=context_str,
            question=question,
        )

        # 2. Generate answer
        llm_mode = "local-extractive"
        if low_confidence:
            answer_text = "I don't know based on the provided papers."
            refusal = True
        elif self.api_key and self.llm_provider == "openai":
            try:
                from openai import OpenAI
                client = OpenAI(api_key=self.api_key)
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                )
                answer_text = (response.choices[0].message.content or "").strip()
                llm_mode = "openai:gpt-4o-mini"
                refusal = "don't know" in answer_text.lower() or "cannot be determined" in answer_text.lower()
            except Exception:
                answer_text = self._fallback_llm(question, chunks_scored)
                refusal = "don't know" in answer_text.lower()
        else:
            answer_text = self._fallback_llm(question, chunks_scored)
            refusal = "don't know" in answer_text.lower()

        # 3. Optional corrective web fallback when local corpus refuses
        web_sources: List[Dict[str, str]] = []
        if refusal and web_fallback:
            web_sources = web_search_fallback(question, max_results=3)

        # 4. Build rich source list
        sources = []
        for idx, (chunk, score) in enumerate(chunks_scored):
            snippet_raw = chunk.page_content.replace("\n", " ").strip()
            snippet = snippet_raw[:280] + ("..." if len(snippet_raw) > 280 else "")
            sources.append({
                "index": idx + 1,
                "title": chunk.metadata.get("title", "Unknown Paper"),
                "source": chunk.metadata.get("source", ""),
                "page": chunk.metadata.get("page", 1),
                "snippet": snippet,
                "text": chunk.page_content,
                "score": round(float(score), 4),
                "chunk_id": chunk.chunk_id,
            })

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "question": question,
            "answer": answer_text,
            "strategy": strategy,
            "sources": sources,
            "web_sources": web_sources,
            "refusal": refusal,
            "confidence": max_score,
            "llm_mode": llm_mode,
            "latency_ms": latency_ms,
        }

    def _fallback_llm(self, question: str, chunks_scored: List[Tuple[DocumentChunk, float]]) -> str:
        """Extractive local synthesizer selecting the best-matching sentences with inline [N] citations."""
        if not chunks_scored:
            return "I don't know based on the provided papers."

        q_keywords = set(_tokenize_keywords(question))
        candidate_sentences: List[Tuple[float, int, str]] = []
        seen_norm = set()

        for idx, (chunk, chunk_score) in enumerate(chunks_scored[:4]):
            text = re.sub(r"\s+", " ", chunk.page_content).strip()
            # Split cleanly on sentence boundaries
            sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text)
            for s in sentences:
                s_clean = s.strip()
                if len(s_clean) < 45 or len(s_clean) > 360:
                    continue
                # Skip noisy table-of-numbers / citation-only lines
                alpha_ratio = sum(c.isalpha() for c in s_clean) / max(1, len(s_clean))
                if alpha_ratio < 0.65:
                    continue
                norm = re.sub(r"[^a-z0-9]+", " ", s_clean.lower()).strip()
                if norm in seen_norm:
                    continue
                seen_norm.add(norm)

                s_words = set(_tokenize_keywords(s_clean))
                overlap = len(q_keywords & s_words) / max(1, len(q_keywords)) if q_keywords else 0.0
                score = (overlap * 2.0) + (chunk_score * 1.2)
                candidate_sentences.append((score, idx + 1, s_clean))

        if not candidate_sentences:
            top_chunk = chunks_scored[0][0]
            snippet = re.sub(r"\s+", " ", top_chunk.page_content).strip()[:340]
            return f"{snippet}... [1]"

        candidate_sentences.sort(key=lambda x: x[0], reverse=True)
        chosen: List[Tuple[int, str]] = []
        used_sources: Dict[int, int] = {}
        for _, src_idx, sent in candidate_sentences:
            if used_sources.get(src_idx, 0) >= 2:
                continue
            chosen.append((src_idx, sent))
            used_sources[src_idx] = used_sources.get(src_idx, 0) + 1
            if len(chosen) >= 4:
                break

        # Group smoothly into readable prose with inline citation markers
        parts = []
        for src_idx, sent in chosen:
            sent_end = sent if sent.endswith((".", "!", "?")) else sent + "."
            parts.append(f"{sent_end} [{src_idx}]")

        # Put first two sentences in paragraph 1, remainder in paragraph 2 if 4 chosen
        if len(parts) >= 3:
            return " ".join(parts[:2]) + "\n\n" + " ".join(parts[2:])
        return " ".join(parts)


# ---------------------------------------------------------------------------
# 8. Evaluation & Benchmark Matrix
# ---------------------------------------------------------------------------

DEFAULT_TEST_SUITE: List[Dict[str, Any]] = [
    {"question": "What is the key structural component of the Transformer model?", "expected_refusal": False},
    {"question": "How does LoRA reduce trainable parameters in LLMs?", "expected_refusal": False},
    {"question": "What is the main objective of Retrieval-Augmented Generation (RAG)?", "expected_refusal": False},
    {"question": "How does Chain-of-Thought prompting improve complex reasoning?", "expected_refusal": False},
    {"question": "What is QLoRA and how does 4-bit NormalFloat work?", "expected_refusal": False},
    {"question": "How does InstructGPT use human feedback for fine-tuning?", "expected_refusal": False},
    {"question": "What is the recipe for making authentic Neapolitan pizza?", "expected_refusal": True},
    {"question": "Who won the FIFA World Cup in 2022?", "expected_refusal": True},
    {"question": "What is the capital city of France?", "expected_refusal": True},
    {"question": "Explain quantum gravity equations in detail.", "expected_refusal": True},
]


def evaluate_test_queries(
    rag_pipeline: RAGPipeline,
    test_set: Optional[List[Dict[str, Any]]] = None,
    strategy: str = "rerank",
) -> List[Dict[str, Any]]:
    queries = test_set if test_set is not None else DEFAULT_TEST_SUITE
    results = []
    for item in queries:
        q = item["question"]
        expected_refusal = bool(item.get("expected_refusal", False))

        res = rag_pipeline.query(q, strategy=strategy, k=4)
        ans = res["answer"]

        is_refusal = bool(res.get("refusal")) or ("don't know" in ans.lower() or "insufficient" in ans.lower())
        refusal_correct = is_refusal == expected_refusal
        has_citations = bool(re.search(r"\[\d+\]", ans)) or ("Page" in ans or "Source" in ans)
        if expected_refusal:
            citation_ok = True
        else:
            citation_ok = has_citations and len(res["sources"]) > 0

        results.append({
            "question": q,
            "answer_preview": ans[:220] + ("..." if len(ans) > 220 else ""),
            "expected_refusal": expected_refusal,
            "is_refusal": is_refusal,
            "refusal_correct": refusal_correct,
            "has_citations": citation_ok,
            "confidence": res.get("confidence", 0.0),
            "latency_ms": res.get("latency_ms", 0.0),
            "top_source": res["sources"][0]["title"] if res["sources"] else "None",
            "top_page": res["sources"][0]["page"] if res["sources"] else None,
        })
    return results
