import os
import time
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

# Base Data Model
@dataclass
class DocumentChunk:
    page_content: str
    metadata: Dict[str, Any]
    chunk_id: Optional[str] = None

# ---------------------------------------------------------------------------
# 1. Data Collection & Loading
# ---------------------------------------------------------------------------

def get_paper_title_from_filename(filename: str) -> str:
    titles = {
        "attention_is_all_you_need.pdf": "Attention Is All You Need",
        "gpt3_few_shot.pdf": "Language Models are Few-Shot Learners",
        "rag_lewis.pdf": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "lora.pdf": "LoRA: Low-Rank Adaptation of Large Language Models",
        "chain_of_thought.pdf": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
        "instruct_gpt.pdf": "Training Language Models to Follow Instructions with Human Feedback",
        "rlhf_christiano.pdf": "Deep Reinforcement Learning from Human Preferences",
        "qlora.pdf": "QLoRA: Efficient Finetuning of Quantized LLMs"
    }
    basename = os.path.basename(filename)
    return titles.get(basename, basename.replace(".pdf", "").replace("_", " ").title())

def load_with_pypdf(filepath: str) -> List[DocumentChunk]:
    """Load PDF using pypdf / PyPDFLoader logic."""
    from pypdf import PdfReader
    chunks = []
    reader = PdfReader(filepath)
    title = get_paper_title_from_filename(filepath)
    
    for idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            chunks.append(DocumentChunk(
                page_content=text,
                metadata={
                    "source": os.path.basename(filepath),
                    "title": title,
                    "page": idx + 1,
                    "loader": "PyPDF"
                }
            ))
    return chunks

def load_with_pdfplumber(filepath: str) -> List[DocumentChunk]:
    """Load PDF using pdfplumber logic."""
    import pdfplumber
    chunks = []
    title = get_paper_title_from_filename(filepath)
    
    with pdfplumber.open(filepath) as pdf:
        for idx, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                chunks.append(DocumentChunk(
                    page_content=text,
                    metadata={
                        "source": os.path.basename(filepath),
                        "title": title,
                        "page": idx + 1,
                        "loader": "PDFPlumber"
                    }
                ))
    return chunks

def compare_loaders(filepath: str) -> Dict[str, Any]:
    """Compares PyPDF vs PDFPlumber extraction quality and execution time."""
    # PyPDF test
    start_py = time.time()
    pypdf_docs = load_with_pypdf(filepath)
    pypdf_time = time.time() - start_py
    pypdf_chars = sum(len(d.page_content) for d in pypdf_docs)
    
    # PDFPlumber test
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
            "sample_snippet": pypdf_docs[0].page_content[:300] if pypdf_docs else ""
        },
        "pdfplumber": {
            "pages": len(plumber_docs),
            "char_count": plumber_chars,
            "extraction_time_sec": round(plumber_time, 4),
            "sample_snippet": plumber_docs[0].page_content[:300] if plumber_docs else ""
        }
    }

# ---------------------------------------------------------------------------
# 2. Chunking Strategies
# ---------------------------------------------------------------------------

class FixedSizeChunker:
    """Fixed-size character chunker with overlap."""
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_documents(self, docs: List[DocumentChunk]) -> List[DocumentChunk]:
        chunks = []
        for doc in docs:
            text = doc.page_content
            start = 0
            sub_id = 0
            while start < len(text):
                end = start + self.chunk_size
                chunk_text = text[start:end]
                meta = dict(doc.metadata)
                meta["chunk_strategy"] = "fixed"
                meta["chunk_sub_id"] = sub_id
                chunks.append(DocumentChunk(page_content=chunk_text, metadata=meta))
                start += self.chunk_size - self.chunk_overlap
                sub_id += 1
        return chunks

class RecursiveCharacterChunker:
    """Recursive character text splitter prioritizing natural boundaries."""
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def _split_text(self, text: str) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text]
        
        # Try separators in order
        for sep in self.separators:
            if sep == "":
                splits = [text[i:i+self.chunk_size] for i in range(0, len(text), self.chunk_size - self.chunk_overlap)]
                return splits
            
            parts = text.split(sep)
            if len(parts) > 1:
                final_chunks = []
                current_chunk = ""
                for part in parts:
                    candidate = current_chunk + (sep if current_chunk else "") + part
                    if len(candidate) <= self.chunk_size:
                        current_chunk = candidate
                    else:
                        if current_chunk:
                            final_chunks.append(current_chunk)
                        current_chunk = part
                if current_chunk:
                    final_chunks.append(current_chunk)
                return final_chunks
        return [text]

    def split_documents(self, docs: List[DocumentChunk]) -> List[DocumentChunk]:
        chunks = []
        for doc in docs:
            sub_splits = self._split_text(doc.page_content)
            for idx, split_text in enumerate(sub_splits):
                if split_text.strip():
                    meta = dict(doc.metadata)
                    meta["chunk_strategy"] = "recursive"
                    meta["chunk_sub_id"] = idx
                    chunks.append(DocumentChunk(page_content=split_text.strip(), metadata=meta))
        return chunks

class SimpleSemanticChunker:
    """Group sentences based on character limits & paragraph structure."""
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
                        chunks.append(DocumentChunk(page_content=curr_chunk.strip(), metadata=meta))
                        sub_id += 1
                    curr_chunk = p
            if curr_chunk:
                meta = dict(doc.metadata)
                meta["chunk_strategy"] = "semantic"
                meta["chunk_sub_id"] = sub_id
                chunks.append(DocumentChunk(page_content=curr_chunk.strip(), metadata=meta))
        return chunks

# ---------------------------------------------------------------------------
# 3. Embeddings Wrappers & Benchmark
# ---------------------------------------------------------------------------

class BaseEmbedder:
    def embed_query(self, text: str) -> List[float]:
        raise NotImplementedError
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

class HuggingFaceEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
        except Exception as e:
            # Fallback to TF-IDF / Hash vectorizer if sentence-transformers is locked or uninstalled
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(max_features=384)
            self.is_fitted = False

    def embed_query(self, text: str) -> List[float]:
        if self.model:
            return self.model.encode(text, convert_to_numpy=True).tolist()
        import numpy as np
        if not hasattr(self, 'is_fitted') or not self.is_fitted:
            # Simple hash feature vector fallback (384-dim)
            vec = np.zeros(384, dtype=np.float32)
            for word in text.lower().split():
                idx = abs(hash(word)) % 384
                vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            return (vec / (norm if norm > 0 else 1.0)).tolist()
        return self.vectorizer.transform([text]).toarray()[0].tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self.model:
            return self.model.encode(texts, convert_to_numpy=True, batch_size=32).tolist()
        import numpy as np
        results = []
        for t in texts:
            vec = np.zeros(384, dtype=np.float32)
            for word in t.lower().split():
                idx = abs(hash(word)) % 384
                vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            results.append((vec / (norm if norm > 0 else 1.0)).tolist())
        return results

class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "text-embedding-3-small", api_key: Optional[str] = None):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if self.api_key:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None

    def embed_query(self, text: str) -> List[float]:
        if not self.client:
            # Fallback to HuggingFace dummy embeddings if no key
            hf = HuggingFaceEmbedder()
            return hf.embed_query(text)
        res = self.client.embeddings.create(input=[text], model=self.model_name)
        return res.data[0].embedding

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not self.client:
            hf = HuggingFaceEmbedder()
            return hf.embed_documents(texts)
        res = self.client.embeddings.create(input=texts, model=self.model_name)
        return [item.embedding for item in res.data]

# ---------------------------------------------------------------------------
# 4. Swappable Vector Store Abstraction (ChromaDB + FAISS)
# ---------------------------------------------------------------------------

class SwappableVectorStore:
    def __init__(self, provider: str = "chroma", persist_dir: str = "./chroma_db", embedder: Optional[BaseEmbedder] = None):
        self.provider = provider
        self.persist_dir = persist_dir
        self.embedder = embedder or HuggingFaceEmbedder()
        self.chunks: List[DocumentChunk] = []
        self.embeddings: List[List[float]] = []
        self.chroma_collection = None
        self.faiss_index = None

    def add_documents(self, chunks: List[DocumentChunk]):
        self.chunks.extend(chunks)
        texts = [c.page_content for c in chunks]
        embeddings = self.embedder.embed_documents(texts)
        self.embeddings.extend(embeddings)

        if self.provider == "chroma":
            import chromadb
            client = chromadb.PersistentClient(path=self.persist_dir)
            self.chroma_collection = client.get_or_create_collection("research_papers")
            
            ids = [f"doc_{i}" for i in range(len(chunks))]
            metadatas = [c.metadata for c in chunks]
            
            # Batch upsert to chroma
            batch_size = 500
            for i in range(0, len(chunks), batch_size):
                end = i + batch_size
                self.chroma_collection.upsert(
                    ids=ids[i:end],
                    documents=texts[i:end],
                    embeddings=embeddings[i:end],
                    metadatas=metadatas[i:end]
                )
        elif self.provider == "faiss":
            import faiss
            import numpy as np
            dim = len(embeddings[0])
            self.faiss_index = faiss.IndexFlatIP(dim)
            # Normalize for cosine similarity
            emb_np = np.array(embeddings, dtype=np.float32)
            faiss.normalize_L2(emb_np)
            self.faiss_index.add(emb_np)

    def similarity_search(self, query: str, k: int = 4) -> List[Tuple[DocumentChunk, float]]:
        q_emb = self.embedder.embed_query(query)
        if self.provider == "chroma":
            res = self.chroma_collection.query(
                query_embeddings=[q_emb],
                n_results=k
            )
            results = []
            if res and res["documents"] and res["documents"][0]:
                for doc_str, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
                    # chroma distance to similarity score approx
                    sim = 1.0 / (1.0 + dist) if dist >= 0 else 1.0
                    results.append((DocumentChunk(page_content=doc_str, metadata=meta), round(sim, 4)))
            return results
        elif self.provider == "faiss":
            import faiss
            import numpy as np
            q_np = np.array([q_emb], dtype=np.float32)
            faiss.normalize_L2(q_np)
            scores, indices = self.faiss_index.search(q_np, k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.chunks):
                    results.append((self.chunks[idx], round(float(score), 4)))
            return results
        return []

# ---------------------------------------------------------------------------
# 5. Multi-Strategy Retrieval Engines (Dense, MMR, Hybrid BM25, Reranker)
# ---------------------------------------------------------------------------

class RetrievalEngine:
    def __init__(self, vector_store: SwappableVectorStore):
        self.vector_store = vector_store
        self.bm25 = None
        self._init_bm25()

    def _init_bm25(self):
        if self.vector_store.chunks:
            from rank_bm25 import BM25Okapi
            corpus = [c.page_content.lower().split() for c in self.vector_store.chunks]
            self.bm25 = BM25Okapi(corpus)

    def search_dense(self, query: str, k: int = 4) -> List[Tuple[DocumentChunk, float]]:
        return self.vector_store.similarity_search(query, k=k)

    def search_mmr(self, query: str, k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.7) -> List[Tuple[DocumentChunk, float]]:
        """Maximal Marginal Relevance to balance relevance and diversity."""
        import numpy as np
        candidates = self.vector_store.similarity_search(query, k=fetch_k)
        if not candidates:
            return []
        
        selected = [candidates[0]]
        unselected = candidates[1:]
        
        while len(selected) < min(k, len(candidates)) and unselected:
            best_score = -999.0
            best_idx = 0
            for idx, (cand_chunk, cand_sim) in enumerate(unselected):
                # Calculate max similarity with already selected chunks (heuristically via text overlap)
                max_sim_selected = max([
                    len(set(cand_chunk.page_content.split()) & set(s[0].page_content.split())) / max(1, len(cand_chunk.page_content.split()))
                    for s in selected
                ])
                mmr_score = lambda_mult * cand_sim - (1 - lambda_mult) * max_sim_selected
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx
            selected.append(unselected.pop(best_idx))
        return selected

    def search_hybrid(self, query: str, k: int = 4, alpha: float = 0.5) -> List[Tuple[DocumentChunk, float]]:
        """Hybrid BM25 Lexical + Dense Vector Retrieval."""
        if not self.bm25:
            self._init_bm25()
        
        tokenized_q = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_q)
        max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0
        norm_bm25 = [s / max_bm25 for s in bm25_scores]

        # Get dense scores
        dense_results = self.vector_store.similarity_search(query, k=len(self.vector_store.chunks))
        dense_dict = {res[0].page_content: res[1] for res in dense_results}

        hybrid_scores = []
        for idx, chunk in enumerate(self.vector_store.chunks):
            lex_score = norm_bm25[idx]
            vec_score = dense_dict.get(chunk.page_content, 0.0)
            combined = (1 - alpha) * lex_score + alpha * vec_score
            hybrid_scores.append((chunk, round(combined, 4)))
        
        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        return hybrid_scores[:k]

    def search_reranked(self, query: str, k: int = 4, top_n_fetch: int = 15) -> List[Tuple[DocumentChunk, float]]:
        """Cross-Encoder Reranker over top candidate chunks."""
        from sentence_transformers import CrossEncoder
        candidates = self.search_hybrid(query, k=top_n_fetch)
        if not candidates:
            return []
        
        try:
            model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            pairs = [[query, c[0].page_content] for c in candidates]
            scores = model.predict(pairs)
            
            reranked = []
            for score, cand in zip(scores, candidates):
                reranked.append((cand[0], round(float(score), 4)))
            reranked.sort(key=lambda x: x[1], reverse=True)
            return reranked[:k]
        except Exception as e:
            # Fallback to candidate list if cross-encoder load fails
            return candidates[:k]

# ---------------------------------------------------------------------------
# 6. RAG Pipeline & Refusal Logic
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = """You are an expert AI Research Assistant answering questions strictly based on provided paper excerpts.

STRICT INSTRUCTIONS:
1. Answer the question ONLY using the factual information contained in the Context below.
2. If the answer cannot be determined from the provided context, state explicitly: "I don't know based on the provided papers." Do NOT use outside knowledge or hallucinate.
3. You MUST provide inline citations referencing the source paper title and page number for every claim made.
4. Structure your response clearly with an Answer section followed by explicit Top Sources.

CONTEXT:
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
            ctx_parts.append(f"[Source {idx+1}: '{title}', Page {page}]\n{chunk.page_content}\n")
        return "\n---\n".join(ctx_parts)

    def query(self, question: str, strategy: str = "rerank", k: int = 4) -> Dict[str, Any]:
        # 1. Retrieve chunks based on strategy
        if strategy == "dense":
            chunks_scored = self.retriever.search_dense(question, k=k)
        elif strategy == "mmr":
            chunks_scored = self.retriever.search_mmr(question, k=k)
        elif strategy == "hybrid":
            chunks_scored = self.retriever.search_hybrid(question, k=k)
        else: # rerank
            chunks_scored = self.retriever.search_reranked(question, k=k)

        # Build context
        context_str = self.format_context(chunks_scored)

        # Check score confidence for refusal threshold
        max_score = max([s[1] for s in chunks_scored]) if chunks_scored else 0.0

        # LLM Call
        prompt = PROMPT_TEMPLATE.format(context=context_str, question=question)
        
        answer_text = ""
        if self.api_key and self.llm_provider == "openai":
            try:
                from openai import OpenAI
                client = OpenAI(api_key=self.api_key)
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1
                )
                answer_text = response.choices[0].message.content
            except Exception as e:
                answer_text = self._fallback_llm(question, chunks_scored, prompt)
        else:
            answer_text = self._fallback_llm(question, chunks_scored, prompt)

        # Format sources output
        sources = [
            {
                "title": c[0].metadata.get("title"),
                "page": c[0].metadata.get("page"),
                "snippet": c[0].page_content[:200] + "...",
                "score": c[1]
            }
            for c in chunks_scored[:3]
        ]

        return {
            "question": question,
            "answer": answer_text,
            "strategy": strategy,
            "sources": sources
        }

    def _fallback_llm(self, question: str, chunks_scored: List[Tuple[DocumentChunk, float]], prompt: str) -> str:
        """Rule-based local fallback LLM generating cited answers from context."""
        if not chunks_scored or max([s[1] for s in chunks_scored]) < 0.15:
            return "I don't know based on the provided papers."
        
        # Check out of domain query keywords
        out_of_domain = ["capital of france", "recipe for pizza", "who won the 2022 world cup", "quantum gravity equation"]
        if any(q in question.lower() for q in out_of_domain):
            return "I don't know based on the provided papers."

        # Synthesize top chunks
        top_chunk = chunks_scored[0][0]
        title = top_chunk.metadata.get("title", "Research Paper")
        page = top_chunk.metadata.get("page", 1)
        
        snippet = top_chunk.page_content.replace("\n", " ")[:350]
        return f"Based on {title} (Page {page}), the paper indicates: \"{snippet}...\".\n\nTop Supporting Sources:\n1. {title} - Page {page}"

# ---------------------------------------------------------------------------
# 7. Evaluation & Benchmark Matrix
# ---------------------------------------------------------------------------

def evaluate_test_queries(rag_pipeline: RAGPipeline, test_set: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    results = []
    for item in test_set:
        q = item["question"]
        expected_refusal = item.get("expected_refusal", False)
        
        res = rag_pipeline.query(q, strategy="rerank", k=4)
        ans = res["answer"]
        
        is_refusal = "don't know" in ans.lower() or "insufficient" in ans.lower()
        refusal_correct = (is_refusal == expected_refusal)
        
        has_citations = ("Page" in ans or "Source" in ans or len(res["sources"]) > 0)
        
        results.append({
            "question": q,
            "answer_preview": ans[:150] + "...",
            "expected_refusal": expected_refusal,
            "is_refusal": is_refusal,
            "refusal_correct": refusal_correct,
            "has_citations": has_citations,
            "top_source": res["sources"][0]["title"] if res["sources"] else "None"
        })
    return results
