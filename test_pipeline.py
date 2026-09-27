import os
import sys
from rag_core import (
    load_with_pypdf,
    RecursiveCharacterChunker,
    HuggingFaceEmbedder,
    SwappableVectorStore,
    RetrievalEngine,
    RAGPipeline
)

def run_test():
    print("=== Running RAG Pipeline End-to-End Test ===")
    
    # Check data
    data_dir = "./data"
    pdf_files = [f for f in os.listdir(data_dir) if f.endswith(".pdf")] if os.path.exists(data_dir) else []
    print(f"Found {len(pdf_files)} PDFs in {data_dir}")
    assert len(pdf_files) > 0, "No PDFs found in data/"

    # Test Loading
    sample_pdf = os.path.join(data_dir, pdf_files[0])
    docs = load_with_pypdf(sample_pdf)
    print(f"Loaded {len(docs)} pages from {pdf_files[0]}")
    assert len(docs) > 0

    # Test Chunking
    chunker = RecursiveCharacterChunker(chunk_size=800, chunk_overlap=100)
    chunks = chunker.split_documents(docs)
    print(f"Generated {len(chunks)} chunks")
    assert len(chunks) > 0

    # Test Embeddings & Vector Store
    embedder = HuggingFaceEmbedder()
    vstore = SwappableVectorStore(provider="chroma", persist_dir="./chroma_db", embedder=embedder)
    vstore.add_documents(chunks[:50])
    
    sim_res = vstore.similarity_search("transformer attention mechanism", k=2)
    print(f"Chroma similarity search returned {len(sim_res)} results")
    assert len(sim_res) > 0

    # Test Retrieval Engine
    engine = RetrievalEngine(vstore)
    hybrid_res = engine.search_hybrid("transformer attention mechanism", k=2)
    print(f"Hybrid search returned {len(hybrid_res)} results")
    assert len(hybrid_res) > 0

    # Test RAG Pipeline & Refusal
    pipeline = RAGPipeline(engine, llm_provider="local")
    q1 = "What is the key mechanism in the Transformer paper?"
    res1 = pipeline.query(q1, strategy="hybrid")
    print(f"\nQuestion: {q1}")
    print(f"Answer Preview: {res1['answer'][:150]}...")
    print(f"Sources Count: {len(res1['sources'])}")

    q2 = "What is the capital of France?"
    res2 = pipeline.query(q2, strategy="hybrid")
    print(f"\nQuestion: {q2}")
    print(f"Answer Refusal Check: {res2['answer']}")
    assert "don't know" in res2['answer'].lower()

    print("\n[SUCCESS] ALL END-TO-END PIPELINE TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    run_test()
