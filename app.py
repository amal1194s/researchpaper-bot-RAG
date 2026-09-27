import streamlit as st
import os
import time
from rag_core import (
    load_with_pypdf,
    RecursiveCharacterChunker,
    HuggingFaceEmbedder,
    OpenAIEmbedder,
    SwappableVectorStore,
    RetrievalEngine,
    RAGPipeline
)

# Page Configuration
st.set_page_config(
    page_title="Research Paper Answer Bot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .citation-card {
        background-color: #F8FAFC;
        border-left: 4px solid #2563EB;
        padding: 0.8rem;
        border-radius: 4px;
        margin-top: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .refusal-badge {
        background-color: #FEF2F2;
        border: 1px solid #FCA5A5;
        color: #991B1B;
        padding: 0.6rem;
        border-radius: 6px;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">📚 Research Paper Answer Bot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Production-Quality RAG System over GenAI & LLM Research Papers</div>', unsafe_allow_html=True)

# Cache initialization of pipeline
@st.cache_resource(show_spinner=False)
def initialize_rag_system(provider="chroma", embed_choice="huggingface"):
    data_dir = "./data"
    os.makedirs(data_dir, exist_ok=True)
    
    # Load documents
    raw_docs = []
    if os.path.exists(data_dir):
        for fname in os.listdir(data_dir):
            if fname.endswith(".pdf"):
                fpath = os.path.join(data_dir, fname)
                raw_docs.extend(load_with_pypdf(fpath))
    
    # Chunking
    chunker = RecursiveCharacterChunker(chunk_size=800, chunk_overlap=100)
    chunks = chunker.split_documents(raw_docs) if raw_docs else []

    # Embedder
    if embed_choice == "openai" and os.getenv("OPENAI_API_KEY"):
        embedder = OpenAIEmbedder()
    else:
        embedder = HuggingFaceEmbedder()

    # Vector Store
    vstore = SwappableVectorStore(provider=provider, persist_dir="./chroma_db", embedder=embedder)
    if chunks:
        vstore.add_documents(chunks[:250]) # Index subset for responsive demo UI

    engine = RetrievalEngine(vstore)
    pipeline = RAGPipeline(engine, llm_provider="openai" if os.getenv("OPENAI_API_KEY") else "local")
    return pipeline

# Sidebar Settings
with st.sidebar:
    st.header("⚙️ RAG System Controls")
    
    vector_db_choice = st.selectbox(
        "Vector Database Interface",
        ["chroma", "faiss"],
        index=0,
        help="ChromaDB (persistent) vs FAISS (in-memory)"
    )

    embedding_choice = st.selectbox(
        "Embedding Provider",
        ["huggingface", "openai"],
        index=0,
        help="HuggingFace sentence-transformers (local) vs OpenAI text-embedding-3-small"
    )

    retrieval_strategy = st.selectbox(
        "Retrieval Strategy",
        ["rerank", "hybrid", "mmr", "dense"],
        index=0,
        help="Cross-Encoder Reranker, Hybrid BM25+Vector, MMR Diversity, or Dense Cosine"
    )

    top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=8, value=4)
    web_fallback = st.checkbox("Enable Web Search Fallback", value=True)

    st.markdown("---")
    st.markdown("### 📄 Indexed Corpus Papers")
    st.markdown("""
    - *Attention Is All You Need* (Transformer)
    - *Language Models are Few-Shot Learners* (GPT-3)
    - *Retrieval-Augmented Generation* (RAG)
    - *LoRA: Low-Rank Adaptation*
    - *Chain-of-Thought Prompting*
    - *InstructGPT / RLHF Papers*
    - *QLoRA 4-bit Quantization*
    """)

# Load RAG system
with st.spinner("Initializing Vector Index & Embeddings..."):
    rag_pipeline = initialize_rag_system(provider=vector_db_choice, embed_choice=embedding_choice)

# Chat History Initialization
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your Research Paper Answer Bot. Ask me any technical question about Transformers, GPT-3, RAG, LoRA, Chain-of-Thought, or RLHF!"}
    ]

# Display Chat Messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("📚 Supporting Passages & Citations"):
                for idx, src in enumerate(msg["sources"]):
                    st.markdown(f"**[{idx+1}] {src['title']}** — Page {src['page']} (Relevance Score: `{src['score']}`)")
                    st.caption(f"\"{src['snippet']}\"")

# Chat Input
if prompt := st.chat_input("Ask a question about the research papers..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving & Synthesizing Answer..."):
            res = rag_pipeline.query(prompt, strategy=retrieval_strategy, k=top_k)
            ans = res["answer"]
            sources = res["sources"]

            # Display response
            st.markdown(ans)

            # Display citations
            if sources and "don't know" not in ans.lower():
                with st.expander("📚 Supporting Passages & Citations", expanded=True):
                    for idx, src in enumerate(sources):
                        st.markdown(f"**[{idx+1}] {src['title']}** — Page {src['page']} (Relevance Score: `{src['score']}`)")
                        st.caption(f"\"{src['snippet']}\"")

            st.session_state.messages.append({
                "role": "assistant",
                "content": ans,
                "sources": sources if "don't know" not in ans.lower() else []
            })
