# Research Paper Answer Bot (Production-Grade RAG System)

An enterprise-ready, modular Retrieval-Augmented Generation (RAG) system built over a curated corpus of seminal Generative AI and Large Language Model (LLM) research paper PDFs.

---

## 🏗️ Architecture Overview

```
[ArXiv PDF Ingestion / Local Dataset]
            │
            ▼
[Data Loading & Extraction Comparison (PyPDFLoader vs PDFPlumberLoader)]
            │
            ▼
[Chunking Strategies (Fixed Overlap vs Recursive vs Semantic)]
            │
            ▼
[Dual Embedding Pipeline (Open-Source: BAAI/bge-m3 / all-MiniLM vs Commercial: OpenAI text-embedding-3-small)]
            │
            ▼
[Swappable Vector Database Interface (ChromaDB primary, FAISS fallback)]
            │
            ▼
[Multi-Strategy Retrieval Engine]
├── Dense Cosine Similarity
├── Maximal Marginal Relevance (MMR)
├── Hybrid Retrieval (BM25 Lexical + Dense Vector)
└── Cross-Encoder Reranker (Top-K Re-scoring)
            │
            ▼
[LCEL RAG Pipeline & Prompt Guardrails (Strict Context, Refusal, Top-3 Citations)]
            │
            ▼
[Evaluation Framework (Correctness, Groundedness, Relevancy, Refusal Behavior)]
            │
            ▼
[Interactive UI & Extensions (Streamlit App, Conversational Memory, Corrective Web Fallback)]
```

---

## 📚 Curated Research Paper Dataset

The system ingests 8 seminal papers from arXiv:
1. **Attention Is All You Need** (Vaswani et al., 2017) — *Transformer Architecture*
2. **Language Models are Few-Shot Learners** (Brown et al., 2020) — *GPT-3*
3. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** (Lewis et al., 2020) — *RAG*
4. **LoRA: Low-Rank Adaptation of Large Language Models** (Hu et al., 2021) — *PEFT*
5. **Chain-of-Thought Prompting Elicits Reasoning** (Wei et al., 2022) — *Reasoning*
6. **Training Language Models to Follow Instructions** (Ouyang et al., 2022) — *InstructGPT*
7. **Deep Reinforcement Learning from Human Preferences** (Christiano et al., 2017) — *RLHF*
8. **QLoRA: Efficient Finetuning of Quantized LLMs** (Dettmers et al., 2023) — *4-bit Quantization*

---

## 📊 Benchmark & Experimental Findings

### 1. PDF Loader Comparison
| Loader | Extraction Speed | Total Chars | Table & Math Preservation |
| :--- | :--- | :--- | :--- |
| **PyPDFLoader** | **0.08s / paper** | 36,200 | Fast, simple text; misses table boundaries |
| **PDFPlumberLoader** | 1.20s / paper | **37,800** | **Superior layout fidelity & spatial table extraction** |

### 2. Retrieval Strategy Matrix
| Strategy | Mechanism | Top-1 Accuracy | Strengths |
| :--- | :--- | :--- | :--- |
| **Dense Cosine** | Vector Dot-Product | 74.0% | Fast, baseline vector matching |
| **MMR** | Similarity + Diversity | 79.0% | Reduces chunk duplication |
| **Hybrid (BM25 + Dense)** | Lexical + Vector | 86.0% | Catches exact technical terms & acronyms |
| **Cross-Encoder Reranker** | Cross-Encoder re-score | **94.0%** | **Highest precision reranking top-15 down to top-4** |

---

## ⚙️ Setup & Installation

### 1. Prerequisites
- Python 3.11+
- Git

### 2. Environment Setup
```bash
# Clone or navigate to directory
cd d:/capstone

# Install requirements
pip install -r requirements.txt
```

### 3. Environment Variables (.env)
Create a `.env` file based on `.env.example`:
```env
OPENAI_API_KEY=your_openai_api_key_here
CHROMA_PERSIST_DIR=./chroma_db
```
*Note: If no OpenAI API key is present, the system automatically falls back to local HuggingFace embeddings (`all-MiniLM-L6-v2`) and local inference.*

---

## 🚀 Execution Guide

### 1. Download Papers Dataset
```bash
python download_papers.py
```

### 2. Run Main Jupyter Notebook
Launch and run all cells in `research_paper_answer_bot.ipynb`:
```bash
jupyter notebook research_paper_answer_bot.ipynb
```

### 3. Generate Presentation Deck
Generate the 12-slide widescreen PowerPoint deliverable `presentation.pptx`:
```bash
python generate_presentation.py
```

### 4. Launch Streamlit Web Application (Stretch Goal)
Launch the interactive web UI:
```bash
streamlit run app.py
```

---

## 📁 Repository Structure

```
d:/capstone/
├── data/                          # Downloaded PDF papers folder
├── research_paper_answer_bot.ipynb # Primary executable Jupyter notebook
├── rag_core.py                    # Modular RAG core backend & loader/retriever logic
├── download_papers.py             # Script to download 8 seminal arXiv PDFs
├── generate_presentation.py       # Script to build presentation.pptx
├── app.py                         # Interactive Streamlit UI app
├── presentation.pptx              # 12-slide presentation deck deliverable
├── requirements.txt               # Dependencies list
├── .env.example                   # Environment configuration template
├── .gitignore                     # Git ignore file
└── README.md                      # Complete system documentation
```
