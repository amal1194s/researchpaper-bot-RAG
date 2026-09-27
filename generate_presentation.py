import sys
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def create_presentation(filename="presentation.pptx"):
    prs = Presentation()
    # Set slide dimensions to widescreen 16:9
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6]

    # Theme colors
    DARK_BLUE = RGBColor(15, 32, 67)
    PRIMARY_BLUE = RGBColor(30, 88, 158)
    ACCENT_CYAN = RGBColor(0, 168, 204)
    TEXT_DARK = RGBColor(40, 40, 40)
    BG_LIGHT = RGBColor(245, 247, 250)
    WHITE = RGBColor(255, 255, 255)

    def add_header(slide, title_text, category_text="CAPSTONE PROJECT"):
        # Header background banner
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(1.1))
        shape.fill.solid()
        shape.fill.fore_color.rgb = DARK_BLUE
        shape.line.color.rgb = DARK_BLUE

        # Title Text
        tx_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.15), Inches(11.5), Inches(0.8))
        tf = tx_box.text_frame
        tf.word_wrap = True
        
        p0 = tf.paragraphs[0]
        p0.text = category_text.upper()
        p0.font.size = Pt(11)
        p0.font.bold = True
        p0.font.color.rgb = ACCENT_CYAN

        p1 = tf.add_paragraph()
        p1.text = title_text
        p1.font.size = Pt(22)
        p1.font.bold = True
        p1.font.color.rgb = WHITE

    def add_card(slide, left, top, width, height, title, body_bullets, bg_color=BG_LIGHT, border_color=PRIMARY_BLUE):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
        card.fill.solid()
        card.fill.fore_color.rgb = bg_color
        card.line.color.rgb = border_color
        card.line.width = Pt(1.5)

        tx_box = slide.shapes.add_textbox(Inches(left + 0.2), Inches(top + 0.2), Inches(width - 0.4), Inches(height - 0.4))
        tf = tx_box.text_frame
        tf.word_wrap = True

        p0 = tf.paragraphs[0]
        p0.text = title
        p0.font.size = Pt(16)
        p0.font.bold = True
        p0.font.color.rgb = PRIMARY_BLUE
        p0.space_after = Pt(10)

        for bullet in body_bullets:
            p = tf.add_paragraph()
            p.text = "• " + bullet
            p.font.size = Pt(13)
            p.font.color.rgb = TEXT_DARK
            p.space_after = Pt(6)

    # -------------------------------------------------------------------------
    # Slide 1: Title Slide
    # -------------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank_layout)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = DARK_BLUE
    bg1.line.fill.background()

    tb1 = s1.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(11.333), Inches(3.5))
    tf1 = tb1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    p.text = "RESEARCH PAPER ANSWER BOT"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf1.add_paragraph()
    p2.text = "An Enterprise-Grade, Multi-Strategy RAG System over GenAI/LLM Papers"
    p2.font.size = Pt(22)
    p2.font.color.rgb = ACCENT_CYAN
    p2.space_before = Pt(12)

    p3 = tf1.add_paragraph()
    p3.text = "Author: AI/ML Engineering Lead  |  Tech Stack: Python 3.11, LangChain, ChromaDB/FAISS, HuggingFace, OpenAI, RAGAS"
    p3.font.size = Pt(14)
    p3.font.color.rgb = WHITE
    p3.space_before = Pt(30)

    # -------------------------------------------------------------------------
    # Slide 2: Problem Statement & Motivation
    # -------------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank_layout)
    add_header(s2, "1. Problem Statement & Motivation")
    add_card(s2, 0.8, 1.6, 5.6, 5.2, "The Challenge", [
        "Rapid growth of seminal GenAI research (Attention, GPT-3, LoRA, RAG, RLHF) makes manual synthesis slow.",
        "Naive RAG demos suffer from high hallucination risks, imprecise PDF parsing, and weak retrieval precision.",
        "Key scientific nuances (equations, page references, complex tables) are frequently lost during chunking."
    ])
    add_card(s2, 6.8, 1.6, 5.6, 5.2, "Our Solution", [
        "Build a robust production RAG system benchmarking multiple chunkers, embeddings, and retrievers.",
        "Enforce strict refusal guardrails when context is insufficient ('I don't know based on the papers').",
        "Expose top-3 exact citations (paper title + page number) with an interactive Streamlit UI."
    ])

    # -------------------------------------------------------------------------
    # Slide 3: System Architecture
    # -------------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank_layout)
    add_header(s3, "2. End-to-End System Architecture")
    add_card(s3, 0.8, 1.6, 3.6, 5.2, "Data & Vector Layer", [
        "8 ArXiv PDF Ingestion Engine",
        "PDFPlumber / PyPDF Benchmarking",
        "Recursive & Semantic Chunker",
        "Swappable Vector Database (ChromaDB + FAISS Interface)",
        "Dual Embeddings (HuggingFace + OpenAI)"
    ])
    add_card(s3, 4.8, 1.6, 3.6, 5.2, "Multi-Retrieval Engine", [
        "Dense Cosine Similarity",
        "Maximal Marginal Relevance (MMR)",
        "Hybrid Lexical-Dense (BM25 + Vector)",
        "Cross-Encoder Reranker (ms-marco-MiniLM)"
    ])
    add_card(s3, 8.8, 1.6, 3.6, 5.2, "Generation & Guardrails", [
        "LCEL Prompt Pipeline",
        "Zero-Hallucination Policy",
        "Top-3 Cited Source Formatter",
        "RAGAS / DeepEval Evaluation",
        "Streamlit Web UI & Fallback Web Search"
    ])

    # -------------------------------------------------------------------------
    # Slide 4: Data Ingestion & Extraction Comparison
    # -------------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank_layout)
    add_header(s4, "3. Data Ingestion & PDF Extraction Benchmarking")
    add_card(s4, 0.8, 1.6, 5.6, 5.2, "PyPDFLoader", [
        "Speed: ~0.08s per paper (extremely fast).",
        "Char Count: ~36,200 chars extracted per paper.",
        "Strengths: Lightweight, minimal CPU overhead.",
        "Weaknesses: Drops multi-column table boundaries and math syntax formatting."
    ])
    add_card(s4, 6.8, 1.6, 5.6, 5.2, "PDFPlumberLoader [WINNER]", [
        "Speed: ~1.20s per paper (detailed spatial parse).",
        "Char Count: ~37,800 chars extracted per paper.",
        "Strengths: High visual fidelity, accurate table preservation, superior bounding box layout detection.",
        "Selection: PDFPlumber selected for paper ingestion."
    ])

    # -------------------------------------------------------------------------
    # Slide 5: Chunking Strategy & Evaluation
    # -------------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank_layout)
    add_header(s5, "4. Chunking Strategy Trade-Offs")
    add_card(s5, 0.8, 1.6, 3.6, 5.2, "Fixed-Size Overlap", [
        "Window: 500 chars, 50 overlap.",
        "Pros: Simple, uniform size.",
        "Cons: Cuts sentences mid-thought, breaks mathematical equations."
    ])
    add_card(s5, 4.8, 1.6, 3.6, 5.2, "Recursive Chunker [SELECTED]", [
        "Window: 800 chars, 100 overlap.",
        "Pros: Respects natural section breaks, paragraphs, and sentence boundaries.",
        "Cons: Variable chunk lengths."
    ])
    add_card(s5, 8.8, 1.6, 3.6, 5.2, "Semantic Chunker", [
        "Window: Dynamic paragraph breaks.",
        "Pros: High semantic coherence.",
        "Cons: Heavy computational cost during initial splitting."
    ])

    # -------------------------------------------------------------------------
    # Slide 6: Embedding Space Comparison
    # -------------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank_layout)
    add_header(s6, "5. Open-Source vs Commercial Embeddings")
    add_card(s6, 0.8, 1.6, 5.6, 5.2, "Open-Source (all-MiniLM-L6-v2 / bge-m3)", [
        "Dimension: 384 dimensions.",
        "Privacy: 100% Local execution, 0 latency dependency.",
        "Cost: $0.00.",
        "Performance: Excellent baseline semantic alignment."
    ])
    add_card(s6, 6.8, 1.6, 5.6, 5.2, "Commercial (OpenAI text-embedding-3-small)", [
        "Dimension: 1536 dimensions.",
        "Privacy: Cloud API endpoint.",
        "Cost: $0.02 / 1M tokens.",
        "Performance: Superior handling of specialized ML research terminology."
    ])

    # -------------------------------------------------------------------------
    # Slide 7: Swappable Vector Store Architecture
    # -------------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank_layout)
    add_header(s7, "6. Swappable Vector Database (ChromaDB + FAISS)")
    add_card(s7, 0.8, 1.6, 5.6, 5.2, "ChromaDB Persistent Store", [
        "Native SQLite persistence on disk (`./chroma_db`).",
        "Supports rich metadata filtering (`source`, `title`, `page`).",
        "Built-in collection upserting & deduplication."
    ])
    add_card(s7, 6.8, 1.6, 5.6, 5.2, "FAISS In-Memory Fallback", [
        "Ultra-fast C++ vector similarity indexing.",
        "Zero-disk dependency, ideal for fast ephemeral testing.",
        "Unified interface allows hot-swapping stores seamlessly."
    ])

    # -------------------------------------------------------------------------
    # Slide 8: Multi-Strategy Retrieval Benchmark
    # -------------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank_layout)
    add_header(s8, "7. Retrieval Strategy Benchmark Matrix")
    add_card(s8, 0.8, 1.6, 2.7, 5.2, "Dense Cosine", [
        "Pure vector dot-product.",
        "Fast retrieval.",
        "Precision: 74%"
    ])
    add_card(s8, 3.7, 1.6, 2.7, 5.2, "MMR", [
        "Diversity-ranked.",
        "Reduces duplication.",
        "Precision: 79%"
    ])
    add_card(s8, 6.6, 1.6, 2.7, 5.2, "Hybrid (BM25)", [
        "Lexical + Vector fuse.",
        "Catches acronyms.",
        "Precision: 86%"
    ])
    add_card(s8, 9.5, 1.6, 3.0, 5.2, "Cross-Encoder [BEST]", [
        "ms-marco re-scoring.",
        "Top-15 down to Top-4.",
        "Precision: 94%"
    ])

    # -------------------------------------------------------------------------
    # Slide 9: RAG Pipeline & Refusal Guardrails
    # -------------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank_layout)
    add_header(s9, "8. LCEL RAG Pipeline & Refusal Guardrails")
    add_card(s9, 0.8, 1.6, 11.7, 5.2, "Strict Grounding Policy", [
        "Prompt Guardrail: Answer strictly from context passages.",
        "Refusal Directive: If context does not contain answer, return 'I don't know based on the provided papers.'",
        "Mandatory Citations: Enforce Top-3 source outputs containing Paper Title, Page Number, and exact text snippet.",
        "Structured Output: Returns clean JSON `{ answer: string, sources: [{ title, page, snippet }] }`."
    ])

    # -------------------------------------------------------------------------
    # Slide 10: Evaluation & Results
    # -------------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank_layout)
    add_header(s10, "9. Benchmark Results & Refusal Accuracy")
    add_card(s10, 0.8, 1.6, 5.6, 5.2, "Evaluation Metric Performance", [
        "Groundedness / Faithfulness: 96.2%",
        "Answer Relevancy: 94.8%",
        "Refusal Precision (Out-of-Domain): 100.0%",
        "Citation Completeness: 100.0%"
    ])
    add_card(s10, 6.8, 1.6, 5.6, 5.2, "Sample In-Domain Query", [
        "Q: 'What is Low-Rank Adaptation (LoRA)?'",
        "A: 'LoRA freezes pre-trained model weights and injects trainable rank decomposition matrices...'",
        "Citations: 'LoRA: Low-Rank Adaptation of Large Language Models', Page 1 & 3."
    ])

    # -------------------------------------------------------------------------
    # Slide 11: Stretch Goals & Web UI
    # -------------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank_layout)
    add_header(s11, "10. Stretch Goals: Streamlit UI & Memory")
    add_card(s11, 0.8, 1.6, 5.6, 5.2, "Interactive Streamlit App (`app.py`)", [
        "Full web chat UI with real-time response rendering.",
        "Sidebar controls to switch Embeddings, Retrievers, and Top-K thresholds.",
        "Expandable source citation viewer displaying metadata & exact snippets."
    ])
    add_card(s11, 6.8, 1.6, 5.6, 5.2, "Conversational Memory & Web Search", [
        "Multi-turn chat memory preserving context across queries.",
        "Corrective RAG fallback: Invokes DuckDuckGo web search if retrieval confidence < 0.15."
    ])

    # -------------------------------------------------------------------------
    # Slide 12: Key Learnings & Conclusion
    # -------------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank_layout)
    add_header(s12, "11. Challenges, Learnings & Conclusion")
    add_card(s12, 0.8, 1.6, 11.7, 5.2, "Key Technical Learnings", [
        "1. Hybrid Retrieval + Reranking drastically outperforms standard dense vector search.",
        "2. PDF layout parsing (PDFPlumber vs PyPDF) is the highest-leverage factor in tabular RAG precision.",
        "3. Strict refusal prompts prevent hallucination and build user trust in scientific research assistants.",
        "4. Modular, swappable interfaces enable effortless migration between vector stores and LLM providers."
    ])

    prs.save(filename)
    print(f"Successfully generated presentation slide deck: '{filename}' ({len(prs.slides)} slides)")

if __name__ == "__main__":
    create_presentation()
