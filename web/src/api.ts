import type {
  CompareStrategyResult,
  EvalResponse,
  HealthStatus,
  Paper,
  PaperPage,
  RetrievalStrategy,
  SourceChunk,
  WebSource,
} from "./types";

const API_BASE = "/api";

async function fetchJSON<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) msg = err.detail;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  health: () => fetchJSON<HealthStatus>(`${API_BASE}/health`),

  listPapers: () => fetchJSON<{ papers: Paper[]; total: number }>(`${API_BASE}/papers`),

  getPaperPage: (filename: string, page: number) =>
    fetchJSON<PaperPage>(`${API_BASE}/papers/${encodeURIComponent(filename)}/page/${page}`),

  getPdfUrl: (filename: string) => `${API_BASE}/papers/${encodeURIComponent(filename)}/pdf`,

  uploadPaper: async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(`${API_BASE}/papers/upload`, { method: "POST", body: fd });
    if (!res.ok) {
      let msg = `Upload failed (${res.status})`;
      try {
        const err = await res.json();
        if (err?.detail) msg = err.detail;
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    return res.json() as Promise<{ paper: Paper; indexed: { pages: number; chunks: number } }>;
  },

  chat: (payload: {
    question: string;
    history: { role: string; content: string }[];
    strategy: RetrievalStrategy;
    k: number;
    web_fallback: boolean;
    paper_filter: string | null;
  }) =>
    fetchJSON<{
      question: string;
      answer: string;
      strategy: RetrievalStrategy;
      sources: SourceChunk[];
      web_sources: WebSource[];
      refusal: boolean;
      confidence: number;
      llm_mode: string;
      latency_ms: number;
    }>(`${API_BASE}/chat`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  compare: (payload: { question: string; k: number; paper_filter: string | null }) =>
    fetchJSON<{ question: string; strategies: CompareStrategyResult[] }>(`${API_BASE}/compare`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  evaluate: (strategy: RetrievalStrategy) =>
    fetchJSON<EvalResponse>(`${API_BASE}/evaluate`, {
      method: "POST",
      body: JSON.stringify({ strategy }),
    }),

  reindex: (payload: {
    chunk_strategy: "fixed" | "recursive" | "semantic";
    loader: "pypdf" | "pdfplumber";
    vector_provider: "chroma" | "faiss";
  }) =>
    fetchJSON<{
      papers_indexed: number;
      chunks_indexed: number;
      elapsed_sec: number;
    }>(`${API_BASE}/reindex`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
