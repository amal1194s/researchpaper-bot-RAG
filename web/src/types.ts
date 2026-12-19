export type RetrievalStrategy = "rerank" | "hybrid" | "mmr" | "dense";

export interface HealthStatus {
  status: string;
  paper_count: number;
  chunk_count: number;
  vector_provider: string;
  chunk_strategy: string;
  embedder: string;
  embedder_fallback: boolean;
  llm_mode: string;
  openai_configured: boolean;
  last_indexed_at: string | null;
}

export interface Paper {
  filename: string;
  title: string;
  authors: string;
  year: number | null;
  arxiv_id: string | null;
  category: string;
  summary: string;
  pages: number;
  chunks: number;
  size_kb: number;
}

export interface PaperPage {
  filename: string;
  title: string;
  authors: string;
  year: number | null;
  page: number;
  total_pages: number;
  text: string;
}

export interface SourceChunk {
  index: number;
  title: string;
  source: string;
  page: number;
  snippet: string;
  text: string;
  score: number;
  chunk_id?: string | null;
}

export interface WebSource {
  title: string;
  url: string;
  snippet: string;
}

export interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: number;
  strategy?: RetrievalStrategy;
  sources?: SourceChunk[];
  web_sources?: WebSource[];
  refusal?: boolean;
  confidence?: number;
  llm_mode?: string;
  latency_ms?: number;
  feedback?: "up" | "down" | null;
  error?: string;
}

export interface ConversationThread {
  id: string;
  title: string;
  updatedAt: number;
  turns: ChatTurn[];
}

export interface CompareStrategyResult {
  strategy: RetrievalStrategy;
  label: string;
  latency_ms: number;
  top_score: number;
  unique_papers: number;
  results: {
    rank: number;
    title: string;
    source: string;
    page: number;
    score: number;
    snippet: string;
    text: string;
  }[];
}

export interface EvalResultItem {
  question: string;
  answer_preview: string;
  expected_refusal: boolean;
  is_refusal: boolean;
  refusal_correct: boolean;
  has_citations: boolean;
  confidence: number;
  latency_ms: number;
  top_source: string;
  top_page: number | null;
}

export interface EvalResponse {
  strategy: string;
  summary: {
    total_queries: number;
    refusal_accuracy: number;
    out_of_domain_refusal_rate: number;
    citation_coverage: number;
    avg_latency_ms: number;
    avg_in_domain_confidence: number;
  };
  results: EvalResultItem[];
}

export interface DocumentInspectorTarget {
  filename: string;
  title: string;
  page: number;
  quote?: string;
  score?: number;
  index?: number;
}
