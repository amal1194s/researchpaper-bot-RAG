import { useRef, useState } from "react";
import {
  BookOpen,
  ExternalLink,
  FileUp,
  Loader2,
  MessageSquarePlus,
  RefreshCw,
  Search,
} from "lucide-react";
import { api } from "../api";
import { cn } from "../lib/utils";
import type { Paper } from "../types";

interface LibraryViewProps {
  papers: Paper[];
  onOpenPaper: (paper: Paper) => void;
  onFocusChat: (paper: Paper) => void;
  onCorpusUpdated: () => void;
}

export function LibraryView({
  papers,
  onOpenPaper,
  onFocusChat,
  onCorpusUpdated,
}: LibraryViewProps) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("All");
  const [uploading, setUploading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [chunkStrategy, setChunkStrategy] = useState<"recursive" | "fixed" | "semantic">("recursive");
  const [loader, setLoader] = useState<"pypdf" | "pdfplumber">("pypdf");
  const [reindexing, setReindexing] = useState(false);
  const [reindexMsg, setReindexMsg] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const categories = ["All", ...Array.from(new Set(papers.map((p) => p.category)))];

  const filtered = papers.filter((p) => {
    const matchesCat = category === "All" || p.category === category;
    const q = query.trim().toLowerCase();
    const matchesQ =
      !q ||
      p.title.toLowerCase().includes(q) ||
      p.authors.toLowerCase().includes(q) ||
      p.summary.toLowerCase().includes(q);
    return matchesCat && matchesQ;
  });

  const handleUpload = async (file: File | null) => {
    if (!file) return;
    setUploading(true);
    setUploadNotice(null);
    try {
      const res = await api.uploadPaper(file);
      setUploadNotice(
        `Indexed "${res.paper.title}" — ${res.indexed.pages} pages, ${res.indexed.chunks} chunks.`,
      );
      onCorpusUpdated();
    } catch (err: any) {
      setUploadNotice(`Upload failed: ${err.message}`);
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  };

  const handleReindex = async () => {
    setReindexing(true);
    setReindexMsg(null);
    try {
      const res = await api.reindex({
        chunk_strategy: chunkStrategy,
        loader,
        vector_provider: "chroma",
      });
      setReindexMsg(
        `Re-indexed ${res.papers_indexed} papers into ${res.chunks_indexed.toLocaleString()} chunks (${res.elapsed_sec}s).`,
      );
      onCorpusUpdated();
    } catch (err: any) {
      setReindexMsg(`Re-index failed: ${err.message}`);
    } finally {
      setReindexing(false);
    }
  };

  const totalPages = papers.reduce((acc, p) => acc + (p.pages || 0), 0);
  const totalChunks = papers.reduce((acc, p) => acc + (p.chunks || 0), 0);

  return (
    <div className="flex-1 overflow-y-auto thin-scroll px-6 sm:px-10 py-8">
      <div className="max-w-[1040px] mx-auto space-y-6 animate-enter">
        {/* Header */}
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-border pb-5">
          <div>
            <h1 className="font-serif-editorial text-[30px] font-medium tracking-tight text-foreground leading-tight">
              Paper Library
            </h1>
            <p className="text-[14px] text-muted-foreground mt-1">
              {papers.length} papers · {totalPages} pages · {totalChunks.toLocaleString()} searchable vector chunks
            </p>
          </div>
          <div className="flex items-center gap-2">
            <input
              ref={fileRef}
              type="file"
              accept="application/pdf"
              className="hidden"
              onChange={(e) => handleUpload(e.target.files?.[0] || null)}
            />
            <button
              type="button"
              disabled={uploading}
              onClick={() => fileRef.current?.click()}
              className="press-subtle inline-flex items-center gap-2 rounded-xl bg-primary text-primary-foreground px-4 py-2 text-[13px] font-medium hover:opacity-90 disabled:opacity-50 cursor-pointer shadow-xs"
            >
              {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileUp className="h-4 w-4" />}
              {uploading ? "Indexing PDF…" : "Upload PDF"}
            </button>
          </div>
        </div>

        {uploadNotice && (
          <div className="rounded-xl border border-border bg-card px-4 py-2.5 text-[13px] text-foreground">
            {uploadNotice}
          </div>
        )}

        {/* Filter bar */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="relative flex-1 min-w-[200px] max-w-sm">
            <Search className="h-4 w-4 text-muted-foreground absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search titles, authors, topics…"
              className="w-full rounded-xl border border-border bg-card pl-9 pr-3 py-2 text-[13px] text-foreground placeholder:text-muted-foreground focus:outline-none focus:border-border-strong"
            />
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {categories.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCategory(cat)}
                className={cn(
                  "press-subtle rounded-full px-3 py-1 text-[12px] font-medium border cursor-pointer",
                  category === cat
                    ? "bg-primary text-primary-foreground border-primary"
                    : "bg-card text-muted-foreground border-border hover:text-foreground hover:border-border-strong",
                )}
              >
                {cat}
              </button>
            ))}
          </div>
        </div>

        {/* Paper Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
          {filtered.map((paper) => (
            <div
              key={paper.filename}
              className="min-w-0 rounded-2xl border border-border bg-card p-5 flex flex-col gap-3 hover:border-border-strong transition-colors"
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="font-mono-meta text-[10.5px] uppercase tracking-wider px-2 py-0.5 rounded-md bg-secondary text-secondary-foreground font-medium whitespace-nowrap">
                    {paper.category}
                  </span>
                  {paper.year && (
                    <span className="font-mono-meta text-[11px] text-muted-foreground">
                      {paper.year}
                    </span>
                  )}
                </div>
                {paper.arxiv_id && (
                  <a
                    href={`https://arxiv.org/abs/${paper.arxiv_id}`}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 font-mono-meta text-[11px] text-muted-foreground hover:text-foreground whitespace-nowrap shrink-0"
                  >
                    arXiv:{paper.arxiv_id}
                    <ExternalLink className="h-3 w-3" />
                  </a>
                )}
              </div>

              <div>
                <h3 className="font-serif-editorial text-[17.5px] font-medium text-foreground leading-snug">
                  {paper.title}
                </h3>
                <p className="text-[12.5px] text-muted-foreground mt-0.5">{paper.authors}</p>
              </div>

              <p className="text-[13px] text-muted-foreground leading-relaxed line-clamp-2">
                {paper.summary}
              </p>

              <div className="mt-auto pt-3 border-t border-border flex items-center justify-between gap-2">
                <div className="font-mono-meta text-[11px] text-muted-foreground">
                  {paper.pages} pp · {paper.chunks} chunks · {Math.round(paper.size_kb)} KB
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => onOpenPaper(paper)}
                    className="press-subtle inline-flex items-center gap-1 rounded-lg border border-border bg-muted/60 hover:bg-secondary px-2.5 py-1 text-[12px] font-medium text-foreground cursor-pointer"
                  >
                    <BookOpen className="h-3 w-3" />
                    Read
                  </button>
                  <button
                    type="button"
                    onClick={() => onFocusChat(paper)}
                    className="press-subtle inline-flex items-center gap-1 rounded-lg bg-accent text-accent-foreground hover:opacity-90 px-2.5 py-1 text-[12px] font-medium cursor-pointer"
                  >
                    <MessageSquarePlus className="h-3 w-3" />
                    Ask
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>

        {/* Pipeline Re-indexing Control Strip */}
        <div className="rounded-2xl border border-border bg-card p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h3 className="text-[14px] font-semibold text-foreground">Rebuild Vector Index</h3>
            <p className="text-[12.5px] text-muted-foreground mt-0.5">
              Switch PDF extraction loader or chunking strategy and re-embed all {papers.length} papers into ChromaDB.
            </p>
            {reindexMsg && (
              <p className="text-[12px] font-medium text-foreground mt-1.5">{reindexMsg}</p>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={loader}
              onChange={(e) => setLoader(e.target.value as "pypdf" | "pdfplumber")}
              className="rounded-lg border border-border bg-muted px-2.5 py-1.5 text-[12.5px] text-foreground focus:outline-none"
            >
              <option value="pypdf">PyPDF (fast)</option>
              <option value="pdfplumber">PDFPlumber (layout)</option>
            </select>
            <select
              value={chunkStrategy}
              onChange={(e) => setChunkStrategy(e.target.value as "recursive" | "fixed" | "semantic")}
              className="rounded-lg border border-border bg-muted px-2.5 py-1.5 text-[12.5px] text-foreground focus:outline-none"
            >
              <option value="recursive">Recursive (850/130)</option>
              <option value="fixed">Fixed (500/60)</option>
              <option value="semantic">Semantic (900 max)</option>
            </select>
            <button
              type="button"
              disabled={reindexing}
              onClick={handleReindex}
              className="press-subtle inline-flex items-center gap-1.5 rounded-lg border border-border bg-card hover:bg-secondary px-3 py-1.5 text-[12.5px] font-medium text-foreground disabled:opacity-50 cursor-pointer"
            >
              <RefreshCw className={cn("h-3.5 w-3.5", reindexing && "animate-spin")} />
              {reindexing ? "Indexing…" : "Re-index"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
