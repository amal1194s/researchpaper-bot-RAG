import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  ChevronDown,
  Globe,
  Layers,
  Loader2,
  SlidersHorizontal,
} from "lucide-react";
import { cn, formatShortTitle } from "../lib/utils";
import type { Paper, RetrievalStrategy } from "../types";

interface ComposerProps {
  value: string;
  onChange: (val: string) => void;
  onSubmit: () => void;
  loading: boolean;
  strategy: RetrievalStrategy;
  onChangeStrategy: (s: RetrievalStrategy) => void;
  topK: number;
  onChangeTopK: (k: number) => void;
  webFallback: boolean;
  onChangeWebFallback: (v: boolean) => void;
  paperFilter: string | null;
  onChangePaperFilter: (f: string | null) => void;
  papers: Paper[];
  placeholder?: string;
  elevated?: boolean;
}

const STRATEGIES: { id: RetrievalStrategy; label: string; hint: string }[] = [
  { id: "rerank", label: "Rerank", hint: "Hybrid + Cross-Encoder" },
  { id: "hybrid", label: "Hybrid", hint: "BM25 + Dense Vector" },
  { id: "mmr", label: "MMR", hint: "Relevance + Diversity" },
  { id: "dense", label: "Dense", hint: "Cosine Similarity" },
];

/**
 * Refined AI composer inspired by 21st.dev "Chat with Model Menu" (#28331).
 */
export function Composer({
  value,
  onChange,
  onSubmit,
  loading,
  strategy,
  onChangeStrategy,
  topK,
  onChangeTopK,
  webFallback,
  onChangeWebFallback,
  paperFilter,
  onChangePaperFilter,
  papers,
  placeholder = "Ask a question grounded in your research papers…",
  elevated,
}: ComposerProps) {
  const taRef = useRef<HTMLTextAreaElement>(null);
  const [strategyOpen, setStrategyOpen] = useState(false);
  const [scopeOpen, setScopeOpen] = useState(false);

  useEffect(() => {
    const el = taRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [value]);

  const currentStrategy = STRATEGIES.find((s) => s.id === strategy) || STRATEGIES[0];
  const currentPaper = papers.find((p) => p.filename === paperFilter);

  return (
    <div
      className={cn(
        "relative rounded-2xl border bg-card transition-[border-color,box-shadow] duration-150 focus-within:border-border-strong",
        elevated
          ? "shadow-[0_4px_24px_-6px_rgba(15,41,66,0.09)] dark:shadow-[0_8px_28px_-8px_rgba(0,0,0,0.45)]"
          : "shadow-xs",
      )}
    >
      <textarea
        ref={taRef}
        rows={1}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            if (value.trim() && !loading) onSubmit();
          }
        }}
        placeholder={placeholder}
        className="w-full resize-none bg-transparent px-4 pt-3.5 pb-2 text-[14.5px] leading-relaxed text-foreground placeholder:text-muted-foreground/80 focus:outline-none min-h-[48px] max-h-[180px]"
      />

      {/* Bottom control bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 pb-2.5 pt-1">
        <div className="flex flex-wrap items-center gap-1.5">
          {/* Strategy dropdown */}
          <div className="relative">
            <button
              type="button"
              onClick={() => {
                setStrategyOpen((o) => !o);
                setScopeOpen(false);
              }}
              className="press-subtle inline-flex items-center gap-1.5 rounded-lg border border-border bg-muted/60 hover:bg-secondary px-2.5 py-1 text-[12px] font-medium text-foreground cursor-pointer"
            >
              <SlidersHorizontal className="h-3 w-3 text-muted-foreground" />
              {currentStrategy.label}
              <ChevronDown className="h-3 w-3 text-muted-foreground" />
            </button>
            {strategyOpen && (
              <div
                onMouseLeave={() => setStrategyOpen(false)}
                className="animate-enter absolute bottom-full left-0 mb-2 w-60 rounded-xl border border-border bg-popover p-1.5 shadow-lg z-30"
              >
                <div className="px-2.5 py-1 text-[10.5px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Retrieval Strategy
                </div>
                {STRATEGIES.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => {
                      onChangeStrategy(s.id);
                      setStrategyOpen(false);
                    }}
                    className={cn(
                      "w-full text-left rounded-lg px-2.5 py-1.5 flex items-center justify-between cursor-pointer transition-colors",
                      strategy === s.id
                        ? "bg-accent text-accent-foreground"
                        : "hover:bg-muted text-foreground",
                    )}
                  >
                    <div>
                      <div className="text-[12.5px] font-medium">{s.label}</div>
                      <div className="text-[11px] text-muted-foreground">{s.hint}</div>
                    </div>
                    {strategy === s.id && (
                      <span className="h-1.5 w-1.5 rounded-full bg-primary" />
                    )}
                  </button>
                ))}
                <div className="mt-1.5 pt-1.5 border-t border-border px-2.5 pb-1 flex items-center justify-between">
                  <span className="text-[11.5px] text-muted-foreground">Top-K chunks</span>
                  <div className="flex items-center gap-1">
                    {[3, 4, 6].map((k) => (
                      <button
                        key={k}
                        type="button"
                        onClick={() => onChangeTopK(k)}
                        className={cn(
                          "font-mono-meta h-6 w-6 rounded-md text-[11px] font-medium cursor-pointer",
                          topK === k
                            ? "bg-primary text-primary-foreground"
                            : "bg-muted text-muted-foreground hover:text-foreground",
                        )}
                      >
                        {k}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Paper scope filter */}
          <div className="relative">
            <button
              type="button"
              onClick={() => {
                setScopeOpen((o) => !o);
                setStrategyOpen(false);
              }}
              className={cn(
                "press-subtle inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[12px] font-medium cursor-pointer",
                currentPaper
                  ? "border-primary/30 bg-accent text-accent-foreground"
                  : "border-border bg-muted/60 hover:bg-secondary text-foreground",
              )}
            >
              <Layers className="h-3 w-3 opacity-70" />
              <span className="max-w-[140px] truncate">
                {currentPaper ? formatShortTitle(currentPaper.title) : "All papers"}
              </span>
              <ChevronDown className="h-3 w-3 opacity-60" />
            </button>
            {scopeOpen && (
              <div
                onMouseLeave={() => setScopeOpen(false)}
                className="animate-enter absolute bottom-full left-0 mb-2 w-72 max-h-72 overflow-y-auto thin-scroll rounded-xl border border-border bg-popover p-1.5 shadow-lg z-30"
              >
                <div className="px-2.5 py-1 text-[10.5px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Search Scope
                </div>
                <button
                  type="button"
                  onClick={() => {
                    onChangePaperFilter(null);
                    setScopeOpen(false);
                  }}
                  className={cn(
                    "w-full text-left rounded-lg px-2.5 py-1.5 text-[12.5px] font-medium cursor-pointer",
                    !paperFilter ? "bg-accent text-accent-foreground" : "hover:bg-muted text-foreground",
                  )}
                >
                  All papers ({papers.length})
                </button>
                {papers.map((p) => (
                  <button
                    key={p.filename}
                    type="button"
                    onClick={() => {
                      onChangePaperFilter(p.filename);
                      setScopeOpen(false);
                    }}
                    className={cn(
                      "w-full text-left rounded-lg px-2.5 py-1.5 cursor-pointer",
                      paperFilter === p.filename
                        ? "bg-accent text-accent-foreground"
                        : "hover:bg-muted text-foreground",
                    )}
                  >
                    <div className="text-[12.5px] font-medium truncate">{p.title}</div>
                    <div className="text-[10.5px] text-muted-foreground">
                      {p.authors} {p.year ? `· ${p.year}` : ""}
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Web fallback toggle */}
          <button
            type="button"
            onClick={() => onChangeWebFallback(!webFallback)}
            title="Search the web via DuckDuckGo when local papers don't contain the answer"
            className={cn(
              "press-subtle inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[12px] font-medium cursor-pointer",
              webFallback
                ? "border-primary/30 bg-accent text-accent-foreground"
                : "border-border bg-transparent text-muted-foreground hover:text-foreground hover:bg-muted/60",
            )}
          >
            <Globe className="h-3 w-3" />
            Web fallback
          </button>
        </div>

        <button
          type="button"
          disabled={!value.trim() || loading}
          onClick={onSubmit}
          aria-label="Send question"
          className="press-subtle h-8 w-8 rounded-full bg-primary text-primary-foreground flex items-center justify-center disabled:opacity-35 hover:opacity-90 cursor-pointer shrink-0"
        >
          {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <ArrowUp className="h-4 w-4" />}
        </button>
      </div>
    </div>
  );
}
