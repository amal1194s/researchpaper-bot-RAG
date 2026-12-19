import { useState } from "react";
import { ArrowRight, Columns2, Loader2 } from "lucide-react";
import { api } from "../api";
import { cn, formatLatency, formatScore, formatShortTitle } from "../lib/utils";
import type { CompareStrategyResult, DocumentInspectorTarget } from "../types";

interface CompareViewProps {
  onInspect: (target: DocumentInspectorTarget) => void;
}

const PRESETS = [
  "How does LoRA reduce GPU memory during fine-tuning?",
  "How does multi-head attention prevent vanishing context in Transformers?",
  "How does RLHF train reward models from human preferences?",
];

export function CompareView({ onInspect }: CompareViewProps) {
  const [question, setQuestion] = useState(PRESETS[0]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<{ question: string; strategies: CompareStrategyResult[] } | null>(
    null,
  );

  const runCompare = async (overrideQ?: string) => {
    const q = (overrideQ ?? question).trim();
    if (!q) return;
    if (overrideQ) setQuestion(overrideQ);
    setLoading(true);
    setError(null);
    try {
      const res = await api.compare({ question: q, k: 4, paper_filter: null });
      setData(res);
    } catch (err: any) {
      setError(err.message || "Comparison failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex-1 overflow-y-auto thin-scroll px-6 sm:px-10 py-8">
      <div className="max-w-[1160px] mx-auto space-y-6 animate-enter">
        <div className="border-b border-border pb-5">
          <h1 className="font-serif-editorial text-[30px] font-medium tracking-tight text-foreground">
            Compare Retrievers
          </h1>
          <p className="text-[14px] text-muted-foreground mt-1">
            Execute the exact same query across all four retrieval strategies simultaneously to inspect ranking, latency, and diversity.
          </p>
        </div>

        {/* Query input */}
        <div className="rounded-2xl border border-border bg-card p-3 flex flex-col sm:flex-row gap-2.5 shadow-xs">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && !loading && runCompare()}
            placeholder="Enter a technical question to compare across retrievers…"
            className="flex-1 bg-transparent px-3 py-1.5 text-[14.5px] text-foreground placeholder:text-muted-foreground focus:outline-none"
          />
          <button
            type="button"
            disabled={loading || !question.trim()}
            onClick={() => runCompare()}
            className="press-subtle inline-flex items-center justify-center gap-2 rounded-xl bg-primary text-primary-foreground px-4 py-2 text-[13px] font-medium hover:opacity-90 disabled:opacity-45 cursor-pointer shrink-0"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Columns2 className="h-4 w-4" />}
            Run comparison
          </button>
        </div>

        {/* Preset chips */}
        <div className="flex flex-wrap gap-2">
          {PRESETS.map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => runCompare(p)}
              className="press-subtle rounded-full border border-border bg-card hover:bg-muted px-3 py-1 text-[12px] text-muted-foreground hover:text-foreground cursor-pointer"
            >
              {p}
            </button>
          ))}
        </div>

        {error && (
          <div className="rounded-xl border border-destructive/30 bg-destructive/5 px-4 py-3 text-[13px] text-destructive">
            {error}
          </div>
        )}

        {data && (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4 animate-enter">
            {data.strategies.map((s) => {
              const isBest =
                s.top_score === Math.max(...data.strategies.map((x) => x.top_score)) &&
                s.top_score > 0;
              return (
                <div
                  key={s.strategy}
                  className={cn(
                    "rounded-2xl border bg-card flex flex-col overflow-hidden",
                    isBest ? "border-primary/40 ring-1 ring-primary/15" : "border-border",
                  )}
                >
                  <div className="p-4 border-b border-border bg-muted/35 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13.5px] font-semibold text-foreground">
                        {s.label}
                      </span>
                      {isBest && (
                        <span className="font-mono-meta text-[10px] uppercase px-1.5 py-0.5 rounded bg-primary text-primary-foreground">
                          Top score
                        </span>
                      )}
                    </div>
                    <div className="grid grid-cols-3 gap-2 pt-1">
                      <div>
                        <div className="text-[10px] uppercase text-muted-foreground">Top</div>
                        <div className="font-mono-meta text-[13px] font-semibold text-foreground">
                          {formatScore(s.top_score)}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] uppercase text-muted-foreground">Latency</div>
                        <div className="font-mono-meta text-[13px] font-semibold text-foreground">
                          {formatLatency(s.latency_ms)}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] uppercase text-muted-foreground">Papers</div>
                        <div className="font-mono-meta text-[13px] font-semibold text-foreground">
                          {s.unique_papers}
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="p-3 space-y-2 flex-1">
                    {s.results.map((r) => (
                      <button
                        key={`${s.strategy}-${r.rank}`}
                        type="button"
                        onClick={() =>
                          onInspect({
                            filename: r.source,
                            title: r.title,
                            page: r.page,
                            quote: r.text,
                            score: r.score,
                            index: r.rank,
                          })
                        }
                        className="press-subtle w-full text-left rounded-xl border border-border hover:border-border-strong bg-background/60 hover:bg-muted/60 p-2.5 space-y-1 cursor-pointer"
                      >
                        <div className="flex items-center justify-between gap-1.5">
                          <span className="font-mono-meta text-[10.5px] font-semibold text-primary">
                            #{r.rank} · {formatScore(r.score)}
                          </span>
                          <span className="font-mono-meta text-[10px] text-muted-foreground">
                            p.{r.page}
                          </span>
                        </div>
                        <div className="text-[12px] font-medium text-foreground truncate">
                          {formatShortTitle(r.title)}
                        </div>
                        <p className="font-serif-editorial text-[11.5px] text-muted-foreground line-clamp-3 leading-relaxed">
                          “{r.snippet}”
                        </p>
                      </button>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {!data && !loading && (
          <div className="rounded-2xl border border-dashed border-border py-16 flex flex-col items-center text-center text-muted-foreground gap-2">
            <Columns2 className="h-6 w-6 opacity-50" />
            <p className="text-[13.5px]">Run a query above to compare retrieval rankings side by side.</p>
            <button
              type="button"
              onClick={() => runCompare(PRESETS[0])}
              className="mt-1 inline-flex items-center gap-1 text-[12.5px] font-medium text-foreground hover:underline cursor-pointer"
            >
              Try the default LoRA query <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
