import { useState } from "react";
import { Activity, CheckCircle2, Loader2, Play, XCircle } from "lucide-react";
import { api } from "../api";
import { cn, formatLatency, formatScore } from "../lib/utils";
import type { EvalResponse, RetrievalStrategy } from "../types";

export function EvaluateView() {
  const [strategy, setStrategy] = useState<RetrievalStrategy>("rerank");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<EvalResponse | null>(null);

  const runEval = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.evaluate(strategy);
      setReport(res);
    } catch (err: any) {
      setError(err.message || "Evaluation failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex-1 overflow-y-auto thin-scroll px-6 sm:px-10 py-8">
      <div className="max-w-[1040px] mx-auto space-y-6 animate-enter">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-border pb-5">
          <div>
            <h1 className="font-serif-editorial text-[30px] font-medium tracking-tight text-foreground">
              Live Evaluation
            </h1>
            <p className="text-[14px] text-muted-foreground mt-1">
              Runs the 10-query benchmark (6 in-domain + 4 out-of-domain refusal checks) live against your indexed corpus.
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as RetrievalStrategy)}
              className="rounded-xl border border-border bg-card px-3 py-2 text-[13px] font-medium text-foreground whitespace-nowrap focus:outline-none"
            >
              <option value="rerank">Cross-Encoder Rerank</option>
              <option value="hybrid">Hybrid (BM25 + Dense)</option>
              <option value="mmr">MMR Diversity</option>
              <option value="dense">Dense Cosine</option>
            </select>
            <button
              type="button"
              disabled={loading}
              onClick={runEval}
              className="press-subtle inline-flex items-center gap-2 rounded-xl bg-primary text-primary-foreground px-4 py-2 text-[13px] font-medium whitespace-nowrap hover:opacity-90 disabled:opacity-50 cursor-pointer shadow-xs"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              {loading ? "Running suite…" : "Run benchmark"}
            </button>
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-destructive/30 bg-destructive/5 px-4 py-3 text-[13px] text-destructive">
            {error}
          </div>
        )}

        {report && (
          <div className="space-y-6 animate-enter">
            {/* KPI summary cards */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3.5">
              <div className="rounded-2xl border border-border bg-card p-4">
                <div className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                  Refusal Accuracy
                </div>
                <div className="font-mono-meta text-[26px] font-semibold text-foreground mt-1">
                  {report.summary.refusal_accuracy}%
                </div>
                <div className="text-[11.5px] text-muted-foreground mt-0.5">
                  Across {report.summary.total_queries} test queries
                </div>
              </div>

              <div className="rounded-2xl border border-border bg-card p-4">
                <div className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                  Out-of-Domain Refusal
                </div>
                <div className="font-mono-meta text-[26px] font-semibold text-foreground mt-1">
                  {report.summary.out_of_domain_refusal_rate}%
                </div>
                <div className="text-[11.5px] text-muted-foreground mt-0.5">
                  Hallucination guardrails
                </div>
              </div>

              <div className="rounded-2xl border border-border bg-card p-4">
                <div className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                  Citation Coverage
                </div>
                <div className="font-mono-meta text-[26px] font-semibold text-foreground mt-1">
                  {report.summary.citation_coverage}%
                </div>
                <div className="text-[11.5px] text-muted-foreground mt-0.5">
                  In-domain answers cited
                </div>
              </div>

              <div className="rounded-2xl border border-border bg-card p-4">
                <div className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                  Avg Latency
                </div>
                <div className="font-mono-meta text-[26px] font-semibold text-foreground mt-1">
                  {formatLatency(report.summary.avg_latency_ms)}
                </div>
                <div className="text-[11.5px] text-muted-foreground mt-0.5">
                  Avg confidence {formatScore(report.summary.avg_in_domain_confidence)}
                </div>
              </div>
            </div>

            {/* Results table */}
            <div className="rounded-2xl border border-border bg-card overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-border bg-muted/40 text-[11px] uppercase tracking-wider text-muted-foreground">
                      <th className="py-3 px-4 font-semibold">Question</th>
                      <th className="py-3 px-3 font-semibold">Type</th>
                      <th className="py-3 px-3 font-semibold">Check</th>
                      <th className="py-3 px-3 font-semibold">Top Source</th>
                      <th className="py-3 px-3 font-semibold text-right">Score</th>
                      <th className="py-3 px-4 font-semibold text-right">Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border text-[13px]">
                    {report.results.map((r, i) => (
                      <tr key={i} className="hover:bg-muted/30 transition-colors">
                        <td className="py-3 px-4 max-w-[360px]">
                          <div className="font-medium text-foreground">{r.question}</div>
                          <div className="text-[11.5px] text-muted-foreground line-clamp-1 mt-0.5">
                            {r.answer_preview}
                          </div>
                        </td>
                        <td className="py-3 px-3 whitespace-nowrap">
                          <span
                            className={cn(
                              "font-mono-meta text-[10.5px] px-2 py-0.5 rounded-full",
                              r.expected_refusal
                                ? "bg-[var(--warning-bg)] text-[var(--warning)]"
                                : "bg-accent text-accent-foreground",
                            )}
                          >
                            {r.expected_refusal ? "Refusal" : "In-domain"}
                          </span>
                        </td>
                        <td className="py-3 px-3 whitespace-nowrap">
                          {r.refusal_correct && r.has_citations ? (
                            <span className="inline-flex items-center gap-1 text-[12px] font-medium text-[var(--success)]">
                              <CheckCircle2 className="h-3.5 w-3.5" /> Pass
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 text-[12px] font-medium text-destructive">
                              <XCircle className="h-3.5 w-3.5" /> Fail
                            </span>
                          )}
                        </td>
                        <td className="py-3 px-3 max-w-[200px] truncate text-muted-foreground">
                          {r.top_source}
                          {r.top_page ? ` (p.${r.top_page})` : ""}
                        </td>
                        <td className="py-3 px-3 text-right font-mono-meta text-muted-foreground">
                          {formatScore(r.confidence)}
                        </td>
                        <td className="py-3 px-4 text-right font-mono-meta text-muted-foreground">
                          {formatLatency(r.latency_ms)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {!report && !loading && (
          <div className="rounded-2xl border border-dashed border-border py-16 flex flex-col items-center text-center text-muted-foreground gap-2">
            <Activity className="h-6 w-6 opacity-50" />
            <p className="text-[13.5px]">
              No hardcoded metrics here — click <span className="font-medium text-foreground">Run benchmark</span> to measure live performance on your corpus.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
