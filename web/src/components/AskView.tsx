import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  BookMarked,
  Check,
  Copy,
  ExternalLink,
  Globe,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import { cn, formatLatency, formatScore } from "../lib/utils";
import type {
  ChatTurn,
  DocumentInspectorTarget,
  Paper,
  RetrievalStrategy,
  SourceChunk,
} from "../types";
import { Composer } from "./Composer";
import { SourceCard, SourceChip } from "./SourceChip";

interface AskViewProps {
  turns: ChatTurn[];
  draft: string;
  onChangeDraft: (val: string) => void;
  onSend: (overrideQuestion?: string) => void;
  onRegenerate: (assistantTurnId: string) => void;
  onFeedback: (turnId: string, fb: "up" | "down") => void;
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
  inspectorTarget: DocumentInspectorTarget | null;
  onInspectSource: (src: SourceChunk) => void;
}

const STARTER_PROMPTS = [
  {
    tag: "Architecture",
    title: "Transformer self-attention",
    question: "How does multi-head self-attention work in the Transformer architecture?",
  },
  {
    tag: "Fine-Tuning",
    title: "LoRA vs full fine-tuning",
    question: "How does LoRA reduce trainable parameters compared to full fine-tuning?",
  },
  {
    tag: "Quantization",
    title: "QLoRA & 4-bit NormalFloat",
    question: "What is QLoRA and how does 4-bit NormalFloat quantization work?",
  },
  {
    tag: "RAG & Grounding",
    title: "RAG parametric memory",
    question: "How does Retrieval-Augmented Generation combine parametric and non-parametric memory?",
  },
];

/**
 * Renders assistant answer text with inline `[1]`/`[2]` citation markers
 * replaced by interactive 21st.dev "Source Document" style chips.
 */
function AnswerBody({
  text,
  sources,
  inspectorTarget,
  onInspectSource,
}: {
  text: string;
  sources?: SourceChunk[];
  inspectorTarget: DocumentInspectorTarget | null;
  onInspectSource: (src: SourceChunk) => void;
}) {
  const paragraphs = text.split(/\n{2,}/);
  return (
    <div className="space-y-3 text-[15px] leading-[1.7] text-foreground">
      {paragraphs.map((para, pIdx) => {
        const parts = para.split(/(\[\d+\])/g);
        return (
          <p key={pIdx}>
            {parts.map((part, idx) => {
              const match = part.match(/^\[(\d+)\]$/);
              if (match && sources && sources.length > 0) {
                const num = Number(match[1]);
                const src = sources.find((s) => s.index === num);
                if (src) {
                  const isActive =
                    inspectorTarget?.filename === src.source &&
                    inspectorTarget?.page === src.page &&
                    inspectorTarget?.index === src.index;
                  return (
                    <SourceChip
                      key={idx}
                      source={src}
                      active={isActive}
                      onClick={() => onInspectSource(src)}
                    />
                  );
                }
              }
              return <span key={idx}>{part}</span>;
            })}
          </p>
        );
      })}
    </div>
  );
}

export function AskView({
  turns,
  draft,
  onChangeDraft,
  onSend,
  onRegenerate,
  onFeedback,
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
  inspectorTarget,
  onInspectSource,
}: AskViewProps) {
  const endRef = useRef<HTMLDivElement>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns.length, loading]);

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
  };

  // Empty editorial state
  if (turns.length === 0) {
    return (
      <div className="flex-1 overflow-y-auto thin-scroll flex flex-col items-center justify-center px-6 py-10">
        <div className="w-full max-w-[740px] flex flex-col items-center text-center animate-enter">
          <div className="inline-flex items-center gap-1.5 rounded-full border border-border bg-card px-3 py-1 text-[11.5px] font-medium text-muted-foreground mb-5 shadow-xs">
            <BookMarked className="h-3.5 w-3.5 text-primary" />
            <span>Grounded over {papers.length} seminal AI &amp; LLM papers</span>
          </div>

          <h1 className="font-serif-editorial text-[34px] sm:text-[42px] font-medium tracking-tight text-foreground leading-[1.15] mb-3">
            Ask anything across your research library
          </h1>
          <p className="text-[15px] text-muted-foreground max-w-[540px] leading-relaxed mb-8">
            Every claim links straight back to the exact PDF page and passage. Switch between Dense, MMR, Hybrid BM25, and Cross-Encoder reranking live.
          </p>

          <div className="w-full text-left mb-7">
            <Composer
              value={draft}
              onChange={onChangeDraft}
              onSubmit={() => onSend()}
              loading={loading}
              strategy={strategy}
              onChangeStrategy={onChangeStrategy}
              topK={topK}
              onChangeTopK={onChangeTopK}
              webFallback={webFallback}
              onChangeWebFallback={onChangeWebFallback}
              paperFilter={paperFilter}
              onChangePaperFilter={onChangePaperFilter}
              papers={papers}
              elevated
            />
          </div>

          {/* Starter prompt cards */}
          <div className="w-full grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-left">
            {STARTER_PROMPTS.map((item) => (
              <button
                key={item.title}
                type="button"
                onClick={() => onSend(item.question)}
                className="press-subtle group rounded-xl border border-border bg-card hover:bg-muted/60 hover:border-border-strong p-3.5 text-left cursor-pointer transition-colors"
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="font-mono-meta text-[10.5px] uppercase tracking-wider text-muted-foreground">
                    {item.tag}
                  </span>
                  <Sparkles className="h-3 w-3 text-muted-foreground/50 group-hover:text-primary transition-colors" />
                </div>
                <div className="text-[13.5px] font-medium text-foreground mb-0.5">
                  {item.title}
                </div>
                <div className="text-[12px] text-muted-foreground line-clamp-1">
                  {item.question}
                </div>
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 flex flex-col min-h-0">
      {/* Scrollable conversation transcript */}
      <div className="flex-1 overflow-y-auto thin-scroll px-5 sm:px-8 py-6">
        <div className="max-w-[780px] mx-auto space-y-8">
          {turns.map((turn) => {
            if (turn.role === "user") {
              return (
                <div key={turn.id} className="flex justify-end animate-enter">
                  <div className="max-w-[82%] rounded-2xl rounded-tr-md bg-secondary text-foreground px-4 py-2.5 text-[14.5px] leading-relaxed border border-border/60">
                    {turn.content}
                  </div>
                </div>
              );
            }

            if (turn.error) {
              return (
                <div
                  key={turn.id}
                  className="animate-enter rounded-xl border border-destructive/30 bg-destructive/5 px-4 py-3 text-[13.5px] text-destructive flex items-center gap-2.5"
                >
                  <AlertCircle className="h-4 w-4 shrink-0" />
                  <span>{turn.error}</span>
                </div>
              );
            }

            return (
              <div key={turn.id} className="animate-enter space-y-3.5">
                {/* Assistant status bar */}
                <div className="flex flex-wrap items-center gap-2">
                  <div className="h-6 w-6 rounded-md bg-primary text-primary-foreground flex items-center justify-center font-serif-editorial text-[12px] font-semibold">
                    P
                  </div>
                  <span className="text-[13px] font-semibold text-foreground">PaperLens</span>
                  {turn.refusal ? (
                    <span className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium bg-[var(--warning-bg)] text-[var(--warning)] border border-amber-300/40 dark:border-amber-500/25">
                      <AlertCircle className="h-3 w-3" />
                      Refused · Out of corpus
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium bg-[var(--success-bg)] text-[var(--success)] border border-emerald-300/40 dark:border-emerald-500/25">
                      <ShieldCheck className="h-3 w-3" />
                      Grounded · {turn.confidence !== undefined ? formatScore(turn.confidence) : "—"}
                    </span>
                  )}
                  {turn.strategy && (
                    <span className="font-mono-meta text-[10.5px] uppercase text-muted-foreground px-1.5 py-0.5 rounded bg-muted">
                      {turn.strategy}
                    </span>
                  )}
                  {turn.latency_ms !== undefined && (
                    <span className="font-mono-meta text-[10.5px] text-muted-foreground">
                      {formatLatency(turn.latency_ms)}
                    </span>
                  )}
                </div>

                {/* Answer prose with clickable inline citation chips */}
                <div className="pl-0 sm:pl-8">
                  <AnswerBody
                    text={turn.content}
                    sources={turn.sources}
                    inspectorTarget={inspectorTarget}
                    onInspectSource={onInspectSource}
                  />

                  {/* Optional Corrective Web Search Fallback */}
                  {turn.web_sources && turn.web_sources.length > 0 && (
                    <div className="mt-4 rounded-xl border border-border bg-muted/40 p-3.5 space-y-2">
                      <div className="flex items-center gap-1.5 text-[12px] font-medium text-foreground">
                        <Globe className="h-3.5 w-3.5 text-primary" />
                        Web Fallback Results (DuckDuckGo)
                      </div>
                      <div className="space-y-2">
                        {turn.web_sources.map((w, idx) => (
                          <a
                            key={idx}
                            href={w.url}
                            target="_blank"
                            rel="noreferrer"
                            className="block rounded-lg border border-border bg-card px-3 py-2 hover:border-border-strong transition-colors"
                          >
                            <div className="flex items-center justify-between gap-2 text-[12.5px] font-medium text-foreground">
                              <span className="truncate">{w.title}</span>
                              <ExternalLink className="h-3 w-3 shrink-0 text-muted-foreground" />
                            </div>
                            <p className="text-[11.5px] text-muted-foreground line-clamp-2 mt-0.5">
                              {w.snippet}
                            </p>
                          </a>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Retrieved Sources strip */}
                  {!turn.refusal && turn.sources && turn.sources.length > 0 && (
                    <div className="mt-4 space-y-2">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                        Cited Passages ({turn.sources.length})
                      </div>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                        {turn.sources.slice(0, 4).map((src) => {
                          const isActive =
                            inspectorTarget?.filename === src.source &&
                            inspectorTarget?.page === src.page &&
                            inspectorTarget?.index === src.index;
                          return (
                            <SourceCard
                              key={`${turn.id}-${src.index}`}
                              source={src}
                              active={isActive}
                              onClick={() => onInspectSource(src)}
                            />
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* Action row inspired by 21st.dev chat-02 */}
                  <div className="flex items-center gap-1 mt-3 text-muted-foreground">
                    <button
                      type="button"
                      onClick={() => handleCopy(turn.id, turn.content)}
                      title="Copy answer"
                      className="press-subtle inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11.5px] hover:bg-secondary hover:text-foreground cursor-pointer"
                    >
                      {copiedId === turn.id ? (
                        <>
                          <Check className="h-3.5 w-3.5 text-emerald-600" />
                          <span>Copied</span>
                        </>
                      ) : (
                        <>
                          <Copy className="h-3.5 w-3.5" />
                          <span>Copy</span>
                        </>
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => onRegenerate(turn.id)}
                      disabled={loading}
                      title="Regenerate with current strategy"
                      className="press-subtle inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11.5px] hover:bg-secondary hover:text-foreground disabled:opacity-40 cursor-pointer"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      <span>Retry</span>
                    </button>
                    <div className="h-3 w-px bg-border mx-1" />
                    <button
                      type="button"
                      aria-label="Helpful"
                      onClick={() => onFeedback(turn.id, "up")}
                      className={cn(
                        "press-subtle p-1 rounded-md hover:bg-secondary cursor-pointer",
                        turn.feedback === "up" && "text-emerald-600 bg-[var(--success-bg)]",
                      )}
                    >
                      <ThumbsUp className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      aria-label="Not helpful"
                      onClick={() => onFeedback(turn.id, "down")}
                      className={cn(
                        "press-subtle p-1 rounded-md hover:bg-secondary cursor-pointer",
                        turn.feedback === "down" && "text-destructive bg-destructive/10",
                      )}
                    >
                      <ThumbsDown className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              </div>
            );
          })}

          {loading && (
            <div className="animate-enter flex items-center gap-3 pl-0 sm:pl-8 text-[13.5px] text-muted-foreground">
              <div className="flex items-center gap-1">
                <span className="h-1.5 w-1.5 rounded-full bg-primary/70 animate-bounce [animation-delay:-0.2s]" />
                <span className="h-1.5 w-1.5 rounded-full bg-primary/70 animate-bounce [animation-delay:-0.1s]" />
                <span className="h-1.5 w-1.5 rounded-full bg-primary/70 animate-bounce" />
              </div>
              <span>Searching passages &amp; verifying citations with {strategy}…</span>
            </div>
          )}

          <div ref={endRef} />
        </div>
      </div>

      {/* Bottom sticky composer */}
      <div className="px-5 sm:px-8 pb-5 pt-2 bg-gradient-to-t from-background via-background to-transparent">
        <div className="max-w-[780px] mx-auto">
          <Composer
            value={draft}
            onChange={onChangeDraft}
            onSubmit={() => onSend()}
            loading={loading}
            strategy={strategy}
            onChangeStrategy={onChangeStrategy}
            topK={topK}
            onChangeTopK={onChangeTopK}
            webFallback={webFallback}
            onChangeWebFallback={onChangeWebFallback}
            paperFilter={paperFilter}
            onChangePaperFilter={onChangePaperFilter}
            papers={papers}
          />
          <p className="text-center text-[11px] text-muted-foreground mt-2">
            Answers cite only indexed passages. Toggle <span className="font-medium">Web fallback</span> for out-of-corpus queries.
          </p>
        </div>
      </div>
    </div>
  );
}
