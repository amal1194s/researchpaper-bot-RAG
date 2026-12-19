import { useEffect, useMemo, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  FileText,
  Loader2,
  MessageSquarePlus,
  X,
} from "lucide-react";
import { api } from "../api";
import { cn, formatScore } from "../lib/utils";
import type { DocumentInspectorTarget, PaperPage } from "../types";

interface DocumentDrawerProps {
  target: DocumentInspectorTarget | null;
  onClose: () => void;
  onAskAboutPaper: (filename: string, title: string) => void;
}

/**
 * Splits page text and wraps the best matching excerpt from `quote` in a warm highlight mark.
 */
function renderHighlightedText(pageText: string, quote?: string) {
  if (!quote || quote.trim().length < 20) {
    return pageText.split(/\n{2,}/).map((para, i) => (
      <p key={i} className="mb-3.5 last:mb-0">
        {para}
      </p>
    ));
  }

  // Try matching a distinctive snippet from the quote
  const normalizedQuote = quote.replace(/\s+/g, " ").trim();
  const candidates = [
    normalizedQuote.slice(0, 120),
    normalizedQuote.slice(0, 75),
    normalizedQuote.slice(0, 48),
  ].filter((c) => c.length >= 24);

  const normPage = pageText.replace(/\s+/g, " ");
  let matchStart = -1;
  let matchLen = 0;

  for (const cand of candidates) {
    const idx = normPage.toLowerCase().indexOf(cand.toLowerCase());
    if (idx !== -1) {
      matchStart = idx;
      matchLen = Math.min(normalizedQuote.length, normPage.length - idx);
      break;
    }
  }

  if (matchStart === -1) {
    return pageText.split(/\n{2,}/).map((para, i) => (
      <p key={i} className="mb-3.5 last:mb-0">
        {para}
      </p>
    ));
  }

  const before = normPage.slice(0, matchStart);
  const hit = normPage.slice(matchStart, matchStart + matchLen);
  const after = normPage.slice(matchStart + matchLen);

  return (
    <div className="space-y-3 whitespace-pre-wrap">
      {before && <p className="text-muted-foreground">{before}</p>}
      <mark className="citation-mark block rounded-lg px-3 py-2 font-medium leading-relaxed border border-amber-300/60 dark:border-amber-500/30">
        {hit}
      </mark>
      {after && <p className="text-muted-foreground">{after}</p>}
    </div>
  );
}

export function DocumentDrawer({ target, onClose, onAskAboutPaper }: DocumentDrawerProps) {
  const [pageNum, setPageNum] = useState(1);
  const [pageData, setPageData] = useState<PaperPage | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (target) {
      setPageNum(target.page || 1);
    }
  }, [target?.filename, target?.page, target?.quote]);

  useEffect(() => {
    if (!target) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getPaperPage(target.filename, pageNum)
      .then((data) => {
        if (!cancelled) {
          setPageData(data);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err.message || "Could not load page text.");
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [target?.filename, pageNum]);

  const content = useMemo(() => {
    if (!pageData) return null;
    const activeQuote = target && pageNum === target.page ? target.quote : undefined;
    return renderHighlightedText(pageData.text, activeQuote);
  }, [pageData, target, pageNum]);

  if (!target) return null;

  const totalPages = pageData?.total_pages ?? 1;

  return (
    <aside className="animate-drawer w-full max-w-[400px] shrink-0 h-full border-l border-border bg-card flex flex-col z-20">
      {/* Header */}
      <div className="px-4 py-3.5 border-b border-border flex items-start justify-between gap-3">
        <div className="flex items-start gap-2.5 min-w-0">
          <div className="h-8 w-8 shrink-0 rounded-lg bg-secondary flex items-center justify-center text-foreground mt-0.5">
            <FileText className="h-4 w-4" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              {target.index && (
                <span className="font-mono-meta text-[10.5px] font-semibold px-1.5 py-0.5 rounded bg-primary text-primary-foreground">
                  [{target.index}]
                </span>
              )}
              <h3 className="text-[13.5px] font-semibold text-foreground truncate">
                {target.title}
              </h3>
            </div>
            <p className="font-mono-meta text-[11px] text-muted-foreground truncate mt-0.5">
              {target.filename}
              {pageData?.authors ? ` · ${pageData.authors}` : ""}
              {pageData?.year ? ` (${pageData.year})` : ""}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close document viewer"
          className="press-subtle p-1.5 rounded-lg text-muted-foreground hover:text-foreground hover:bg-secondary cursor-pointer"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Match bar & page navigation */}
      <div className="px-4 py-2.5 border-b border-border bg-muted/40 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={pageNum <= 1 || loading}
            onClick={() => setPageNum((p) => Math.max(1, p - 1))}
            className="press-subtle p-1 rounded-md border border-border bg-card text-foreground disabled:opacity-40 hover:bg-secondary cursor-pointer"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </button>
          <span className="font-mono-meta text-[11.5px] text-foreground px-1.5">
            Page {pageNum} <span className="text-muted-foreground">/ {totalPages}</span>
          </span>
          <button
            type="button"
            disabled={pageNum >= totalPages || loading}
            onClick={() => setPageNum((p) => Math.min(totalPages, p + 1))}
            className="press-subtle p-1 rounded-md border border-border bg-card text-foreground disabled:opacity-40 hover:bg-secondary cursor-pointer"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="flex items-center gap-2">
          {target.score !== undefined && pageNum === target.page && (
            <span className="font-mono-meta text-[10.5px] px-2 py-0.5 rounded-full bg-accent text-accent-foreground font-medium">
              {formatScore(target.score)} match
            </span>
          )}
          <a
            href={`${api.getPdfUrl(target.filename)}#page=${pageNum}`}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 text-[11.5px] font-medium text-muted-foreground hover:text-foreground transition-colors"
          >
            PDF
            <ExternalLink className="h-3 w-3" />
          </a>
        </div>
      </div>

      {/* Cited Passage Preview (if viewing a different page, offer jump back) */}
      {target.quote && pageNum !== target.page && (
        <div className="px-4 py-2 bg-amber-50/70 dark:bg-amber-950/30 border-b border-border flex items-center justify-between gap-2">
          <span className="text-[11.5px] text-amber-900 dark:text-amber-200">
            Cited passage is on page {target.page}
          </span>
          <button
            type="button"
            onClick={() => setPageNum(target.page)}
            className="text-[11.5px] font-medium underline text-amber-900 dark:text-amber-200 cursor-pointer"
          >
            Jump back
          </button>
        </div>
      )}

      {/* Body text */}
      <div className="flex-1 overflow-y-auto thin-scroll px-5 py-5">
        {loading ? (
          <div className="flex flex-col items-center justify-center py-16 text-muted-foreground gap-2">
            <Loader2 className="h-5 w-5 animate-spin" />
            <span className="text-[12.5px]">Extracting page {pageNum}…</span>
          </div>
        ) : error ? (
          <div className="rounded-xl border border-destructive/30 bg-destructive/5 p-4 text-[13px] text-destructive">
            {error}
          </div>
        ) : (
          <article className="font-serif-editorial text-[14px] leading-[1.72] text-foreground">
            {content}
          </article>
        )}
      </div>

      {/* Footer actions */}
      <div className="px-4 py-3 border-t border-border bg-muted/30 flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => onAskAboutPaper(target.filename, target.title)}
          className={cn(
            "press-subtle w-full inline-flex items-center justify-center gap-2 rounded-lg border border-border bg-card px-3 py-2 text-[12.5px] font-medium text-foreground hover:bg-secondary cursor-pointer",
          )}
        >
          <MessageSquarePlus className="h-3.5 w-3.5" />
          Focus chat on this paper
        </button>
      </div>
    </aside>
  );
}
