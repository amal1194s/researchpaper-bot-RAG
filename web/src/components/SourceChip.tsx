import { FileText } from "lucide-react";
import { cn, formatScore, formatShortTitle } from "../lib/utils";
import type { SourceChunk } from "../types";

interface SourceChipProps {
  source: SourceChunk;
  active?: boolean;
  onClick: () => void;
  compact?: boolean;
}

/**
 * Inline citation chip adapted from 21st.dev "Source Document" (#46351):
 * points directly to a cited page in a research paper PDF.
 */
export function SourceChip({ source, active, onClick, compact }: SourceChipProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={`${source.title} — Page ${source.page} (${formatScore(source.score)} match)`}
      className={cn(
        "press-subtle inline-flex items-center gap-1 align-baseline rounded-md border px-1.5 py-0.5 text-[11.5px] font-medium leading-none mx-0.5 whitespace-nowrap cursor-pointer",
        active
          ? "bg-primary text-primary-foreground border-primary shadow-xs"
          : "bg-secondary/80 text-foreground border-border hover:bg-accent hover:text-accent-foreground hover:border-border-strong",
      )}
    >
      <FileText className="h-3 w-3 shrink-0 opacity-70" />
      <span className="font-mono-meta font-semibold">{source.index}</span>
      {!compact && (
        <>
          <span className="max-w-[140px] truncate">{formatShortTitle(source.title)}</span>
          <span className="font-mono-meta opacity-65">p.{source.page}</span>
        </>
      )}
    </button>
  );
}

interface SourceCardProps {
  source: SourceChunk;
  active?: boolean;
  onClick: () => void;
}

export function SourceCard({ source, active, onClick }: SourceCardProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={cn(
        "press-subtle group text-left w-full rounded-xl border p-3 flex flex-col gap-1.5 cursor-pointer transition-colors",
        active
          ? "bg-accent/70 border-primary/40 ring-1 ring-primary/20"
          : "bg-card border-border hover:border-border-strong hover:bg-muted/50",
      )}
    >
      <div className="flex items-start justify-between gap-2 w-full">
        <div className="flex items-center gap-2 min-w-0">
          <span
            className={cn(
              "font-mono-meta shrink-0 inline-flex items-center justify-center h-5 w-5 rounded-md text-[11px] font-semibold",
              active ? "bg-primary text-primary-foreground" : "bg-secondary text-foreground",
            )}
          >
            {source.index}
          </span>
          <span className="text-[12.5px] font-medium text-foreground truncate">
            {source.title}
          </span>
        </div>
        <span className="font-mono-meta shrink-0 text-[10.5px] px-1.5 py-0.5 rounded bg-muted text-muted-foreground">
          p.{source.page}
        </span>
      </div>

      <p className="font-serif-editorial text-[12.5px] leading-relaxed text-muted-foreground line-clamp-2 pl-7">
        “{source.snippet}”
      </p>

      <div className="flex items-center justify-between gap-3 pl-7 pt-0.5">
        <div className="flex items-center gap-2 flex-1 min-w-0 max-w-[140px]">
          <div className="h-1 flex-1 rounded-full bg-secondary overflow-hidden">
            <div
              className="h-full rounded-full bg-primary/80 transition-[width] duration-300"
              style={{ width: `${Math.round(Math.max(4, Math.min(1, source.score) * 100))}%` }}
            />
          </div>
          <span className="font-mono-meta shrink-0 text-[10.5px] text-muted-foreground">
            {formatScore(source.score)}
          </span>
        </div>
        <span className="text-[11px] shrink-0 whitespace-nowrap text-muted-foreground group-hover:text-foreground transition-colors">
          Inspect page →
        </span>
      </div>
    </button>
  );
}
