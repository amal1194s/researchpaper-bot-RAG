import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatShortTitle(title: string): string {
  if (!title) return "Paper";
  const colonIdx = title.indexOf(":");
  const base = colonIdx > 0 && colonIdx <= 26 ? title.slice(0, colonIdx) : title;
  if (base.length <= 28) return base;
  return base.slice(0, 26).trimEnd() + "…";
}

export function formatScore(score: number): string {
  return `${Math.round(Math.max(0, Math.min(1, score)) * 100)}%`;
}

export function formatLatency(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  return `${Math.round(ms)}ms`;
}
