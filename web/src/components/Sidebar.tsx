import {
  Activity,
  BookOpen,
  Columns2,
  MessageSquare,
  Moon,
  PanelLeftClose,
  Plus,
  Sun,
  Trash2,
} from "lucide-react";
import { cn } from "../lib/utils";
import type { ConversationThread, HealthStatus } from "../types";

export type ActiveTab = "ask" | "library" | "compare" | "evaluate";

interface SidebarProps {
  open: boolean;
  onToggle: () => void;
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  threads: ConversationThread[];
  activeThreadId: string;
  onSelectThread: (id: string) => void;
  onNewThread: () => void;
  onDeleteThread: (id: string) => void;
  health: HealthStatus | null;
  dark: boolean;
  onToggleDark: () => void;
}

const NAV_ITEMS: { id: ActiveTab; label: string; icon: typeof MessageSquare }[] = [
  { id: "ask", label: "Research Chat", icon: MessageSquare },
  { id: "library", label: "Paper Library", icon: BookOpen },
  { id: "compare", label: "Compare Retrievers", icon: Columns2 },
  { id: "evaluate", label: "Live Evaluation", icon: Activity },
];

export function Sidebar({
  open,
  onToggle,
  activeTab,
  onSelectTab,
  threads,
  activeThreadId,
  onSelectThread,
  onNewThread,
  onDeleteThread,
  health,
  dark,
  onToggleDark,
}: SidebarProps) {
  if (!open) return null;

  return (
    <aside className="w-[264px] shrink-0 h-full bg-sidebar border-r border-sidebar-border flex flex-col select-none">
      {/* Brand header */}
      <div className="px-4 h-14 flex items-center justify-between border-b border-sidebar-border/60">
        <div className="flex items-center gap-2.5">
          <div className="h-7 w-7 rounded-lg bg-primary text-primary-foreground flex items-center justify-center font-serif-editorial font-semibold text-[15px]">
            P
          </div>
          <div className="leading-tight">
            <div className="text-[13.5px] font-semibold text-sidebar-foreground tracking-tight">
              PaperLens
            </div>
            <div className="text-[10.5px] text-muted-foreground">RAG Research Workspace</div>
          </div>
        </div>
        <button
          type="button"
          onClick={onToggle}
          title="Collapse sidebar"
          className="press-subtle p-1.5 rounded-lg text-muted-foreground hover:text-foreground hover:bg-sidebar-accent cursor-pointer"
        >
          <PanelLeftClose className="h-4 w-4" />
        </button>
      </div>

      {/* New Thread CTA */}
      <div className="p-3">
        <button
          type="button"
          onClick={() => {
            onNewThread();
            onSelectTab("ask");
          }}
          className="press-subtle w-full inline-flex items-center justify-center gap-2 rounded-xl bg-primary text-primary-foreground px-3 py-2 text-[13px] font-medium hover:opacity-92 cursor-pointer shadow-xs"
        >
          <Plus className="h-4 w-4" />
          New research thread
        </button>
      </div>

      {/* Primary navigation */}
      <nav className="px-2.5 space-y-0.5">
        {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
          const active = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => onSelectTab(id)}
              className={cn(
                "press-subtle w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-[13px] font-medium cursor-pointer",
                active
                  ? "bg-card text-foreground shadow-xs border border-border/80"
                  : "text-muted-foreground hover:text-foreground hover:bg-sidebar-accent",
              )}
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{label}</span>
            </button>
          );
        })}
      </nav>

      {/* Saved Threads */}
      <div className="flex-1 overflow-y-auto thin-scroll px-2.5 mt-5">
        <div className="px-2.5 pb-1.5 text-[10.5px] font-semibold uppercase tracking-wider text-muted-foreground">
          Recent Threads
        </div>
        {threads.length === 0 ? (
          <p className="px-2.5 py-2 text-[12px] text-muted-foreground">
            Your research conversations will appear here.
          </p>
        ) : (
          <div className="space-y-0.5">
            {threads.map((t) => {
              const isActive = t.id === activeThreadId && activeTab === "ask";
              return (
                <div
                  key={t.id}
                  className={cn(
                    "group flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-[12.5px] cursor-pointer transition-colors",
                    isActive
                      ? "bg-sidebar-accent text-foreground font-medium"
                      : "text-muted-foreground hover:text-foreground hover:bg-sidebar-accent/60",
                  )}
                  onClick={() => {
                    onSelectThread(t.id);
                    onSelectTab("ask");
                  }}
                >
                  <span className="truncate flex-1">{t.title}</span>
                  {threads.length > 1 && (
                    <button
                      type="button"
                      aria-label="Delete thread"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteThread(t.id);
                      }}
                      className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-card text-muted-foreground hover:text-destructive transition-opacity cursor-pointer"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Footer status & theme toggle */}
      <div className="p-3 border-t border-sidebar-border/70 space-y-2.5">
        <div className="rounded-xl bg-card border border-border px-3 py-2 flex flex-col gap-1">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-foreground">
              <span
                className={cn(
                  "h-1.5 w-1.5 rounded-full",
                  health?.status === "ready" ? "bg-emerald-500" : "bg-amber-500 animate-pulse",
                )}
              />
              {health?.status === "ready" ? "Corpus indexed" : "Connecting…"}
            </span>
            <span className="font-mono-meta text-[10px] uppercase text-muted-foreground">
              {health?.vector_provider || "chroma"}
            </span>
          </div>
          <div className="font-mono-meta text-[11px] text-muted-foreground">
            {health
              ? `${health.paper_count} papers · ${health.chunk_count.toLocaleString()} chunks`
              : "Loading vector store…"}
          </div>
          {health && (
            <div className="text-[10.5px] text-muted-foreground truncate">
              LLM: {health.openai_configured ? "GPT-4o mini" : "Local extractive"}
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onToggleDark}
          className="press-subtle w-full flex items-center justify-between px-3 py-1.5 rounded-lg text-[12px] text-muted-foreground hover:text-foreground hover:bg-sidebar-accent cursor-pointer"
        >
          <span>{dark ? "Dark appearance" : "Light appearance"}</span>
          {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
        </button>
      </div>
    </aside>
  );
}
