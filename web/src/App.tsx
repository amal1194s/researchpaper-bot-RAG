import { useCallback, useEffect, useState } from "react";
import { PanelLeftOpen, RefreshCw } from "lucide-react";
import { api } from "./api";
import { AskView } from "./components/AskView";
import { CompareView } from "./components/CompareView";
import { DocumentDrawer } from "./components/DocumentDrawer";
import { EvaluateView } from "./components/EvaluateView";
import { LibraryView } from "./components/LibraryView";
import { Sidebar, type ActiveTab } from "./components/Sidebar";
import { formatShortTitle } from "./lib/utils";
import type {
  ChatTurn,
  ConversationThread,
  DocumentInspectorTarget,
  HealthStatus,
  Paper,
  RetrievalStrategy,
  SourceChunk,
} from "./types";

const THREADS_KEY = "paperlens_threads_v1";
const THEME_KEY = "paperlens_theme_v1";

function createThread(): ConversationThread {
  return {
    id: crypto.randomUUID(),
    title: "New thread",
    updatedAt: Date.now(),
    turns: [],
  };
}

function loadInitialThreads(): ConversationThread[] {
  try {
    const raw = localStorage.getItem(THREADS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch {
    // ignore
  }
  return [createThread()];
}

export function App() {
  const [dark, setDark] = useState<boolean>(() => {
    try {
      return localStorage.getItem(THEME_KEY) === "dark";
    } catch {
      return false;
    }
  });
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [activeTab, setActiveTab] = useState<ActiveTab>("ask");

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [papers, setPapers] = useState<Paper[]>([]);

  const [threads, setThreads] = useState<ConversationThread[]>(() => loadInitialThreads());
  const [activeThreadId, setActiveThreadId] = useState<string>(() => threads[0]?.id || "");
  const [draft, setDraft] = useState("");
  const [loading, setLoading] = useState(false);

  const [strategy, setStrategy] = useState<RetrievalStrategy>("rerank");
  const [topK, setTopK] = useState(4);
  const [webFallback, setWebFallback] = useState(false);
  const [paperFilter, setPaperFilter] = useState<string | null>(null);

  const [inspectorTarget, setInspectorTarget] = useState<DocumentInspectorTarget | null>(null);

  // Ensure activeThreadId always points to an existing thread
  const activeThread = threads.find((t) => t.id === activeThreadId) || threads[0];

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem(THEME_KEY, dark ? "dark" : "light");
    } catch {
      // ignore
    }
  }, [dark]);

  useEffect(() => {
    try {
      localStorage.setItem(THREADS_KEY, JSON.stringify(threads.slice(0, 30)));
    } catch {
      // ignore
    }
  }, [threads]);

  const refreshCorpus = useCallback(async () => {
    try {
      const [h, p] = await Promise.all([api.health(), api.listPapers()]);
      setHealth(h);
      setPapers(p.papers);
    } catch {
      // API may still be starting up
    }
  }, []);

  useEffect(() => {
    refreshCorpus();
    const timer = setInterval(() => {
      if (!health || health.status !== "ready") refreshCorpus();
    }, 3000);
    return () => clearInterval(timer);
  }, [refreshCorpus, health?.status]);

  const updateThreadTurns = (threadId: string, updater: (turns: ChatTurn[]) => ChatTurn[], newTitle?: string) => {
    setThreads((prev) =>
      prev.map((t) =>
        t.id === threadId
          ? {
              ...t,
              title: newTitle ?? t.title,
              updatedAt: Date.now(),
              turns: updater(t.turns),
            }
          : t,
      ),
    );
  };

  const handleNewThread = () => {
    const t = createThread();
    setThreads((prev) => [t, ...prev]);
    setActiveThreadId(t.id);
    setDraft("");
    setInspectorTarget(null);
  };

  const handleDeleteThread = (id: string) => {
    setThreads((prev) => {
      const next = prev.filter((t) => t.id !== id);
      if (next.length === 0) {
        const fresh = createThread();
        setActiveThreadId(fresh.id);
        return [fresh];
      }
      if (activeThread.id === id) {
        setActiveThreadId(next[0].id);
      }
      return next;
    });
  };

  const runQuery = async (threadId: string, question: string, historyTurns: ChatTurn[], replaceTurnId?: string) => {
    const trimmed = question.trim();
    if (!trimmed || loading) return;

    const assistantId = replaceTurnId || crypto.randomUUID();
    const isFirstTurn = historyTurns.length === 0;
    const title = isFirstTurn
      ? trimmed.slice(0, 44) + (trimmed.length > 44 ? "…" : "")
      : undefined;

    if (!replaceTurnId) {
      const userTurn: ChatTurn = {
        id: crypto.randomUUID(),
        role: "user",
        content: trimmed,
        timestamp: Date.now(),
      };
      updateThreadTurns(threadId, (prev) => [...prev, userTurn], title);
      setDraft("");
    } else {
      updateThreadTurns(threadId, (prev) => prev.filter((t) => t.id !== replaceTurnId));
    }

    setLoading(true);
    try {
      const historyPayload = historyTurns.slice(-6).map((t) => ({
        role: t.role,
        content: t.content,
      }));
      const res = await api.chat({
        question: trimmed,
        history: historyPayload,
        strategy,
        k: topK,
        web_fallback: webFallback,
        paper_filter: paperFilter,
      });

      const assistantTurn: ChatTurn = {
        id: assistantId,
        role: "assistant",
        content: res.answer,
        timestamp: Date.now(),
        strategy: res.strategy,
        sources: res.sources,
        web_sources: res.web_sources,
        refusal: res.refusal,
        confidence: res.confidence,
        llm_mode: res.llm_mode,
        latency_ms: res.latency_ms,
        feedback: null,
      };
      updateThreadTurns(threadId, (prev) => [...prev, assistantTurn]);
    } catch (err: any) {
      const errTurn: ChatTurn = {
        id: assistantId,
        role: "assistant",
        content: "",
        timestamp: Date.now(),
        error: err?.message || "Could not reach the backend API. Make sure api.py is running on port 8000.",
      };
      updateThreadTurns(threadId, (prev) => [...prev, errTurn]);
    } finally {
      setLoading(false);
    }
  };

  const handleSend = (overrideQuestion?: string) => {
    const q = overrideQuestion ?? draft;
    if (!q.trim() || loading) return;
    runQuery(activeThread.id, q, activeThread.turns);
  };

  const handleRegenerate = (assistantTurnId: string) => {
    const idx = activeThread.turns.findIndex((t) => t.id === assistantTurnId);
    if (idx <= 0) return;
    const prevUserTurn = activeThread.turns[idx - 1];
    if (!prevUserTurn || prevUserTurn.role !== "user") return;
    const priorHistory = activeThread.turns.slice(0, idx - 1);
    runQuery(activeThread.id, prevUserTurn.content, priorHistory, assistantTurnId);
  };

  const handleFeedback = (turnId: string, fb: "up" | "down") => {
    updateThreadTurns(activeThread.id, (prev) =>
      prev.map((t) => (t.id === turnId ? { ...t, feedback: t.feedback === fb ? null : fb } : t)),
    );
  };

  const handleInspectSource = (src: SourceChunk) => {
    setInspectorTarget({
      filename: src.source,
      title: src.title,
      page: src.page,
      quote: src.text,
      score: src.score,
      index: src.index,
    });
  };

  const handleFocusPaperChat = (filename: string, _title?: string) => {
    setPaperFilter(filename);
    setActiveTab("ask");
  };

  const TAB_TITLE: Record<ActiveTab, string> = {
    ask: activeThread.turns.length > 0 ? activeThread.title : "Research Chat",
    library: "Paper Library",
    compare: "Compare Retrievers",
    evaluate: "Live Evaluation",
  };

  const handleSelectTab = (tab: ActiveTab) => {
    setActiveTab(tab);
    if (tab !== "ask") {
      setInspectorTarget(null);
    }
  };

  return (
    <div className="h-screen w-screen overflow-hidden flex bg-background text-foreground">
      {/* Left Navigation Sidebar */}
      <Sidebar
        open={sidebarOpen}
        onToggle={() => setSidebarOpen(false)}
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        threads={threads}
        activeThreadId={activeThread.id}
        onSelectThread={setActiveThreadId}
        onNewThread={handleNewThread}
        onDeleteThread={handleDeleteThread}
        health={health}
        dark={dark}
        onToggleDark={() => setDark((d) => !d)}
      />

      {/* Main Content Area */}
      <main className="flex-1 min-w-0 h-full flex flex-col">
        {/* Top bar */}
        <header className="h-14 shrink-0 px-4 sm:px-6 border-b border-border/80 flex items-center justify-between gap-3 bg-background/85 backdrop-blur-sm">
          <div className="flex items-center gap-2.5 min-w-0">
            {!sidebarOpen && (
              <button
                type="button"
                onClick={() => setSidebarOpen(true)}
                title="Expand sidebar"
                className="press-subtle p-1.5 rounded-lg text-muted-foreground hover:text-foreground hover:bg-secondary cursor-pointer"
              >
                <PanelLeftOpen className="h-4 w-4" />
              </button>
            )}
            <span className="text-[13.5px] font-medium text-foreground truncate">
              {TAB_TITLE[activeTab]}
            </span>
            {activeTab === "ask" && paperFilter && (
              <button
                type="button"
                onClick={() => setPaperFilter(null)}
                title="Click to clear paper filter"
                className="inline-flex items-center gap-1 rounded-full bg-accent text-accent-foreground px-2.5 py-0.5 text-[11px] font-medium cursor-pointer shrink-0"
              >
                Scoped: {formatShortTitle(papers.find((p) => p.filename === paperFilter)?.title || paperFilter)} ×
              </button>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {health?.embedder_fallback && (
              <span className="text-[11px] px-2 py-0.5 rounded-full bg-[var(--warning-bg)] text-[var(--warning)] font-medium">
                Fallback embeddings
              </span>
            )}
            <button
              type="button"
              onClick={refreshCorpus}
              title="Refresh corpus status"
              className="press-subtle p-1.5 rounded-lg text-muted-foreground hover:text-foreground hover:bg-secondary cursor-pointer"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>
        </header>

        {/* Active View */}
        {activeTab === "ask" && (
          <AskView
            turns={activeThread.turns}
            draft={draft}
            onChangeDraft={setDraft}
            onSend={handleSend}
            onRegenerate={handleRegenerate}
            onFeedback={handleFeedback}
            loading={loading}
            strategy={strategy}
            onChangeStrategy={setStrategy}
            topK={topK}
            onChangeTopK={setTopK}
            webFallback={webFallback}
            onChangeWebFallback={setWebFallback}
            paperFilter={paperFilter}
            onChangePaperFilter={setPaperFilter}
            papers={papers}
            inspectorTarget={inspectorTarget}
            onInspectSource={handleInspectSource}
          />
        )}

        {activeTab === "library" && (
          <LibraryView
            papers={papers}
            onOpenPaper={(paper) =>
              setInspectorTarget({
                filename: paper.filename,
                title: paper.title,
                page: 1,
              })
            }
            onFocusChat={(paper) => handleFocusPaperChat(paper.filename, paper.title)}
            onCorpusUpdated={refreshCorpus}
          />
        )}

        {activeTab === "compare" && <CompareView onInspect={setInspectorTarget} />}

        {activeTab === "evaluate" && <EvaluateView />}
      </main>

      {/* Right Slide-Over Document Inspector */}
      <DocumentDrawer
        target={inspectorTarget}
        onClose={() => setInspectorTarget(null)}
        onAskAboutPaper={handleFocusPaperChat}
      />
    </div>
  );
}

export default App;
