"use client";

import { memo, useEffect, useRef, useSyncExternalStore } from "react";
import {
  EMPTY_EMBEDDING_PROGRESS,
  embeddingProgressPercent,
  formatEmbeddingProgressLabel,
  type EmbeddingProgressStore,
} from "@/lib/train-stream";

type Props = {
  store: EmbeddingProgressStore;
};

const EmbeddingProgressBar = memo(function EmbeddingProgressBar({ store }: Props) {
  const state = useSyncExternalStore(
    store.subscribe,
    store.getSnapshot,
    () => EMPTY_EMBEDDING_PROGRESS,
  );
  const containerRef = useRef<HTMLDivElement | null>(null);
  const visible = state.active && state.total > 0;

  useEffect(() => {
    if (visible) {
      containerRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
    }
  }, [visible]);

  if (!visible) {
    return null;
  }

  const percent = embeddingProgressPercent(state.completed, state.total);
  const label = formatEmbeddingProgressLabel(
    state.completed,
    state.total,
    state.estimated,
  );
  const complete = !state.estimated && state.completed >= state.total;

  return (
    <div
      ref={containerRef}
      className={`embed-progress${complete ? " is-complete" : ""}`}
      aria-live="polite"
    >
      <div className="embed-progress-header">
        <span className="embed-progress-title">Chunk embedding</span>
        <span className="embed-progress-count">{label}</span>
      </div>
      <div
        className="embed-progress-track"
        role="progressbar"
        aria-label="Chunk embedding progress"
        aria-valuemin={0}
        aria-valuemax={state.total}
        aria-valuenow={state.completed}
        aria-valuetext={label}
      >
        <div
          className="embed-progress-fill"
          style={{ width: `${percent}%` }}
        />
      </div>
      {state.filename ? (
        <p className="embed-progress-file" title={state.filename}>
          {complete ? "Finished embedding" : `Embedding ${state.filename}`}
        </p>
      ) : null}
    </div>
  );
});

export default EmbeddingProgressBar;
