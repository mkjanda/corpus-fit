"use client";

import { useEffect, useRef } from "react";
import { LOG_LEVELS, filterLogs, formatLogTime, type LogEntry, type LogLevel } from "@/lib/log";

function fitLogToCompleteEntries(node: HTMLDivElement) {
  node.style.height = "";
  node.scrollTop = node.scrollHeight;
  const box = node.getBoundingClientRect();
  const entries = [...node.querySelectorAll<HTMLElement>(".log-entry")];
  const clippedTop = entries.find((entry) => {
    const bounds = entry.getBoundingClientRect();
    return bounds.top < box.top - 0.5 && bounds.bottom > box.top + 0.5;
  });
  if (!clippedTop) {
    return;
  }
  const visiblePart = clippedTop.getBoundingClientRect().bottom - box.top;
  const nextHeight = node.clientHeight - visiblePart;
  const lastHeight = entries.at(-1)?.getBoundingClientRect().height ?? 0;
  const minHeight = parseFloat(getComputedStyle(node).minHeight) || 0;
  if (nextHeight >= Math.max(48, lastHeight, minHeight)) {
    node.style.height = `${nextHeight}px`;
    node.scrollTop = node.scrollHeight;
  }
}

type Props = {
  entries: LogEntry[];
  verbosity: LogLevel;
  onVerbosityChange: (level: LogLevel) => void;
  onClear: () => void;
};

export default function DeveloperLog({
  entries,
  verbosity,
  onVerbosityChange,
  onClear,
}: Props) {
  const visible = filterLogs(entries, verbosity);
  const logRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const node = logRef.current;
    if (!node) {
      return;
    }
    let lastWidth = node.clientWidth;
    const fit = () => fitLogToCompleteEntries(node);
    fit();
    const observer = new ResizeObserver(() => {
      if (node.clientWidth === lastWidth) {
        return;
      }
      lastWidth = node.clientWidth;
      fit();
    });
    observer.observe(node);
    window.addEventListener("resize", fit);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", fit);
    };
  }, [visible.length, verbosity]);

  return (
    <section className="panel" aria-labelledby="log-heading">
      <div className="log-toolbar">
        <div>
          <h2 id="log-heading">Developer log</h2>
          <p className="hint">
            Showing {visible.length} of {entries.length} entries at {verbosity} and above.
          </p>
        </div>
        <div className="log-controls">
          <label htmlFor="verbosity">
            Verbosity
            <select
              id="verbosity"
              value={verbosity}
              onChange={(event) => onVerbosityChange(event.target.value as LogLevel)}
            >
              {LOG_LEVELS.map((level) => (
                <option key={level} value={level}>
                  {level}
                </option>
              ))}
            </select>
          </label>
          <button type="button" className="secondary" onClick={onClear}>
            Clear log
          </button>
        </div>
      </div>
      <div
        ref={logRef}
        className="log"
        role="log"
        aria-live="polite"
        aria-relevant="additions"
      >
        {visible.length === 0 ? (
          <p className="log-entry debug">No log entries at this verbosity.</p>
        ) : (
          visible.map((entry) => (
            <p key={entry.id} className={`log-entry ${entry.level}`}>
              <span className="log-time">{formatLogTime(entry.ts)}</span>{" "}
              <span className="log-level">{entry.level.toUpperCase()}</span>{" "}
              <span className="log-source">[{entry.source}]</span> {entry.message}
            </p>
          ))
        )}
      </div>
    </section>
  );
}
