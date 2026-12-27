"use client";

import { useEffect, useRef, useState } from "react";
import { LOG_LEVELS, filterLogs, formatLogTime, type LogEntry, type LogLevel } from "@/lib/log";

function fitLogToCompleteEntries(node: HTMLDivElement) {
  if (node.clientHeight === 0 || node.clientWidth === 0) {
    return;
  }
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
  const latest = visible.at(-1) ?? null;
  const logRef = useRef<HTMLDivElement>(null);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    const node = logRef.current;
    if (!node) {
      return;
    }
    let lastWidth = node.clientWidth;
    const fit = () => fitLogToCompleteEntries(node);
    const frame = requestAnimationFrame(fit);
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
      cancelAnimationFrame(frame);
      observer.disconnect();
      window.removeEventListener("resize", fit);
    };
  }, [visible.length, verbosity, mobileOpen]);

  return (
    <section
      className={`log-panel${mobileOpen ? " is-open" : ""}`}
      aria-labelledby="log-heading"
    >
      <div className="log-toolbar">
        <div className="log-heading-group">
          <div className="log-title-row">
            <h2 id="log-heading">Developer log</h2>
            <span className="log-count">
              {visible.length} / {entries.length} · {verbosity}+
            </span>
          </div>
          {latest ? (
            <p className={`log-preview ${latest.level}`} aria-hidden={mobileOpen}>
              <span className="log-source">[{latest.source}]</span> {latest.message}
            </p>
          ) : (
            <p className="log-preview debug" aria-hidden={mobileOpen}>
              No log entries at {verbosity}+.
            </p>
          )}
        </div>

        <div className="log-toolbar-actions">
          <div className="log-controls">
            <label htmlFor="verbosity">
              <span>Verbosity</span>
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

          <button
            type="button"
            className="secondary log-mobile-toggle"
            aria-expanded={mobileOpen}
            aria-controls="developer-log-body"
            onClick={() => setMobileOpen((open) => !open)}
          >
            <span>{mobileOpen ? "Hide" : "Show"}</span>
            <svg
              className={`log-chevron${mobileOpen ? " rotated" : ""}`}
              width="14"
              height="14"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="m18 15-6-6-6 6" />
            </svg>
          </button>
        </div>
      </div>

      <div id="developer-log-body" className="log-body">
        <div className="log-mobile-controls">
          <label htmlFor="verbosity-mobile">
            <span>Verbosity</span>
            <select
              id="verbosity-mobile"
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
      </div>
    </section>
  );
}
