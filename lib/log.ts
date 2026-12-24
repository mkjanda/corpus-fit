export type LogLevel = "error" | "warn" | "info" | "debug";

export type LogEntry = {
  id: number;
  ts: string;
  level: LogLevel;
  source: string;
  message: string;
};

export const LOG_LEVELS: LogLevel[] = ["error", "warn", "info", "debug"];

/** Higher rank is more verbose. Selecting a level shows that level and every stricter one. */
export const LEVEL_RANK: Record<LogLevel, number> = {
  error: 0,
  warn: 1,
  info: 2,
  debug: 3,
};

export function isLogLevel(value: string): value is LogLevel {
  return value === "error" || value === "warn" || value === "info" || value === "debug";
}

export function filterLogs(entries: LogEntry[], verbosity: LogLevel): LogEntry[] {
  const maxRank = LEVEL_RANK[verbosity];
  return entries.filter((entry) => LEVEL_RANK[entry.level] <= maxRank);
}

export function formatLogTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleTimeString("en-US", {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}
