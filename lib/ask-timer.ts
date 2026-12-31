/** Tick interval for the visible ask-wait counter. */
export const ASK_ELAPSED_TICK_MS = 1000;

/** Whole seconds elapsed since `startedAtMs`, never negative. */
export function elapsedAskSeconds(startedAtMs: number, nowMs: number): number {
  if (!Number.isFinite(startedAtMs) || !Number.isFinite(nowMs) || nowMs < startedAtMs) {
    return 0;
  }
  return Math.floor((nowMs - startedAtMs) / 1000);
}

/** Visible label for the ask-wait counter. */
export function formatAskElapsed(seconds: number): string {
  const whole = Number.isFinite(seconds) && seconds > 0 ? Math.trunc(seconds) : 0;
  return `${whole}s elapsed`;
}
