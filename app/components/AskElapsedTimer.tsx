"use client";

import { formatAskElapsed } from "@/lib/ask-timer";

type Props = {
  seconds: number;
};

export default function AskElapsedTimer({ seconds }: Props) {
  const label = formatAskElapsed(seconds);
  return (
    <p className="ask-elapsed" role="status" aria-live="polite" data-ask-elapsed={seconds}>
      <span>Waiting for the answer</span>
      <span className="ask-elapsed-seconds">{label}</span>
    </p>
  );
}
