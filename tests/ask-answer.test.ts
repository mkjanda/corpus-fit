import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { formatAskAnswer } from "../lib/ask-answer";

const hits = [
  {
    chunk_id: 7,
    similarity_1500: 0.912,
    similarity_256: 0.801,
    body: "A piston compresses the mixture in the cylinder.",
  },
];

describe("ask answer formatting", () => {
  it("uses the local Qwen rewrite and keeps the retrieved passages available to the caller", () => {
    const answer = formatAskAnswer({
      question: "What is a piston?",
      hits,
      stub: false,
      rewrittenAnswer: "A piston compresses the mixture.",
    });
    assert.equal(answer, "A piston compresses the mixture.");
    assert.equal(hits[0]?.body.includes("piston"), true);
  });

  it("falls back to the passage answer when rewrite is unavailable", () => {
    const answer = formatAskAnswer({
      question: "What is a piston?",
      hits,
      stub: false,
      rewrittenAnswer: null,
      rewriteFallback: "local Ollama is not reachable",
    });
    assert.match(answer, /Retrieved passages:/);
    assert.match(answer, /A piston compresses the mixture in the cylinder\./);
    assert.match(
      answer,
      /Local Qwen rewrite was unavailable \(local Ollama is not reachable\), so the answer is the re-ranked passage set\./,
    );
    assert.doesNotMatch(answer, /language-model rewrite is not configured/);
  });

  it("keeps the empty-manifold message when no passages were retrieved", () => {
    const answer = formatAskAnswer({
      question: "What is a piston?",
      hits: [],
      stub: false,
      rewriteFallback: "local Ollama is not reachable",
    });
    assert.match(answer, /cosine must be greater than 0\.45/);
    assert.doesNotMatch(answer, /rewrite was unavailable/);
  });

  it("displays the active Voyage embedding dimension in passage fallback scores", () => {
    const answer = formatAskAnswer({
      question: "What is a piston?",
      hits,
      stub: false,
      embeddingDim: 1024,
      rewrittenAnswer: null,
      rewriteFallback: "local Ollama is not reachable",
    });
    assert.match(answer, /\[1024-d 0\.912 · 256-d 0\.801\]/);
    assert.doesNotMatch(answer, /1500-d/);
  });

  it("includes 32-d score and tiered empty-cascade message when tiered retrieval ran", () => {
    const tieredHits = [{ ...hits[0]!, similarity_32: 0.912 }];
    const answer = formatAskAnswer({
      question: "What is a piston?",
      hits: tieredHits,
      stub: false,
      embeddingDim: 1024,
      retrievalPath: "32d->256d->full",
      coarseThreshold: 0.9,
      manifoldThreshold: 0.75,
      rewrittenAnswer: null,
      rewriteFallback: "local Ollama is not reachable",
    });
    assert.match(answer, /\[1024-d 0\.912 · 256-d 0\.801 · 32-d 0\.912\]/);

    const empty = formatAskAnswer({
      question: "What is a piston?",
      hits: [],
      stub: false,
      retrievalPath: "32d->256d->full",
      coarseThreshold: 0.9,
      manifoldThreshold: 0.75,
    });
    assert.match(empty, /32-d cosine >= 0\.90, 256-d cosine >= 0\.75/);

    const emptyWithDefaults = formatAskAnswer({
      question: "What is a piston?",
      hits: [],
      stub: false,
      retrievalPath: "32d->256d->full",
    });
    assert.match(emptyWithDefaults, /32-d cosine >= 0\.90, 256-d cosine >= 0\.75/);
  });
});
