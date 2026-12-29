import { PAGE_LIMIT } from "./limits";

/** Crawl page counts are estimated text pages, the same unit as PAGE_LIMIT. */
export const CRAWL_PAGE_LIMIT = 2500;
export const DEFAULT_CRAWL_MAX_PAGES = 10;
export const CRAWL_MAX_DEPTH = CRAWL_PAGE_LIMIT;
export const DEFAULT_CRAWL_MAX_DEPTH = CRAWL_MAX_DEPTH;

export type CrawlEngine = "playwright" | "html-fallback";

export type CrawledPage = {
  url: string;
  title: string;
  filename: string;
  markdown: string;
  characters: number;
  estimated_pages: number;
  depth: number;
  links_found: number;
};

export type CrawlSkipped = {
  url: string;
  reason: string;
};

export type CrawlUrlError = {
  url: string;
  error: string;
};

export type CrawlResponse = {
  seed_url: string;
  final_seed_url: string;
  domain: string;
  engine: CrawlEngine;
  fallback_reason: string | null;
  crawl_same_domain: boolean;
  max_pages: number;
  max_depth: number;
  remaining_page_budget: number;
  total_estimated_pages: number;
  links_discovered: number;
  links_followed: number;
  stopped_reason: string;
  elapsed_ms: number;
  pages: CrawledPage[];
  skipped: CrawlSkipped[];
  errors: CrawlUrlError[];
};

export type NormalizedCrawlRequest = {
  url: string;
  crawlSameDomain: boolean;
  maxPages: number;
  maxDepth: number;
  remainingPageBudget: number;
};

export class CrawlValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CrawlValidationError";
  }
}

export function validateCrawlUrl(rawUrl: unknown): string {
  if (typeof rawUrl !== "string" || !rawUrl.trim()) {
    throw new CrawlValidationError("Enter a webpage URL starting with http:// or https://.");
  }
  const trimmed = rawUrl.trim();
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new CrawlValidationError("Enter a valid http:// or https:// URL.");
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new CrawlValidationError(
      `Unsupported URL scheme "${parsed.protocol.replace(/:$/, "")}". Only http:// and https:// URLs are allowed.`,
    );
  }
  if (!parsed.hostname) {
    throw new CrawlValidationError("URL must include a hostname.");
  }
  return parsed.toString();
}

export function validateCrawlRequest(raw: unknown): NormalizedCrawlRequest {
  const body = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const url = validateCrawlUrl(body.url);

  const crawlSameDomain =
    body.crawlSameDomain === undefined ? true : Boolean(body.crawlSameDomain);

  let maxPages = crawlSameDomain ? DEFAULT_CRAWL_MAX_PAGES : CRAWL_PAGE_LIMIT;
  if (body.maxPages !== undefined && body.maxPages !== null && body.maxPages !== "") {
    const parsed = Number(body.maxPages);
    if (!Number.isInteger(parsed) || parsed < 1 || parsed > CRAWL_PAGE_LIMIT) {
      throw new CrawlValidationError(
        `maxPages must be an integer between 1 and ${CRAWL_PAGE_LIMIT}.`,
      );
    }
    maxPages = crawlSameDomain ? parsed : CRAWL_PAGE_LIMIT;
  }

  let maxDepth = crawlSameDomain ? DEFAULT_CRAWL_MAX_DEPTH : 0;
  if (body.maxDepth !== undefined && body.maxDepth !== null && body.maxDepth !== "") {
    const parsed = Number(body.maxDepth);
    if (!Number.isInteger(parsed) || parsed < 0 || parsed > CRAWL_MAX_DEPTH) {
      throw new CrawlValidationError(
        `maxDepth must be an integer between 0 and ${CRAWL_MAX_DEPTH}.`,
      );
    }
    maxDepth = crawlSameDomain ? parsed : 0;
  }

  let remainingPageBudget = PAGE_LIMIT;
  if (
    body.remainingPageBudget !== undefined &&
    body.remainingPageBudget !== null &&
    body.remainingPageBudget !== ""
  ) {
    const parsed = Number(body.remainingPageBudget);
    if (!Number.isInteger(parsed) || parsed < 0 || parsed > PAGE_LIMIT) {
      throw new CrawlValidationError(
        `remainingPageBudget must be an integer between 0 and ${PAGE_LIMIT}.`,
      );
    }
    if (parsed === 0) {
      throw new CrawlValidationError(
        `Collection has already reached the ${PAGE_LIMIT}-page limit. Remove files before crawling more pages.`,
      );
    }
    remainingPageBudget = parsed;
  }

  return {
    url,
    crawlSameDomain,
    maxPages,
    maxDepth,
    remainingPageBudget,
  };
}

export function uniqueCrawlFilename(desired: string, existingNames: Set<string>): string {
  const safeBase = (desired || "webpage.md").trim() || "webpage.md";
  const base = safeBase.toLowerCase().endsWith(".md") ? safeBase : `${safeBase}.md`;
  if (!existingNames.has(base)) {
    existingNames.add(base);
    return base;
  }
  const stem = base.slice(0, -3);
  let index = 2;
  while (existingNames.has(`${stem}-${index}.md`)) {
    index += 1;
  }
  const unique = `${stem}-${index}.md`;
  existingNames.add(unique);
  return unique;
}

export function crawledPageToFile(page: CrawledPage, existingNames: Set<string>): File {
  const filename = uniqueCrawlFilename(page.filename, existingNames);
  return new File([page.markdown], filename, { type: "text/markdown" });
}

export function summarizeSkippedUrls(skipped: readonly CrawlSkipped[]): string {
  if (skipped.length === 0) {
    return "";
  }
  const counts = new Map<string, number>();
  for (const item of skipped) {
    const bucket = item.reason.split(":")[0].trim() || "skipped";
    counts.set(bucket, (counts.get(bucket) ?? 0) + 1);
  }
  return Array.from(counts.entries())
    .map(([reason, count]) => `${count} ${reason}`)
    .join(", ");
}
