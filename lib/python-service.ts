import {
  Agent,
  FormData as UndiciFormData,
  fetch as undiciFetch,
  type RequestInit as UndiciRequestInit,
} from "undici";
import type { NormalizedCrawlRequest } from "./crawl";
import type { ChunkSize, DocumentType } from "./document-types";

const DEFAULT_PYTHON_URL = "http://127.0.0.1:8000";

/**
 * Default headers/body timeout (ms) for Next.js -> Python service requests.
 * `0` disables undici's 5-minute headersTimeout and bodyTimeout so multi-hour
 * embedding/training streams do not fail with `UND_ERR_BODY_TIMEOUT`.
 */
export const DEFAULT_PYTHON_TIMEOUT_MS = 0;

/** TCP connect timeout (ms) so an offline local Python service still fails fast. */
export const DEFAULT_PYTHON_CONNECT_TIMEOUT_MS = 30_000;

export type PythonFetchInit = RequestInit & {
  /** Override headersTimeout/bodyTimeout (ms) for this call; `0` disables both. */
  timeoutMs?: number;
};

const dispatcherCache = new Map<number, Agent>();

export function pythonServiceUrl(): string {
  return process.env.PYTHON_SERVICE_URL || DEFAULT_PYTHON_URL;
}

export function pythonServiceTimeoutMs(
  rawValue: string | undefined = process.env.PYTHON_SERVICE_TIMEOUT_MS,
): number {
  if (rawValue === undefined) {
    return DEFAULT_PYTHON_TIMEOUT_MS;
  }
  const trimmed = rawValue.trim();
  if (!trimmed) {
    return DEFAULT_PYTHON_TIMEOUT_MS;
  }
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed) || parsed < 0) {
    return DEFAULT_PYTHON_TIMEOUT_MS;
  }
  return Math.trunc(parsed);
}

export function createPythonDispatcher(options?: {
  timeoutMs?: number;
  connectTimeoutMs?: number;
}): Agent {
  const timeoutMs = options?.timeoutMs ?? pythonServiceTimeoutMs();
  const connectTimeoutMs =
    options?.connectTimeoutMs ?? DEFAULT_PYTHON_CONNECT_TIMEOUT_MS;
  return new Agent({
    headersTimeout: timeoutMs,
    bodyTimeout: timeoutMs,
    connect: {
      timeout: connectTimeoutMs,
    },
  });
}

export function getPythonDispatcher(timeoutMs: number = pythonServiceTimeoutMs()): Agent {
  const normalized =
    Number.isFinite(timeoutMs) && timeoutMs >= 0
      ? Math.trunc(timeoutMs)
      : DEFAULT_PYTHON_TIMEOUT_MS;
  let agent = dispatcherCache.get(normalized);
  if (!agent || agent.closed || agent.destroyed) {
    agent = createPythonDispatcher({ timeoutMs: normalized });
    dispatcherCache.set(normalized, agent);
  }
  return agent;
}

export async function closePythonDispatchers(): Promise<void> {
  const agents = [...dispatcherCache.values()];
  dispatcherCache.clear();
  await Promise.all(
    agents.map(async (agent) => {
      if (!agent.closed && !agent.destroyed) {
        await agent.close();
      }
    }),
  );
}

export function buildPythonCrawlPayload(request: NormalizedCrawlRequest) {
  return {
    url: request.url,
    crawl_same_domain: request.crawlSameDomain,
    max_pages: request.maxPages,
    max_depth: request.maxDepth,
    remaining_page_budget: request.remainingPageBudget,
  };
}

export async function crawlUrlViaPython(
  request: NormalizedCrawlRequest,
  headers?: Record<string, string>,
): Promise<Response> {
  return pythonFetch("/crawl", {
    method: "POST",
    headers,
    body: JSON.stringify(buildPythonCrawlPayload(request)),
  });
}

export function buildCollectionFormData(params: {
  sessionId: string;
  files: readonly File[];
  documentTypes: readonly DocumentType[];
  chunkSizes?: readonly ChunkSize[];
  corpusId?: number;
}): FormData {
  if (params.documentTypes.length !== params.files.length) {
    throw new Error("documentTypes length must match files length.");
  }
  if (params.chunkSizes && params.chunkSizes.length !== params.files.length) {
    throw new Error("chunkSizes length must match files length.");
  }
  const outbound = new FormData();
  outbound.append("session_id", params.sessionId);
  if (params.corpusId !== undefined) {
    outbound.append("corpus_id", String(params.corpusId));
  }
  for (const file of params.files) {
    outbound.append("files", file, file.name);
  }
  outbound.append("document_types", JSON.stringify(params.documentTypes));
  if (params.chunkSizes) {
    outbound.append("chunk_sizes", JSON.stringify(params.chunkSizes));
  }
  return outbound;
}

function isFormDataBody(body: RequestInit["body"]): boolean {
  if (body instanceof UndiciFormData) {
    return true;
  }
  return typeof FormData !== "undefined" && body instanceof FormData;
}

function toUndiciBody(body: RequestInit["body"]): UndiciRequestInit["body"] {
  if (body == null) {
    return undefined;
  }
  if (body instanceof UndiciFormData) {
    return body;
  }
  if (typeof FormData !== "undefined" && body instanceof FormData) {
    const converted = new UndiciFormData();
    for (const [key, value] of body.entries()) {
      if (typeof value === "string") {
        converted.append(key, value);
      } else {
        const filename =
          typeof (value as File).name === "string" ? (value as File).name : undefined;
        if (filename !== undefined) {
          converted.append(key, value, filename);
        } else {
          converted.append(key, value);
        }
      }
    }
    return converted;
  }
  return body as UndiciRequestInit["body"];
}

function toHeaderRecord(
  input: RequestInit["headers"],
  isForm: boolean,
): Record<string, string> {
  const headers = new Headers(input);
  if (!isForm && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const record: Record<string, string> = {};
  headers.forEach((value, key) => {
    record[key] = value;
  });
  return record;
}

export async function pythonFetch(
  path: string,
  init?: PythonFetchInit,
): Promise<Response> {
  const url = `${pythonServiceUrl()}${path}`;
  const isForm = isFormDataBody(init?.body);
  const headers = toHeaderRecord(init?.headers, isForm);
  const timeoutMs = init?.timeoutMs ?? pythonServiceTimeoutMs();
  const dispatcher = getPythonDispatcher(timeoutMs);

  const response = await undiciFetch(url, {
    method: init?.method,
    headers,
    body: toUndiciBody(init?.body),
    signal: init?.signal,
    redirect: init?.redirect,
    cache: "no-store",
    dispatcher,
  });
  return response as unknown as Response;
}
