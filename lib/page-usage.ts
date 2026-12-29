import { NextResponse } from "next/server";
import { CLIENT_IP_HEADER, clientIpFromRequest } from "@/lib/client-ip";
import { toPageUsage } from "@/lib/limits";
import { pythonFetch } from "@/lib/python-service";

/** Header Next.js sends to the Python service with the caller's session. */
export const SESSION_HEADER = "x-corpusfit-session";

/** Identity headers matching the embedding job lock's session and client IP. */
export function identityHeaders(request: Request, sessionId: string | undefined): Record<string, string> {
  const headers: Record<string, string> = {};
  const clientIp = clientIpFromRequest(request);
  if (clientIp) {
    headers[CLIENT_IP_HEADER] = clientIp;
  }
  if (sessionId && /^[\x21-\x7e]+$/.test(sessionId)) {
    headers[SESSION_HEADER] = sessionId;
  }
  return headers;
}

export async function fetchPageUsage(request: Request, sessionId: string | undefined) {
  const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
  const response = await pythonFetch(`/page-usage${query}`, {
    headers: identityHeaders(request, sessionId),
    timeoutMs: 15_000,
  });
  const payload = (await response.json().catch(() => ({}))) as { detail?: string };
  const usage = response.ok ? toPageUsage(payload) : null;
  if (!usage) {
    return NextResponse.json(
      { error: payload.detail || `Page usage failed with HTTP ${response.status}.` },
      { status: response.ok ? 502 : response.status },
    );
  }
  return NextResponse.json({ ok: true, ...usage });
}

export function pythonUnreachable(error: unknown): NextResponse {
  return NextResponse.json(
    {
      error:
        error instanceof Error
          ? `Python service is not reachable: ${error.message}`
          : "Python service is not reachable.",
    },
    { status: 503 },
  );
}
