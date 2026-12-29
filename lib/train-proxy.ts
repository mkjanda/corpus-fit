import { NextResponse } from "next/server";
import { CLIENT_IP_HEADER, clientIpFromRequest } from "@/lib/client-ip";
import { pythonFetch } from "@/lib/python-service";
import { SESSION_COOKIE, sessionCookieOptions } from "@/lib/session";

/**
 * Forward a training upload to the Python service and stream its NDJSON back.
 * When the browser disconnects, the upstream request is aborted so Python
 * cancels the embedding job.
 */
export async function proxyTrainingJob(params: {
  request: Request;
  path: string;
  body: FormData;
  sessionId: string;
  newSession: boolean;
  failureLabel: string;
}): Promise<NextResponse> {
  const { request, path, body, sessionId, newSession, failureLabel } = params;
  const withSession = (response: NextResponse) => {
    if (newSession) {
      response.cookies.set(SESSION_COOKIE, sessionId, sessionCookieOptions());
    }
    return response;
  };

  if (request.signal.aborted) {
    return withSession(NextResponse.json({ error: "Client disconnected." }, { status: 499 }));
  }

  const upstream = new AbortController();
  const onDisconnect = () => upstream.abort();
  request.signal.addEventListener("abort", onDisconnect, { once: true });
  const detach = () => request.signal.removeEventListener("abort", onDisconnect);

  const clientIp = clientIpFromRequest(request);
  let pythonResponse: Response;
  try {
    pythonResponse = await pythonFetch(path, {
      method: "POST",
      body,
      signal: upstream.signal,
      headers: clientIp ? { [CLIENT_IP_HEADER]: clientIp } : undefined,
    });
  } catch (error) {
    detach();
    if (upstream.signal.aborted) {
      return withSession(NextResponse.json({ error: "Client disconnected." }, { status: 499 }));
    }
    return withSession(
      NextResponse.json(
        {
          error:
            error instanceof Error
              ? `Python service is not reachable: ${error.message}`
              : "Python service is not reachable. Start it to train a collection.",
        },
        { status: 503 },
      ),
    );
  }

  if (!pythonResponse.ok || !pythonResponse.body) {
    const payload = await pythonResponse.json().catch(() => ({}));
    detach();
    return withSession(
      NextResponse.json(
        {
          error:
            (payload as { detail?: string }).detail ||
            `${failureLabel} failed with HTTP ${pythonResponse.status}.`,
        },
        { status: pythonResponse.status || 502 },
      ),
    );
  }

  const reader = pythonResponse.body.getReader();
  let cancelled = false;
  const stream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      try {
        const { value, done } = await reader.read();
        if (cancelled) {
          return;
        }
        if (done) {
          detach();
          controller.close();
          return;
        }
        controller.enqueue(value);
      } catch (error) {
        detach();
        if (!cancelled) {
          controller.error(error);
        }
      }
    },
    cancel() {
      cancelled = true;
      detach();
      upstream.abort();
      reader.cancel().catch(() => undefined);
    },
  });

  return withSession(
    new NextResponse(stream, {
      status: 200,
      headers: {
        "Content-Type": "application/x-ndjson; charset=utf-8",
        "Cache-Control": "no-cache, no-store",
        "X-Accel-Buffering": "no",
      },
    }),
  );
}
