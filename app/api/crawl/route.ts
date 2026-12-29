import { NextResponse } from "next/server";
import { CrawlValidationError, validateCrawlRequest } from "@/lib/crawl";
import { identityHeaders } from "@/lib/page-usage";
import { crawlUrlViaPython } from "@/lib/python-service";
import { readSessionId } from "@/lib/session";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const rawBody = await request.json().catch(() => null);
  if (!rawBody || typeof rawBody !== "object") {
    return NextResponse.json(
      { error: "Request body must be valid JSON containing a url." },
      { status: 400 },
    );
  }

  let validated;
  try {
    validated = validateCrawlRequest(rawBody);
  } catch (error) {
    const message =
      error instanceof CrawlValidationError
        ? error.message
        : "Invalid crawl request.";
    return NextResponse.json({ error: message }, { status: 400 });
  }

  try {
    const sessionId = await readSessionId(request);
    const response = await crawlUrlViaPython(validated, identityHeaders(request, sessionId));
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      return NextResponse.json(
        {
          error:
            (payload as { detail?: string; error?: string }).detail ||
            (payload as { error?: string }).error ||
            `Crawl failed with HTTP ${response.status}.`,
        },
        { status: response.status },
      );
    }
    return NextResponse.json(payload);
  } catch (error) {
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
}
