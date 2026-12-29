import { fetchPageUsage, pythonUnreachable } from "@/lib/page-usage";
import { readSessionId } from "@/lib/session";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  const sessionId = await readSessionId(request);
  try {
    return await fetchPageUsage(request, sessionId);
  } catch (error) {
    return pythonUnreachable(error);
  }
}
