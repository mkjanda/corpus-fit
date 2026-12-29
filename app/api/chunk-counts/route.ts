import { NextResponse } from "next/server";
import { UNSUPPORTED_FILE_MESSAGE, findUnsupportedFilenames } from "@/lib/limits";
import { pythonFetch } from "@/lib/python-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const form = await request.formData();
  const files = form.getAll("files").filter((item): item is File => item instanceof File);
  if (files.length === 0) {
    return NextResponse.json({ error: "Upload at least one file." }, { status: 400 });
  }
  const unsupported = findUnsupportedFilenames(files);
  if (unsupported.length > 0) {
    return NextResponse.json(
      { error: `Unsupported file type (${unsupported.join(", ")}). ${UNSUPPORTED_FILE_MESSAGE}` },
      { status: 400 },
    );
  }

  const outbound = new FormData();
  for (const file of files) {
    outbound.append("files", file, file.name);
  }

  try {
    const response = await pythonFetch("/chunk-counts", {
      method: "POST",
      timeoutMs: 120_000,
      body: outbound,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      return NextResponse.json(
        {
          error:
            (payload as { detail?: string; error?: string }).detail ||
            (payload as { error?: string }).error ||
            `Chunk count failed with HTTP ${response.status}.`,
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
