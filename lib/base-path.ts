/**
 * Optional URL prefix for serving CorpusFit under a sub-path such as
 * `/corpusfit`. Set `NEXT_PUBLIC_BASE_PATH` before `next build` and keep it
 * set for `next start`. Unset means the app is served at `/`.
 */

export function normalizeBasePath(raw: string | undefined): string {
  const trimmed = (raw ?? "").trim().replace(/^\/+|\/+$/g, "");
  return trimmed ? `/${trimmed}` : "";
}

export function basePath(): string {
  // Next.js inlines this literal `process.env.NEXT_PUBLIC_*` reference at build time.
  return normalizeBasePath(process.env.NEXT_PUBLIC_BASE_PATH);
}

/** Prefix a root-relative app path, such as `/api/health`, with the base path. */
export function withBasePath(path: string): string {
  const suffix = path.startsWith("/") ? path : `/${path}`;
  return `${basePath()}${suffix}`;
}
