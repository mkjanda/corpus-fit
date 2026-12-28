import { cookies } from "next/headers";
import { randomBytes } from "crypto";
import { basePath } from "@/lib/base-path";

export const SESSION_COOKIE = "corpusfit_session";

const COOKIE_MAX_AGE_SECONDS = 60 * 60 * 24 * 365;

export function newSessionToken(): string {
  return randomBytes(32).toString("hex");
}

export function cookieValueFromHeader(
  cookieHeader: string | null | undefined,
  name: string,
): string | undefined {
  if (!cookieHeader) {
    return undefined;
  }
  for (const part of cookieHeader.split(";")) {
    const trimmed = part.trim();
    if (!trimmed) {
      continue;
    }
    const eq = trimmed.indexOf("=");
    if (eq <= 0) {
      continue;
    }
    if (trimmed.slice(0, eq) !== name) {
      continue;
    }
    const value = trimmed.slice(eq + 1).trim();
    return value || undefined;
  }
  return undefined;
}

export function sessionIdFromRequest(request?: Request): string | undefined {
  if (!request) {
    return undefined;
  }
  return cookieValueFromHeader(request.headers.get("cookie"), SESSION_COOKIE);
}

export async function readSessionId(request?: Request): Promise<string | undefined> {
  const fromRequest = sessionIdFromRequest(request);
  if (fromRequest) {
    return fromRequest;
  }
  try {
    const store = await cookies();
    return store.get(SESSION_COOKIE)?.value;
  } catch {
    return undefined;
  }
}

export function sessionCookieOptions() {
  return {
    httpOnly: true,
    sameSite: "lax" as const,
    secure: process.env.NODE_ENV === "production",
    path: basePath() || "/",
    maxAge: COOKIE_MAX_AGE_SECONDS,
  };
}
