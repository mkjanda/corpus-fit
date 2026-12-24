import { cookies } from "next/headers";
import { randomBytes } from "crypto";

export const SESSION_COOKIE = "corpusfit_session";

const COOKIE_MAX_AGE_SECONDS = 60 * 60 * 24 * 365;

export function newSessionToken(): string {
  return randomBytes(32).toString("hex");
}

export async function readSessionId(): Promise<string | undefined> {
  const store = await cookies();
  return store.get(SESSION_COOKIE)?.value;
}

export function sessionCookieOptions() {
  return {
    httpOnly: true,
    sameSite: "lax" as const,
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge: COOKIE_MAX_AGE_SECONDS,
  };
}
