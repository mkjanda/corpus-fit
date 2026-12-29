import { createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import diagnosticsChannel from "node:diagnostics_channel";
import type { IncomingMessage } from "node:http";
import { isIP } from "node:net";

/** Internal header carrying the TCP peer address seen by this Node server. */
export const PEER_HEADER = "x-corpusfit-peer";
/** Header Next.js sends to the Python service with the resolved client IP. */
export const CLIENT_IP_HEADER = "x-corpusfit-client-ip";

type PeerState = { secret: Buffer };

const STATE_KEY = Symbol.for("corpusfit.peerAddress");

function peerState(): PeerState | undefined {
  return (globalThis as Record<symbol, PeerState | undefined>)[STATE_KEY];
}

function sign(secret: Buffer, address: string): string {
  return createHmac("sha256", secret).update(address).digest("hex");
}

/**
 * Stamp every incoming HTTP request with its socket peer address. Route
 * handlers only see headers, and Next.js keeps a client-supplied
 * X-Forwarded-For, so the peer has to be captured here.
 */
export function installPeerAddressCapture(): void {
  if (peerState()) {
    return;
  }
  const state: PeerState = { secret: randomBytes(32) };
  (globalThis as Record<symbol, PeerState | undefined>)[STATE_KEY] = state;
  diagnosticsChannel.subscribe("http.server.request.start", (message) => {
    const request = (message as { request?: IncomingMessage }).request;
    if (!request?.headers) {
      return;
    }
    const address = request.socket?.remoteAddress;
    if (!address) {
      delete request.headers[PEER_HEADER];
      return;
    }
    request.headers[PEER_HEADER] = `${address};${sign(state.secret, address)}`;
  });
}

function peerAddress(headers: Headers): string | undefined {
  const state = peerState();
  const raw = headers.get(PEER_HEADER);
  if (!state || !raw) {
    return undefined;
  }
  const [address, signature] = raw.split(";");
  if (!address || !signature) {
    return undefined;
  }
  const expected = Buffer.from(sign(state.secret, address));
  const actual = Buffer.from(signature);
  if (expected.length !== actual.length || !timingSafeEqual(expected, actual)) {
    return undefined;
  }
  return normalizeIp(address);
}

export function normalizeIp(value: string | null | undefined): string | undefined {
  let text = (value || "").trim();
  if (text.startsWith("[") && text.endsWith("]")) {
    text = text.slice(1, -1);
  }
  if (!text || !isIP(text)) {
    return undefined;
  }
  text = text.toLowerCase();
  if (text.startsWith("::ffff:") && isIP(text.slice(7)) === 4) {
    return text.slice(7);
  }
  return text;
}

export function isLoopbackIp(address: string): boolean {
  return address === "::1" || (isIP(address) === 4 && address.startsWith("127."));
}

/**
 * Resolve the client IP. X-Real-IP and X-Forwarded-For are honored only when
 * the TCP peer is the local nginx proxy on loopback.
 */
export function resolveClientIp(peer: string | undefined, headers: Headers): string | undefined {
  if (!peer) {
    return undefined;
  }
  if (!isLoopbackIp(peer)) {
    return peer;
  }
  const realIp = normalizeIp(headers.get("x-real-ip"));
  if (realIp) {
    return realIp;
  }
  const forwarded = headers.get("x-forwarded-for");
  if (forwarded) {
    // The rightmost entry is the one the local proxy appended.
    const last = normalizeIp(forwarded.split(",").pop());
    if (last) {
      return last;
    }
  }
  return peer;
}

export function clientIpFromRequest(request: Request): string | undefined {
  return resolveClientIp(peerAddress(request.headers), request.headers);
}
