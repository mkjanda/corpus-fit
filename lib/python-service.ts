const DEFAULT_PYTHON_URL = "http://127.0.0.1:8000";

export function pythonServiceUrl(): string {
  return process.env.PYTHON_SERVICE_URL || DEFAULT_PYTHON_URL;
}

export async function pythonFetch(
  path: string,
  init?: RequestInit,
): Promise<Response> {
  const url = `${pythonServiceUrl()}${path}`;
  return fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
}
