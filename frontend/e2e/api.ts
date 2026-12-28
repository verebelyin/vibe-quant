import { type APIRequestContext, expect } from "@playwright/test";

// 127.0.0.1, not localhost: uvicorn binds IPv4 only, but Node resolves
// `localhost` to ::1 first → ECONNREFUSED under load.
export const API = process.env.E2E_API_URL ?? "http://127.0.0.1:8001";

export async function getJson<T>(request: APIRequestContext, path: string): Promise<T> {
  const resp = await request.get(`${API}${path}`);
  expect(resp.ok(), `GET ${path} -> HTTP ${resp.status()}`).toBeTruthy();
  return (await resp.json()) as T;
}
