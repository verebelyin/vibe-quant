/** An error shaped like the one `customInstance` throws. */
export function apiError(status: number, body: unknown): Error {
  const err = new Error(`API error: ${status}`) as Error & { status: number; body: unknown };
  err.status = status;
  err.body = body;
  return err;
}
