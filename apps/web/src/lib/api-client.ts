/**
 * Typed fetch wrapper for the CPCoach API.
 *
 * Paths, parameters and response bodies come only from the generated OpenAPI types in
 * `src/lib/api/schema.d.ts` (`make gen-api`); nothing here is hand-written per endpoint.
 * Every non-2xx response becomes an `ApiError` carrying the API's error envelope
 * `{error: {code, message}}`, the HTTP status and `Retry-After` when present.
 *
 * Cold starts: the free Render instance sleeps after 15 min and takes ~1 min to wake. While it
 * wakes, requests either hang or get a 502/503/504 from Render's proxy (not our JSON envelope),
 * or fail at the network level. Those are classified as `kind: "unreachable"` so callers can
 * retry and show "Waking up the server…" instead of an error.
 */
import type { components, paths } from "@/lib/api/schema";

export type Schemas = components["schemas"];

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/+$/, "");

/** Generous by default: a cold start plus a first sync can take well over a minute. */
export const DEFAULT_TIMEOUT_MS = 100_000;

// ----------------------------------------------------------------------------- type plumbing
type Method = "get" | "post";
type Operation<P extends keyof paths, M extends Method> = NonNullable<paths[P][M]>;

export type PathsWith<M extends Method> = {
  [P in keyof paths]: [Operation<P, M>] extends [never] ? never : P;
}[keyof paths];

type JsonBody<R> = R extends { content: { "application/json": infer J } } ? J : never;
export type ResponseOf<P extends keyof paths, M extends Method> =
  Operation<P, M> extends { responses: { 200: infer R } } ? JsonBody<R> : never;

type PathParamsOf<Op> = Op extends { parameters: { path: infer PP } }
  ? [PP] extends [undefined] | [never]
    ? never
    : PP
  : never;
type QueryParamsOf<Op> = Op extends { parameters: { query?: infer Q } }
  ? [Q] extends [undefined] | [never]
    ? never
    : NonNullable<Q>
  : never;

type ParamsArg<Op> = ([PathParamsOf<Op>] extends [never]
  ? { path?: undefined }
  : { path: PathParamsOf<Op> }) &
  ([QueryParamsOf<Op>] extends [never] ? { query?: undefined } : { query?: QueryParamsOf<Op> });

export interface RequestOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
}

// ----------------------------------------------------------------------------- errors
export type ApiErrorKind =
  /** Our API answered with its error envelope (4xx/5xx). */
  | "api"
  /** No usable answer: network failure, timeout, or a proxy page while the instance wakes. */
  | "unreachable";

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status: number | null;
  readonly code: string;
  readonly retryAfterS: number | null;
  readonly requestId: string | null;

  constructor(init: {
    kind: ApiErrorKind;
    status: number | null;
    code: string;
    message: string;
    retryAfterS?: number | null;
    requestId?: string | null;
  }) {
    super(init.message);
    this.name = "ApiError";
    this.kind = init.kind;
    this.status = init.status;
    this.code = init.code;
    this.retryAfterS = init.retryAfterS ?? null;
    this.requestId = init.requestId ?? null;
  }

  /** Worth retrying automatically (server waking up, Codeforces briefly busy...). */
  get transient(): boolean {
    if (this.kind === "unreachable") return true;
    return this.code === "cf_busy" || this.code === "cf_unavailable" || this.code === "unavailable";
  }
}

export function isApiError(e: unknown): e is ApiError {
  return e instanceof ApiError;
}

function parseRetryAfter(value: string | null): number | null {
  if (value === null) return null;
  const n = Number(value);
  return Number.isFinite(n) && n >= 0 ? n : null;
}

function isEnvelope(body: unknown): body is { error: { code: string; message: string } } {
  if (typeof body !== "object" || body === null || !("error" in body)) return false;
  const err = (body as { error: unknown }).error;
  return (
    typeof err === "object" &&
    err !== null &&
    typeof (err as { code?: unknown }).code === "string" &&
    typeof (err as { message?: unknown }).message === "string"
  );
}

// ----------------------------------------------------------------------------- core
export function buildUrl(
  template: string,
  path?: Record<string, string | number>,
  query?: Record<string, string | number | boolean | null | undefined>,
): string {
  const filled = template.replace(/\{(\w+)\}/g, (_, name: string) => {
    const value = path?.[name];
    if (value === undefined) throw new Error(`missing path parameter: ${name}`);
    return encodeURIComponent(String(value));
  });
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(query ?? {})) {
    if (v !== undefined && v !== null) qs.set(k, String(v));
  }
  const suffix = qs.size > 0 ? `?${qs.toString()}` : "";
  return `${API_BASE_URL}${filled}${suffix}`;
}

async function request<T>(method: "GET" | "POST", url: string, opts: RequestOptions): Promise<T> {
  const timeout = AbortSignal.timeout(opts.timeoutMs ?? DEFAULT_TIMEOUT_MS);
  const signal = opts.signal ? AbortSignal.any([opts.signal, timeout]) : timeout;

  let res: Response;
  try {
    res = await fetch(url, { method, signal, headers: { Accept: "application/json" } });
  } catch (e) {
    if (opts.signal?.aborted) throw e; // the caller cancelled (e.g. unmounted): not an error
    const timedOut = timeout.aborted;
    throw new ApiError({
      kind: "unreachable",
      status: null,
      code: timedOut ? "timeout" : "network",
      message: timedOut
        ? "The server took too long to respond."
        : "Could not reach the server.",
    });
  }

  const requestId = res.headers.get("x-request-id");
  let body: unknown = null;
  const isJson = res.headers.get("content-type")?.includes("application/json") ?? false;
  if (isJson) {
    try {
      body = await res.json();
    } catch {
      body = null;
    }
  }

  if (res.ok && isJson) return body as T;

  if (isEnvelope(body)) {
    throw new ApiError({
      kind: "api",
      status: res.status,
      code: body.error.code,
      message: body.error.message,
      retryAfterS: parseRetryAfter(res.headers.get("retry-after")),
      requestId,
    });
  }
  // Not our envelope: Render's proxy (waking / restarting instance) or something in between.
  const proxyish = res.status === 502 || res.status === 503 || res.status === 504;
  throw new ApiError({
    kind: proxyish ? "unreachable" : "api",
    status: res.status,
    code: proxyish ? "waking" : `http_${res.status}`,
    message: proxyish ? "The server is starting up." : `Unexpected response (${res.status}).`,
    retryAfterS: parseRetryAfter(res.headers.get("retry-after")),
    requestId,
  });
}

/** `GET` a path from the OpenAPI document. Path/query parameters are type-checked. */
export function apiGet<P extends PathsWith<"get">>(
  path: P,
  params: ParamsArg<Operation<P, "get">>,
  opts: RequestOptions = {},
): Promise<ResponseOf<P, "get">> {
  const url = buildUrl(
    path,
    params.path as Record<string, string | number> | undefined,
    params.query as Record<string, string | number | boolean> | undefined,
  );
  return request("GET", url, opts);
}

/** `POST` a path from the OpenAPI document (no request bodies in this API). */
export function apiPost<P extends PathsWith<"post">>(
  path: P,
  params: ParamsArg<Operation<P, "post">>,
  opts: RequestOptions = {},
): Promise<ResponseOf<P, "post">> {
  const url = buildUrl(
    path,
    params.path as Record<string, string | number> | undefined,
    params.query as Record<string, string | number | boolean> | undefined,
  );
  return request("POST", url, opts);
}
