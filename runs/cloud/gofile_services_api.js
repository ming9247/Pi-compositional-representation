/**
 * Thin API client: JSON in/out, Bearer auth, timeouts. Never throws raw
 * fetch errors — every failure is an ApiError with a `kind`:
 * 'invalid' (token/account rejected), 'rateLimit', 'input' (bad value),
 * 'transient' (5xx/timeout/offline — safe to retry).
 */
import { API_BASE_URL } from '../core/config.js';

export class ApiError extends Error {
  constructor(message, { kind, httpStatus, apiStatus, apiMessage, cause } = {}) {
    super(message);
    this.name = 'ApiError';
    this.kind = kind ?? 'transient';
    this.httpStatus = httpStatus;
    this.apiStatus = apiStatus;
    this.apiMessage = apiMessage; // server-provided human message, when the payload carries one
    this.cause = cause;
  }
}

/**
 * User-facing wording for 'transient' failures (API down, 5xx, timeout,
 * offline). A blocked/failed fetch looks the same whether OUR servers are
 * down or the visitor's connection is: navigator.onLine === false is the
 * only reliable "it's your side" signal, so everything else is presented as
 * a temporary server-side outage (data safe, try again later).
 */
export function isBrowserOffline() {
  return typeof navigator !== 'undefined' && navigator.onLine === false;
}

export function unreachableText() {
  return isBrowserOffline()
    ? {
      title: 'You appear to be offline',
      message: 'Check your internet connection, then try again.',
      short: 'You appear to be offline — check your internet connection and try again.',
    }
    : {
      title: 'Gofile servers are temporarily unreachable',
      message: 'This is a temporary issue on our side — your files and data are safe. Please try again in a few minutes.',
      short: 'Gofile servers are temporarily unreachable — your data is safe, please try again in a few minutes.',
    };
}

const DEFAULT_TIMEOUT_MS = 15_000;

/**
 * Long operations — delete/copy/move/import/restore/recycle-empty/search and
 * recursive updates walk whole subtrees server-side and can run for minutes.
 * The ceiling is nginx's proxy_read_timeout (600s, gofileNginx/nginx.conf);
 * past it nginx answers 504 while the server keeps working. Sitting slightly
 * ABOVE that ceiling lets this client receive the clean 504 (classified
 * 'transient', retryable) instead of racing its own abort against it.
 * Keep the two in sync: if nginx's timeout changes, change this one too.
 * (gofileServer's Node requestTimeout, 300s by default, only bounds
 * RECEIVING the request, not the handler's processing time — not a ceiling.)
 */
export const LONG_OPERATION_TIMEOUT_MS = 610_000;

function classifyHttpStatus(status) {
  if (status === 429) return 'rateLimit';
  if (status === 401 || status === 403) return 'invalid';
  if (status >= 400 && status < 500) return 'input';
  return 'transient';
}

function classifyApiStatus(apiStatus) {
  if (apiStatus === 'error-rateLimit') return 'rateLimit';
  if (apiStatus === 'error-token' || apiStatus === 'error-wrongToken' || apiStatus === 'error-accountId') {
    return 'invalid';
  }
  return 'input';
}

// The human message lives in data.message on most endpoints, top-level message on a few legacy ones.
function apiMessageOf(result) {
  if (typeof result?.data?.message === 'string') return result.data.message;
  if (typeof result?.message === 'string') return result.message;
  return undefined;
}

/**
 * fetch() wrapper — resolves with the response `data` payload, or the full
 * body `{ status, data, metadata? }` with `envelope: true` (endpoints that
 * return pagination info next to `data`).
 */
export async function apiFetch(path, { method = 'GET', body, token, headers: extraHeaders, timeout = DEFAULT_TIMEOUT_MS, envelope = false } = {}) {
  const headers = { ...extraHeaders };
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  if (token) headers['Authorization'] = `Bearer ${token}`;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);

  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
  } catch (error) {
    // AbortError (timeout) and TypeError (offline / DNS / CORS) are transient.
    throw new ApiError('Network error', { kind: 'transient', cause: error });
  } finally {
    clearTimeout(timer);
  }

  // The API always answers JSON, but a proxy/gateway error page may not be.
  const result = await response.json().catch(() => null);

  if (!response.ok) {
    throw new ApiError(`HTTP ${response.status}`, {
      kind: classifyHttpStatus(response.status),
      httpStatus: response.status,
      apiStatus: result?.status,
      apiMessage: apiMessageOf(result),
    });
  }
  if (result?.status !== 'ok') {
    const apiStatus = result?.status ?? 'error-noResponse';
    throw new ApiError(apiStatus, {
      kind: classifyApiStatus(apiStatus),
      httpStatus: response.status,
      apiStatus,
      apiMessage: apiMessageOf(result),
    });
  }
  return envelope ? result : result.data;
}

export const api = {
  /** POST /accounts with no body: mints a fresh guest account. */
  createGuestAccount: () => apiFetch('/accounts', { method: 'POST' }),

  /** POST /accounts {email}: emails a login link (creates the account if needed). */
  sendLoginLink: (email) => apiFetch('/accounts', { method: 'POST', body: { email } }),

  getAccount: (token) => apiFetch('/accounts/website', { token }),

  deleteAccount: (token) => apiFetch('/accounts', { method: 'DELETE', token }),

  /**
   * POST /accounts/:accountId/resettoken — rotates the API token; the new one
   * is emailed as a login link, never returned (so it is never offered to
   * guests: their synthetic address would orphan the account).
   */
  resetAccountToken: (accountId, token) =>
    apiFetch(`/accounts/${encodeURIComponent(accountId)}/resettoken`, { method: 'POST', token }),

  /** GET /ipinfo — anonymous IP/network info for the caller (speed test page). */
  getIpInfo: () => apiFetch('/ipinfo'),
};
