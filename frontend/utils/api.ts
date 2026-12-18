import { API_URL } from "../config/env";

export type Source = {
  title: string;
  url: string;
  snippet: string;
  score: number | null;
};

export type AskResponse = {
  query: string;
  search_query: string;
  answer: string;
  sources: Source[];
  conversation_id: number;
};

export type AskPayload = {
  query: string;
  top_k: number;
  history: { role: "user" | "assistant"; content: string }[];
  conversation_id: number | null;
};

export type ApiErrorKind =
  | "rate_limited"
  | "not_found"
  | "unavailable"
  | "upstream"
  | "network"
  | "unknown";

// Anonymous owner of this browser's conversation history. It is a random UUID
// created on the first visit and kept in localStorage; the backend uses it to
// return only this browser's conversations. Treat it like a password: it is
// never shown in the UI. If localStorage is unavailable (some private modes),
// the id lives in memory and the history is lost when the tab closes.
const OWNER_ID_KEY = "search-engine-owner-id";
let memoryOwnerId: string | null = null;

export function getOwnerId(): string {
  try {
    const stored = window.localStorage.getItem(OWNER_ID_KEY);
    if (stored) return stored;
    const created = crypto.randomUUID();
    window.localStorage.setItem(OWNER_ID_KEY, created);
    return created;
  } catch {
    if (!memoryOwnerId) memoryOwnerId = crypto.randomUUID();
    return memoryOwnerId;
  }
}

export function ownerHeaders(): Record<string, string> {
  return { "X-Owner-Id": getOwnerId() };
}

export class ApiError extends Error {
  constructor(
    public kind: ApiErrorKind,
    message: string,
    public retryAfter?: number,
    public limit?: string,
  ) {
    super(message);
  }
}

// Backend error shapes:
//   429 -> detail = { code, limit, retry_after, message }   (object)
//   503 -> detail = { code, message }                        (object)
//   502 -> detail = "text"                                   (string)
//   404 -> detail = "text"  (conversation missing or not yours)
//   400 -> detail = "text"  (missing or invalid X-Owner-Id)
//   422 -> detail = [ ... ]                                  (list, FastAPI validation)
// Reading detail as a string unconditionally would show "[object Object]".
export async function askQuestion(payload: AskPayload): Promise<AskResponse> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...ownerHeaders() },
      body: JSON.stringify(payload),
    });
  } catch {
    throw new ApiError(
      "network",
      "Cannot reach the server. Check your connection and try again.",
    );
  }

  if (res.ok) return res.json();

  const body = await res.json().catch(() => null);
  const detail = body?.detail;

  if (res.status === 429 && detail && typeof detail === "object") {
    throw new ApiError(
      "rate_limited",
      detail.message ?? "Too many requests. Please try again later.",
      typeof detail.retry_after === "number" ? detail.retry_after : undefined,
      detail.limit,
    );
  }
  if (res.status === 503) {
    const message =
      detail && typeof detail === "object" && typeof detail.message === "string"
        ? detail.message
        : "The service is temporarily unavailable. Please try again later.";
    throw new ApiError("unavailable", message);
  }
  if (res.status === 502) {
    throw new ApiError(
      "upstream",
      typeof detail === "string"
        ? detail
        : "The search or the model failed. Please try again.",
    );
  }
  if (res.status === 404) {
    throw new ApiError(
      "not_found",
      "This conversation is no longer on the server (it may have been reset). Your next question will start a new conversation.",
    );
  }
  throw new ApiError(
    "unknown",
    typeof detail === "string" ? detail : `Request failed (${res.status}).`,
  );
}
