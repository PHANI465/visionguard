import axios, { AxiosError, type AxiosInstance, type InternalAxiosRequestConfig } from "axios";
import { useAuthStore } from "../store/auth";
import type { TokenResponse } from "../types/api";

export const API_BASE = import.meta.env.VITE_API_BASE ?? "/api/v1";

type RetryConfig = InternalAxiosRequestConfig & { _retry?: boolean };

let refreshPromise: Promise<string> | null = null;

/** Single-flight refresh: concurrent 401s share one /auth/refresh call. */
export function refreshAccessToken(): Promise<string> {
  if (refreshPromise) return refreshPromise;
  refreshPromise = (async () => {
    const { refreshToken } = useAuthStore.getState();
    if (!refreshToken) throw new Error("No refresh token");
    const res = await axios.post<TokenResponse>(`${API_BASE}/auth/refresh`, {
      refresh_token: refreshToken,
    });
    useAuthStore.getState().setTokens(res.data.access_token, res.data.refresh_token);
    return res.data.access_token;
  })().finally(() => {
    refreshPromise = null;
  });
  return refreshPromise;
}

export function createClient(): AxiosInstance {
  const client = axios.create({ baseURL: API_BASE });
  client.interceptors.request.use((config) => {
    const token = useAuthStore.getState().accessToken;
    if (token) config.headers.Authorization = `Bearer ${token}`;
    return config;
  });
  client.interceptors.response.use(
    (r) => r,
    async (error: AxiosError) => {
      const original = error.config as RetryConfig | undefined;
      if (error.response?.status === 401 && original && !original._retry) {
        original._retry = true;
        try {
          const token = await refreshAccessToken();
          original.headers.Authorization = `Bearer ${token}`;
          return client(original);
        } catch {
          useAuthStore.getState().logout();
          return Promise.reject(error);
        }
      }
      return Promise.reject(error);
    },
  );
  return client;
}

export const api = createClient();

/** Machine code from the `{detail, code}` error envelope, if present. */
export function errorCode(err: unknown): string | null {
  if (!axios.isAxiosError(err)) return null;
  const d = err.response?.data as { code?: unknown } | undefined;
  return typeof d?.code === "string" ? d.code : null;
}

/** Seconds from a `Retry-After` header on a 429, if the server sent one. */
export function retryAfterSeconds(err: unknown): number | null {
  if (!axios.isAxiosError(err)) return null;
  const raw = err.response?.headers?.["retry-after"];
  const n = typeof raw === "string" ? Number(raw) : NaN;
  return Number.isFinite(n) ? n : null;
}

export type ValidationDetail = {
  loc: (string | number)[];
  msg: string;
  type?: string;
};

/** FastAPI 422 `detail` entries as human-readable lines (`body.name: …`). */
export function validationMessages(err: unknown): string[] {
  if (!axios.isAxiosError(err)) return [];
  const d = err.response?.data as { detail?: unknown } | undefined;
  if (!Array.isArray(d?.detail)) return [];
  return d.detail.flatMap((item) => {
    if (!item || typeof item !== "object") return [];
    const row = item as ValidationDetail;
    if (typeof row.msg !== "string") return [];
    const path = Array.isArray(row.loc) ? row.loc.filter((p) => p !== "body").join(".") : "";
    return path ? [`${path}: ${row.msg}`] : [row.msg];
  });
}

export function errorMessage(err: unknown, fallback = "Request failed"): string {
  if (axios.isAxiosError(err)) {
    const d = err.response?.data as { detail?: unknown; code?: unknown } | undefined;
    const detail = typeof d?.detail === "string" ? d.detail : null;
    const fieldMsgs = validationMessages(err);
    if (fieldMsgs.length) return fieldMsgs.join(" ");
    // Branch on the machine code (02-CONTRACTS error envelope).
    switch (d?.code) {
      case "capacity":
        return `${detail ?? "Maximum number of concurrent sessions reached"} Wait for another session to finish, then retry.`;
      case "source_error":
        return detail ?? "The video source could not be started. Check the source and try again.";
      case "unknown_profile":
        return `${detail ?? "Unknown rules profile"} Pick a different rules profile.`;
      case "rate_limited": {
        const wait = retryAfterSeconds(err);
        return wait !== null
          ? `Too many requests — retry after ${wait} seconds.`
          : (detail ?? "Too many requests — wait a moment and retry.");
      }
      default:
        break;
    }
    if (err.response?.status === 413) {
      return "File is too large — the server upload limit was reached. Choose a smaller video.";
    }
    if (detail) return detail;
    return err.message || fallback;
  }
  return err instanceof Error ? err.message : fallback;
}
