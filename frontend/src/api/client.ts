import axios, { AxiosError, type AxiosInstance, type InternalAxiosRequestConfig } from "axios";
import { useAuthStore } from "../store/auth";
import type { TokenResponse } from "../types/api";

export const API_BASE = import.meta.env.VITE_API_BASE ?? "/api/v1";

type RetryConfig = InternalAxiosRequestConfig & { _retry?: boolean };

let refreshPromise: Promise<string> | null = null;

/** Single-flight refresh: concurrent 401s share one /auth/refresh call. */
export function refreshAccessToken(client: AxiosInstance): Promise<string> {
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
          const token = await refreshAccessToken(client);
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

export function errorMessage(err: unknown, fallback = "Request failed"): string {
  if (axios.isAxiosError(err)) {
    const d = err.response?.data as { detail?: unknown } | undefined;
    if (typeof d?.detail === "string") return d.detail;
    if (Array.isArray(d?.detail)) return "Validation failed — check the form fields.";
    return err.message || fallback;
  }
  return err instanceof Error ? err.message : fallback;
}
