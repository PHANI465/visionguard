import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { useAuthStore } from "../store/auth";
import type { Role } from "../types/api";

export function setTestUser(role: Role = "admin") {
  useAuthStore.setState({
    accessToken: `access-${role === "admin" ? "admin" : role === "monitor" ? "monitor1" : "viewer1"}-token`,
    refreshToken: `refresh-${role === "admin" ? "admin" : role === "monitor" ? "monitor1" : "viewer1"}-token`,
    user: {
      id: "test-user",
      username: role === "admin" ? "admin" : role === "monitor" ? "monitor1" : "viewer1",
      email: "test@visionguard.local",
      role,
      is_active: true,
      created_at: "2026-11-01T09:00:00Z",
    },
  });
}

export function renderApp(ui: ReactElement, route = "/") {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[route]}>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
}

export class FakeWebSocket {
  static instances: FakeWebSocket[] = [];
  static OPEN = 1;
  readyState = 1;
  sent: string[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((ev: { data: string }) => void) | null = null;
  onclose: ((ev: { code: number }) => void) | null = null;
  onerror: (() => void) | null = null;
  url: string;
  constructor(url: string) {
    this.url = url;
    FakeWebSocket.instances.push(this);
  }
  send(data: string) {
    this.sent.push(data);
  }
  close() {
    this.readyState = 3;
  }
  emit(data: unknown) {
    this.onmessage?.({ data: typeof data === "string" ? data : JSON.stringify(data) });
  }
  open() {
    this.onopen?.();
  }
  closeWith(code: number) {
    this.onclose?.({ code });
  }
}
