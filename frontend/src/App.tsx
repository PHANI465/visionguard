import { lazy, Suspense, useEffect, type ReactNode } from "react";
import { Link, Navigate, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { Moon, Sun } from "lucide-react";
import { Wordmark } from "./components/Viewfinder";
import { isDemoMode, REPO_URL } from "./demo/mode";
import { useMe } from "./api/endpoints";
import { Loading } from "./components/ui";
import { roleAtLeast, useAuthStore } from "./store/auth";
import { useUiStore } from "./store/ui";
import type { Role } from "./types/api";

const Login = lazy(() => import("./pages/Login"));
const Monitor = lazy(() => import("./pages/Monitor"));
const Sessions = lazy(() => import("./pages/Sessions"));
const SessionDetail = lazy(() => import("./pages/SessionDetail"));
const Analytics = lazy(() => import("./pages/Analytics"));
const Settings = lazy(() => import("./pages/Settings"));
const TryLive = lazy(() => import("./pages/TryLive"));
const Release = lazy(() => import("./pages/Release"));

function DemoBanner() {
  return (
    <div className="bg-finder text-slate-200">
      <p className="mx-auto max-w-7xl px-4 py-2 text-sm">
        Demo with sample data: no server is running, so the Monitor feed is simulated.{" "}
        <Link className="font-semibold text-track underline" to="/try">Try the real models on your camera</Link> or read the{" "}
        <a className="font-semibold text-track underline" href={REPO_URL} target="_blank" rel="noreferrer">source on GitHub</a>.
      </p>
    </div>
  );
}

export function RequireAuth({ children, minRole }: { children: ReactNode; minRole?: Role }) {
  const token = useAuthStore((s) => s.accessToken);
  const user = useAuthStore((s) => s.user);
  const location = useLocation();
  useMe(Boolean(token && !user));
  if (!token) return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  if (minRole && user && !roleAtLeast(user.role, minRole)) return <Navigate to="/monitor" replace />;
  return <>{children}</>;
}

function Shell() {
  const user = useAuthStore((s) => s.user);
  const logout = useAuthStore((s) => s.logout);
  const theme = useUiStore((s) => s.theme);
  const toggleTheme = useUiStore((s) => s.toggleTheme);
  const toasts = useUiStore((s) => s.toasts);
  const dismissToast = useUiStore((s) => s.dismissToast);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  const linkCls = ({ isActive }: { isActive: boolean }) =>
    `rounded-md px-3 py-2 text-sm font-medium ${isActive ? "bg-brand-600 text-white" : "hover:bg-slate-100 dark:hover:bg-slate-800"}`;
  return (
    <div className="min-h-screen">
      {isDemoMode() && <DemoBanner />}
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:bg-white focus:p-2 dark:focus:bg-slate-900">
        Skip to content
      </a>
      <header className="border-b border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 py-3">
          <Link to="/monitor" aria-label="VisionGuard">
            <Wordmark />
          </Link>
          <nav aria-label="Primary" className="flex flex-wrap gap-1">
            <NavLink to="/monitor" className={linkCls}>Monitor</NavLink>
            <NavLink to="/sessions" className={linkCls}>Sessions</NavLink>
            <NavLink to="/analytics" className={linkCls}>Analytics</NavLink>
            <NavLink to="/settings" className={linkCls}>Settings</NavLink>
            <NavLink to="/try" className={linkCls}>Try live</NavLink>
          </nav>
          <div className="ml-auto flex items-center gap-3">
            <span className="text-sm" aria-label={`Signed in as ${user?.username ?? ""} (${user?.role ?? ""})`}>
              {user?.username} · {user?.role}
            </span>
            <button type="button" className="btn-secondary" onClick={toggleTheme} aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}>
              {theme === "dark" ? <Sun size={16} /> : <Moon size={16} />} Theme
            </button>
            <button type="button" className="btn-secondary" onClick={logout}>
              Log out
            </button>
          </div>
        </div>
      </header>
      <main id="main" className="mx-auto max-w-7xl px-4 py-6">
        <Suspense fallback={<Loading />}>
          <Routes>
            <Route path="/monitor" element={<Monitor />} />
            <Route path="/sessions" element={<Sessions />} />
            <Route path="/sessions/:id" element={<SessionDetail />} />
            <Route path="/analytics" element={<Analytics />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<Navigate to="/monitor" replace />} />
          </Routes>
        </Suspense>
      </main>
      <div aria-live="polite" className="fixed bottom-4 right-4 z-50 space-y-2">
        {toasts.map((t) => (
          <div key={t.id} role="status" className="card flex items-center gap-3 p-3 shadow-lg">
            <span>{t.message}</span>
            <button type="button" className="btn-secondary" onClick={() => dismissToast(t.id)} aria-label="Close notification">
              Close
            </button>
          </div>
        ))}
      </div>
      {/* High-severity live alerts are announced from Monitor via this region */}
      <div aria-live="assertive" aria-atomic="true" className="sr-only" id="vg-alert-region" />
    </div>
  );
}

export default function App() {
  const theme = useUiStore((s) => s.theme);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  return (
    <Routes>
      <Route path="/login" element={<Suspense fallback={<Loading />}><Login /></Suspense>} />
      <Route path="/try" element={<Suspense fallback={<Loading />}><TryLive /></Suspense>} />
      <Route path="/release" element={<Suspense fallback={<Loading />}><Release /></Suspense>} />
      {isDemoMode() && <Route path="/" element={<Navigate to="/try" replace />} />}
      <Route
        path="/*"
        element={
          <RequireAuth>
            <Shell />
          </RequireAuth>
        }
      />
    </Routes>
  );
}
