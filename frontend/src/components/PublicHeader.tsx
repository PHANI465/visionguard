import { Link, NavLink } from "react-router-dom";
import { Github } from "lucide-react";
import { Wordmark } from "./Viewfinder";
import { REPO_URL } from "../demo/mode";

const linkCls = ({ isActive }: { isActive: boolean }) =>
  `rounded-md px-3 py-2 ${isActive ? "bg-white text-ink dark:bg-slate-900 dark:text-slate-50" : "hover:bg-white dark:hover:bg-slate-900"}`;

/** Header for the public pages that need no sign-in (/try and /release). */
export function PublicHeader() {
  return (
    <header className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 py-4 sm:px-6">
      <Link to="/try" aria-label="VisionGuard home">
        <Wordmark />
      </Link>
      <nav aria-label="Demo" className="ml-auto flex flex-wrap items-center gap-1 text-sm font-medium">
        <NavLink to="/try" className={linkCls}>
          Try live
        </NavLink>
        <NavLink to="/release" className={linkCls}>
          Model releases
        </NavLink>
        <Link to="/login" className="rounded-md px-3 py-2 hover:bg-white dark:hover:bg-slate-900">
          Dashboard<span className="hidden sm:inline"> demo</span>
        </Link>
        <a href={REPO_URL} className="inline-flex items-center gap-1.5 rounded-md px-3 py-2 hover:bg-white dark:hover:bg-slate-900" target="_blank" rel="noreferrer">
          <Github size={16} aria-hidden="true" /> Source
        </a>
      </nav>
    </header>
  );
}
