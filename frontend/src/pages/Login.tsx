import { useState } from "react";
import { useForm } from "react-hook-form";
import { Link, useNavigate } from "react-router-dom";
import { errorMessage } from "../api/client";
import { authApi, useAuthConfig } from "../api/endpoints";
import { DEMO_CREDENTIALS, isDemoMode } from "../demo/mode";
import { useAuthStore } from "../store/auth";
import { useUiStore } from "../store/ui";
import { loginSchema, registerSchema } from "../types/api";

export default function Login() {
  const navigate = useNavigate();
  const setTokens = useAuthStore((s) => s.setTokens);
  const setUser = useAuthStore((s) => s.setUser);
  const toast = useUiStore((s) => s.toast);
  const authConfig = useAuthConfig();
  const needsAdmin = authConfig.data?.needs_admin ?? false;
  const [mode, setMode] = useState<"login" | "register">("login");
  const [serverError, setServerError] = useState<string | null>(null);
  const demo = isDemoMode();
  const { register, handleSubmit, formState: { errors, isSubmitting } } = useForm<{
    username: string;
    email?: string;
    password: string;
  }>({ defaultValues: demo ? { ...DEMO_CREDENTIALS } : undefined });

  const onSubmit = handleSubmit(async (values) => {
    setServerError(null);
    try {
      if (mode === "register") {
        const parsed = registerSchema.parse({ username: values.username, email: values.email ?? "", password: values.password });
        await authApi.register(parsed);
        toast("Account created. You can now sign in.");
        setMode("login");
        return;
      }
      loginSchema.parse(values);
      const tokens = await authApi.login(values.username, values.password);
      setTokens(tokens.access_token, tokens.refresh_token);
      // /auth/me needs the new token in the store — set before fetching.
      const me = await authApi.me();
      setUser(me);
      toast(`Welcome, ${me.username}`);
      navigate("/monitor", { replace: true });
    } catch (err) {
      setServerError(errorMessage(err, mode === "register" ? "Registration failed" : "Login failed"));
    }
  });

  return (
    <main className="mx-auto flex min-h-screen max-w-md items-center px-4">
      <div className="card w-full p-6">
        <h1 className="text-2xl font-bold">VisionGuard</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
          {mode === "login" ? "Sign in to the monitoring console." : "Create the first account — it becomes admin when no users exist."}
        </p>
        {serverError && (
          <div role="alert" className="mt-4 rounded border border-red-300 bg-red-50 p-3 text-red-900 dark:bg-red-950 dark:text-red-100">
            {serverError}
          </div>
        )}
        <form onSubmit={onSubmit} className="mt-4 space-y-4" noValidate>
          <div>
            <label className="label" htmlFor="username">Username</label>
            <input id="username" className="input" autoComplete="username" {...register("username", { required: "Username is required" })} />
            {errors.username && <p role="alert" className="text-sm text-red-700">{errors.username.message}</p>}
          </div>
          {mode === "register" && (
            <div>
              <label className="label" htmlFor="email">Email</label>
              <input id="email" type="email" className="input" autoComplete="email" {...register("email", { required: "Email is required" })} />
              {errors.email && <p role="alert" className="text-sm text-red-700">{errors.email.message}</p>}
            </div>
          )}
          <div>
            <label className="label" htmlFor="password">Password</label>
            <input id="password" type="password" className="input" autoComplete={mode === "login" ? "current-password" : "new-password"} {...register("password", { required: "Password is required", minLength: mode === "register" ? { value: 10, message: "At least 10 characters" } : undefined })} />
            {errors.password && <p role="alert" className="text-sm text-red-700">{errors.password.message}</p>}
          </div>
          <button type="submit" className="btn w-full" disabled={isSubmitting}>
            {isSubmitting ? "Please wait…" : mode === "login" ? "Sign in" : "Create account"}
          </button>
        </form>
        {needsAdmin && mode === "login" && (
          <button type="button" className="btn-secondary mt-4 w-full" onClick={() => setMode("register")}>
            First run? Create admin account
          </button>
        )}
        {mode === "register" && (
          <button type="button" className="btn-secondary mt-4 w-full" onClick={() => setMode("login")}>
            Back to sign in
          </button>
        )}
        {demo && (
          <div className="mt-4 space-y-2 text-sm text-slate-600 dark:text-slate-300">
            <p>
              Public demo with sample data: the sign-in is filled in (<code>{DEMO_CREDENTIALS.username}</code> /{" "}
              <code>{DEMO_CREDENTIALS.password}</code>), so just press Sign in.
            </p>
            <p>
              <Link className="font-semibold text-emerald-800 underline dark:text-emerald-400" to="/try">
                Or try the AI on your own camera
              </Link>
              , which runs in your browser.
            </p>
          </div>
        )}
      </div>
    </main>
  );
}
