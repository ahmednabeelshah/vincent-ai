export async function authenticateSupabaseRequest(request, env, fetchImpl = fetch) {
  const authorization = request.headers.get("authorization") || "";
  if (!authorization.startsWith("Bearer ")) return { ok: false, status: 401, error: "AUTH_REQUIRED" };
  if (!env.SUPABASE_URL || !env.SUPABASE_PUBLISHABLE_KEY) return { ok: false, status: 503, error: "AUTH_NOT_CONFIGURED" };
  let base;
  try { base = new URL(env.SUPABASE_URL); } catch { return { ok: false, status: 503, error: "AUTH_NOT_CONFIGURED" }; }
  if (base.protocol !== "https:") return { ok: false, status: 503, error: "AUTH_NOT_CONFIGURED" };
  try {
    const response = await fetchImpl(new URL("/auth/v1/user", base), {
      headers: { authorization, apikey: env.SUPABASE_PUBLISHABLE_KEY, accept: "application/json" },
      signal: AbortSignal.timeout(8000)
    });
    if (!response.ok) return { ok: false, status: 401, error: "INVALID_SESSION" };
    const user = await response.json();
    if (typeof user.id !== "string" || !/^[0-9a-f-]{36}$/i.test(user.id)) return { ok: false, status: 401, error: "INVALID_SESSION" };
    return { ok: true, user: { id: user.id, email: typeof user.email === "string" ? user.email : null } };
  } catch {
    return { ok: false, status: 503, error: "AUTH_PROVIDER_UNAVAILABLE" };
  }
}
