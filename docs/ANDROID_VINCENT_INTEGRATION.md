# Rupaiyya Android ← Vincent advisory feed: integration handoff (contract `vincent.rupaiyya.advisory/v1`)

Audience: the Rupaiyya Android development agent (and whoever builds the Rupaiyya backend proxy).

**Status, stated plainly.** Nothing here is deployed. The endpoint is implemented and mounted in Vincent's API
code (`api/index.py` → `vincent/quant/supervision/app_api.py`) and tested locally against the real 2026-12-09
paper export, but no Vincent server has `VINCENT_APP_TOKEN_SHA256` or `VINCENT_ADVISORY_REPORT` configured, no
token has been generated, and the Rupaiyya proxy described below does not exist yet. On Vercel the report file
would also need a home: the serverless filesystem is read-only and `vercel.json` does not bundle `data/`, so
production needs either a bundled report path or a different host for this route (open deployment decision).

Source of truth: [`docs/contracts/vincent.rupaiyya.advisory.v1.schema.json`](contracts/vincent.rupaiyya.advisory.v1.schema.json)
(JSON Schema draft 2020-12) and the golden response
[`docs/contracts/examples/advisory_v1_real_20261209.json`](contracts/examples/advisory_v1_real_20261209.json)
(the exact body served for the real export at a fixed clock; regenerate with `python scripts/build_advisory_contract.py`).

---

## 1. What this feed is (and is not)

Vincent reads an exported, anonymised snapshot of Rupaiyya's **paper-trading** records, recomputes every figure
twice with independent implementations, and publishes a read-only summary: portfolio exposure, signal quality per
segment, execution quality, explainable risk warnings and a strategy audit.

It is **advisory only**. `meta.boundary` is always `"advisory_only"` and every `meta.capabilities` flag is
`false`. The payload has no order, size, leverage or parameter fields and no account identifiers (enforced
server-side before every response). The app must never turn anything in it into a trade action, a pre-filled
order, or a strategy setting.

## 2. Architecture and token handling

```
Android app ──(Firebase ID token)──▶ Rupaiyya backend (Supabase Edge Function, proposed:
                                     "rupaiyya-vincent-advisory") ──(Vincent app token)──▶ Vincent
                                                                     GET /v1/rupaiyya/advisory
```

**Recommendation: the APK never contains the Vincent token.** The app calls a Rupaiyya backend endpoint that
verifies the user's Firebase session and holds the Vincent token as a server secret. Reasons:

1. **APKs are public.** Anything compiled in (strings, `BuildConfig`, native libs, obfuscated or not) is
   extractable with standard tools in minutes. One extracted token gives anyone the feed, forever, from anywhere.
2. **No rotation or revocation without a release.** A leaked embedded token stays valid until every installed
   copy is updated; a server secret is rotated in one place in minutes.
3. **No per-user control.** Vincent authenticates one machine caller. The proxy is where Rupaiyya decides *which
   users* may see the feed (signed in, feature flag, role) and where abuse is attributable.
4. **Vincent's lockout is per client IP.** Ten bad tokens per minute from one IP lock that IP out for a minute.
   Phones behind carrier-grade NAT share IPs; a single proxy with a correct token is not affected.
5. **The endpoint is deliberately machine-only.** It refuses any request carrying an `Origin` header (browsers,
   WebViews doing `fetch`) and any query string, and sends no CORS headers.
6. **Caching and cost.** One proxy can cache the response (it is identical for every user) and use ETags, so
   Vincent sees a handful of requests per 5 minutes regardless of the number of installs.

### Token provisioning (server-side only)

1. Generate a token on a trusted machine (>= 256 bits, base64url, 43–128 chars of `[A-Za-z0-9_-]`):
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`
2. Compute its hash: `printf %s "$TOKEN" | sha256sum` (hex, 64 chars).
3. Vincent server environment: `VINCENT_APP_TOKEN_SHA256=<hex hash>` (only the hash; the token is never stored by
   Vincent). It is independent of `VINCENT_API_KEY`: the chat API key does not open this endpoint and this token
   opens nothing else.
4. Rupaiyya backend: store the raw token as a Supabase Edge Function secret (e.g. `VINCENT_ADVISORY_TOKEN`) via
   the dashboard/CLI secret store. Never in the repo, the APK, logs, URLs, or Firebase Remote Config.
5. Rotation: Vincent currently accepts **one** hash at a time, so rotate by setting the new Supabase secret and the
   new Vincent hash back-to-back (a gap of seconds returns 401 → the proxy serves its cached copy). Dual-hash
   overlap is a known gap.

### Proxy requirements (for whoever builds the Edge Function)

* Accept only `GET` from the app; verify the Firebase ID token; reject query strings.
* Call Vincent with exactly: `Authorization: Bearer <secret>`, `Accept: application/json`,
  `X-Vincent-Contract: vincent.rupaiyya.advisory/v1`, and `If-None-Match: <stored ETag>` when it has one.
  **Do not send an `Origin` header** and do not forward the app's headers.
* Timeout 5 s, `redirect: "error"`, no retries on 4xx; on 429/503 honour `Retry-After` / back off.
* Pass Vincent's 200 body and `ETag`, `Cache-Control`, `X-Vincent-Stale` through unchanged (the body is already
  identifier-free). Translate Vincent 401/403/429 into `502 {"error":{"code":"vincent_unavailable",...}}` for the
  app: those mean the *server* is misconfigured, not the user. Pass Vincent 503/406 envelopes through.
* Never log the token or the `Authorization` header.

## 3. Endpoint

`GET https://<vincent-host>/v1/rupaiyya/advisory` (also `HEAD`; `OPTIONS` → 204 `Allow: GET, HEAD, OPTIONS`).

| Request header | Required | Value |
|---|---|---|
| `Authorization` | yes | `Bearer <token>` (proxy only) |
| `Accept` | no | `application/json` (or `application/vnd.vincent.rupaiyya.advisory.v1+json`) |
| `X-Vincent-Contract` | recommended | `vincent.rupaiyya.advisory/v1` (also accepted: `v1`, `1`, `1.x`) |
| `If-None-Match` | no | the `ETag` value exactly as received, e.g. `W/"c8f2…bb2c"` |

No query parameters (any query → 400). No request body. Write methods → 405.

| Response header | Meaning |
|---|---|
| `Content-Type` | `application/json; charset=utf-8` (UTF-8, non-ASCII characters are sent raw) |
| `ETag` | weak validator `W/"<meta.etag>"`; changes only when the content changes |
| `Cache-Control` | `private, max-age=300` when fresh; `private, max-age=0` when stale; `no-store` on errors |
| `Vary` | `Authorization, Accept, X-Vincent-Contract` |
| `X-Vincent-Contract` | `vincent.rupaiyya.advisory/v1` |
| `X-Vincent-Stale` | `0` fresh / `1` stale |
| `Retry-After` | seconds, on 429 |

### Example (proxy → Vincent)

```http
GET /v1/rupaiyya/advisory HTTP/1.1
Host: <vincent-host>
Authorization: Bearer <secret from Supabase secret store>
Accept: application/json
X-Vincent-Contract: vincent.rupaiyya.advisory/v1
If-None-Match: W/"c8f283f79b0a96e253af1cd084bcbb2c"
```

`304 Not Modified` (no body) when unchanged and fresh; otherwise `200`:

```json
{
  "meta": {
    "contract": "vincent.rupaiyya.advisory/v1",
    "generated_at_ms": 1796792459000, "as_of_ms": 1796792459000, "stale_after_ms": 1796793359000,
    "max_age_s": 300,
    "snapshot_sha256": "169f4b24415a6702e7bd85ebe3bdae02fde4ceeb5848ef400d5f46ac4376253a",
    "source_rows": {"plans": 296, "decisions": 0, "positions": 296, "events": 877, "outcomes": 232, "signals": 0},
    "boundary": "advisory_only",
    "capabilities": {"place_orders": false, "cancel_or_amend_orders": false, "approve_or_reject_plans": false,
                     "modify_strategy_or_parameters": false, "write_rupaiyya_storage": false, "network_access": false},
    "verification": {"figures": 1275, "agree": 1275, "defined": 1251, "disagree": 0},
    "etag": "c8f283f79b0a96e253af1cd084bcbb2c",
    "stale": false, "served_at_ms": 1796792519000, "age_ms": 60000
  },
  "portfolio": {"figures": [{"name": "open_positions", "value": "0", "unit": "units", "verified": true, "note": null},
                            {"name": "long_share_pct", "value": null, "unit": "%", "verified": true, "note": "no open positions"}],
                "blind_positions": 0, "overdue_positions": 0},
  "signal_quality": {"segments": [{"dimension": "symbol", "key": "APEUSDT", "trades": "13", "expectancy_r": "-0.8378",
                                   "win_rate_pct": "15.38", "profit_factor": "0.196", "verified": true, "sample_ok": false},
                                  {"dimension": "close_reason", "key": "tp2", "trades": "54", "expectancy_r": "0.7565",
                                   "win_rate_pct": "75.93", "profit_factor": "5.652", "verified": true, "sample_ok": true}],
                     "segments_omitted": 8, "sample_ok": true},
  "execution_quality": {"figures": [{"name": "fill_rate_pct", "value": "78.38", "unit": "%", "verified": true, "note": null}],
                        "counts": {"positions": 296, "entered": 232, "expired_unfilled": 64, "closed_verified": 232},
                        "defects": {"entry_beyond_stop": 64, "entry_beyond_tp1": 47, "exit_label_sign_mismatch": 24,
                                    "recorded_return_mismatch": 0}},
  "risk_warnings": [{"id": "PERFORMANCE-NEGATIVE-EXPECTANCY", "severity": "high", "category": "performance",
                     "title": "Performance Negative Expectancy",
                     "explanation": "Expectancy after costs is -0.3074 R over 232 trades (t = -3.864; significantly below zero).",
                     "what_to_review": "Refer to Rupaiyya's research workstream; Vincent does not change strategies.",
                     "evidence": [{"name": "portfolio.expectancy_r", "value": "-0.3074", "unit": "R", "verified": true}],
                     "affected": 0, "verified": true}],
  "strategy_audit": {"figures": [{"name": "portfolio.expectancy_r", "value": "-0.3074", "unit": "R", "verified": true, "note": null}],
                     "excluded_trades": 0}
}
```

(Abbreviated; the full real response is the golden file. `institutional_book` is an optional additive section,
absent today.)

## 4. Error codes

Every error body is `{"error": {"code": "<stable code>", "message": "<human text>"}}` with
`Cache-Control: no-store`. Codes are part of the contract; messages may change. Never show `message` verbatim as
the only UI; map the code.

| HTTP | `error.code` | Cause | App / proxy behaviour |
|---|---|---|---|
| 400 | `query_not_supported` | URL had a query string | Bug in caller; fix the URL |
| 400 | `invalid_contract_header` | malformed `X-Vincent-Contract` | Bug in caller |
| 401 | `unauthorized` | missing/wrong token (`WWW-Authenticate: Bearer`) | Proxy: alert operators; app sees `vincent_unavailable` |
| 403 | `browser_origin_not_allowed` | request carried `Origin` (browser/WebView) | Call from the proxy, not a WebView |
| 405 | `method_not_allowed` | POST/PUT/PATCH/DELETE/TRACE | Bug in caller (`Allow: GET, HEAD, OPTIONS`) |
| 406 | `unsupported_contract` | requested major ≠ 1 | App too new for this server: keep cached data, show "update pending" |
| 406 | `not_acceptable` | `Accept` excludes JSON | Bug in caller |
| 429 | `too_many_failed_attempts` | ≥ 10 bad tokens / 60 s from this IP | Wait `Retry-After`; fix the token |
| 429 | `rate_limited` | > 120 requests / 60 s from this IP | Wait `Retry-After`; cache harder |
| 500 | `internal_error` | unexpected server fault (no details exposed) | Back off; show cached copy |
| 503 | `not_configured` | server has no token hash configured | Show "temporarily unavailable" |
| 503 | `no_report_available` | no report file yet | Show "no review yet" empty state |
| 503 | `report_expired` | snapshot older than the expiry (default 72 h) | Show "review out of date" empty state; discard old cache |
| 503 | `report_corrupt` | report unreadable / not JSON | Show "temporarily unavailable" |
| 503 | `report_invalid` | report fails schema checks or is dated > 5 min in the future | Same |
| 503 | `report_too_large` / `payload_too_large` | size limits (16 MiB report / 256 KiB payload) | Same |
| 503 | `payload_invalid` | payload failed contract/advisory-only/identifier checks | Same |
| 502 | `vincent_unavailable` | (proxy-generated) Vincent 401/403/429/timeout | Same |

## 5. Freshness, caching and ETag rules

Server policy (age = server clock − `meta.as_of_ms`):

* **Fresh** (age ≤ 15 min, `meta.stale=false`): `max-age=300`, 304 on matching `If-None-Match`.
* **Stale** (15 min < age ≤ 72 h): still **200**, `meta.stale=true`, `X-Vincent-Stale: 1`, `max-age=0`, never
  304. Chosen over 503 because an audit of the last snapshot (and its risk warnings) stays meaningful for hours;
  hiding it would also hide the warnings. The app must make the staleness obvious.
* **Expired** (age > 72 h, configurable server-side 15 min – 30 days): **503 `report_expired`**.

App rules:

1. Compute age from `meta.age_ms` (server clock) — never from the phone's clock against `as_of_ms`. For a cached
   copy, displayed age = `meta.age_ms` + (`SystemClock.elapsedRealtime()` now − at receipt); after a reboot fall
   back to wall-clock difference and label it approximate.
2. Show "As of <local time of `as_of_ms`> (<age> ago)" on every screen of the feed.
3. `meta.stale == true` → amber banner: *"This review is out of date. It describes Rupaiyya's paper trades as of
   <time>; newer activity is not included."* Also treat a cached copy whose computed age exceeds 15 min as stale.
4. Do not refetch within `max-age` unless the user pulls to refresh; when stale, refetch at most once per minute.
5. Store the `ETag` exactly as received and send it back in `If-None-Match`; on 304 keep the cached body and
   update only "last checked".
6. On 429 honour `Retry-After`; on 5xx back off exponentially (30 s, 1, 2, 4 … up to 15 min).
7. Discard any cached copy older than 72 h (matches the server's expiry).

## 6. Offline behaviour

* Persist the last 200 body, its `ETag` and receipt times in app-private storage (it has no identifiers, but it
  is still private business data: no external storage, exclude from cloud backup if policy requires).
* Offline: render the cached copy with a grey banner *"Offline — showing Vincent's review as of <time>."* plus the
  stale banner if applicable. Never present a cached copy as current.
* No cache and offline/unavailable: empty state *"Vincent's review isn't available right now."* — no spinner loop.

## 7. Rendering guidance (field by field)

General rules:

* **Values are display strings.** Render `value` verbatim with its `unit`; do not parse to `Double` and reformat
  (that reintroduces rounding). If you must sort, parse with `BigDecimal` and fall back to the string on failure.
* `value == null` means *undefined* (e.g. no open positions) → show "—" and the `note` if present. Never show 0.
* Units: `R` = multiples of the planned risk per trade ("−0.31 R"); `bps` basis points; `%`; `min`; `ms`
  (show as seconds/minutes for humans); `units` = position count; `""` = plain number.
* Unknown keys, figure names, categories or warning ids must not crash or hide the screen.

**`meta`** — footer/details sheet: "Checked by Vincent: <agree>/<figures> figures independently verified"
(`verification`); `source_rows.positions` "positions reviewed"; `snapshot_sha256` (first 12 chars) as a
"snapshot id" in a details view only. If `verification.disagree > 0`, show a red notice *"Some figures could not be
verified; treat this review with caution."* Ignore `capabilities` in the UI except to assert they are all false
(if any is true, refuse to render — it is a server bug).

**`portfolio`** — exposure card: `open_positions`, `net_units`, `long_share_pct`, `max_symbol_share_pct`,
`total_risk_to_stop_r`. `blind_positions > 0` (open positions with no fresh price) and `overdue_positions > 0`
(past expiry) are shown as warning chips.

**`signal_quality.segments`** — table grouped by `dimension` (Side, Exit reason, Symbol). Symbols are sorted by
trade count and truncated; show "+<segments_omitted> more" when > 0. `sample_ok == false` (< 30 trades) → grey the
row and label *"small sample"*; never highlight a small-sample segment as good or bad. `profit_factor` may be
null (no losing trades) → "—".

**`execution_quality`** — figures card plus `counts` (positions / entered / expired unfilled) and `defects`
(fills at/through stop, fills at/through TP1, exit-label sign mismatches, recorded-return mismatches); any
non-zero defect gets a warning style and links to the related risk warning.

**`risk_warnings`** (already sorted by severity, then id) — one card each:

* Header: severity chip + `title`; body: `explanation`; "What to review": `what_to_review`; collapsible
  "Evidence" list of `evidence[]` (name, value + unit, verified tick); "Affects <affected> positions" when > 0.
* Severity colours (always with an icon and the text label, never colour alone):

  | severity | colour (light theme) | icon |
  |---|---|---|
  | `critical` | red `#B3261E` | error |
  | `high` | deep orange `#E65100` | warning |
  | `medium` | amber `#F9A825` (dark text) | warning outline |
  | `low` | blue-grey `#546E7A` | info |
  | `info` / unknown | grey `#757575` | info outline |

* **Verified badge**: `verified == true` → small "Verified" badge with a tick, tooltip *"Two independent
  calculations agree."* `verified == false` → no badge; card muted and labelled *"Not verified — shown for
  information only"*. Figures and evidence carry their own `verified` flag: show a small tick only when true.
* No buttons that act on a warning (no "fix", "close position", "apply"). At most "Share" / "Copy text".

**`strategy_audit`** — performance card (expectancy, total R, win rate, profit factor, max drawdown, Sharpe /
Sortino per trade, VaR/ES 95 %, t-stat) and `excluded_trades`. Label the card *"Paper-trading results"*.

**Disclaimer (show on the feed's main screen, not only in settings):**

> Advisory only. Vincent reviews Rupaiyya's paper-trading records and cannot place, change or cancel trades or
> strategies. All figures come from simulated (paper) trades, not real money, and are not investment advice.

## 8. Kotlin models (kotlinx.serialization)

```kotlin
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

val AdvisoryJson = Json { ignoreUnknownKeys = true; coerceInputValues = true; isLenient = false }

@Serializable
data class AdvisoryV1(
    val meta: Meta,
    val portfolio: Portfolio,
    @SerialName("signal_quality") val signalQuality: SignalQuality,
    @SerialName("execution_quality") val executionQuality: ExecutionQuality,
    @SerialName("risk_warnings") val riskWarnings: List<RiskWarning>,
    @SerialName("strategy_audit") val strategyAudit: StrategyAudit,
    @SerialName("institutional_book") val institutionalBook: InstitutionalBook? = null,
)

@Serializable
data class Meta(
    val contract: String,
    @SerialName("generated_at_ms") val generatedAtMs: Long,
    @SerialName("as_of_ms") val asOfMs: Long,
    @SerialName("stale_after_ms") val staleAfterMs: Long,
    @SerialName("max_age_s") val maxAgeS: Int,
    @SerialName("snapshot_sha256") val snapshotSha256: String,
    @SerialName("source_rows") val sourceRows: Map<String, Long> = emptyMap(),
    val boundary: String,
    val capabilities: Map<String, Boolean>,
    val verification: Verification,
    val etag: String,
    val stale: Boolean = true,                         // conservative default if absent
    @SerialName("served_at_ms") val servedAtMs: Long? = null,
    @SerialName("age_ms") val ageMs: Long? = null,
) {
    val isAdvisoryOnly: Boolean get() = boundary == "advisory_only" && capabilities.values.none { it }
}

@Serializable
data class Verification(val figures: Int, val agree: Int, val defined: Int, val disagree: Int)

@Serializable
data class Figure(val name: String, val value: String? = null, val unit: String = "",
                  val verified: Boolean = false, val note: String? = null)

@Serializable
data class Portfolio(
    val figures: List<Figure>,
    @SerialName("blind_positions") val blindPositions: Int,
    @SerialName("overdue_positions") val overduePositions: Int,
)

@Serializable
data class Segment(
    val dimension: String,                             // "symbol" | "side" | "close_reason"
    val key: String,
    val trades: String? = null,
    @SerialName("expectancy_r") val expectancyR: String? = null,
    @SerialName("win_rate_pct") val winRatePct: String? = null,
    @SerialName("profit_factor") val profitFactor: String? = null,
    val verified: Boolean = false,
    @SerialName("sample_ok") val sampleOk: Boolean = false,
)

@Serializable
data class SignalQuality(
    val segments: List<Segment>,
    @SerialName("segments_omitted") val segmentsOmitted: Int = 0,
    @SerialName("sample_ok") val sampleOk: Boolean = false,
)

@Serializable
data class Defects(
    @SerialName("entry_beyond_stop") val entryBeyondStop: Int,
    @SerialName("entry_beyond_tp1") val entryBeyondTp1: Int,
    @SerialName("exit_label_sign_mismatch") val exitLabelSignMismatch: Int,
    @SerialName("recorded_return_mismatch") val recordedReturnMismatch: Int,
)

@Serializable
data class ExecutionQuality(val figures: List<Figure>, val counts: Map<String, Long>, val defects: Defects)

@Serializable
data class Evidence(val name: String, val value: String? = null, val unit: String = "", val verified: Boolean = false)

@Serializable
data class RiskWarning(
    val id: String,
    val severity: String,                              // map with Severity.from(); unknown -> INFO
    val category: String,
    val title: String,
    val explanation: String,
    @SerialName("what_to_review") val whatToReview: String,
    val evidence: List<Evidence> = emptyList(),
    val affected: Int = 0,
    val verified: Boolean = false,
)

enum class Severity { CRITICAL, HIGH, MEDIUM, LOW, INFO;
    companion object { fun from(s: String) = entries.firstOrNull { it.name.equals(s, ignoreCase = true) } ?: INFO }
}

@Serializable
data class StrategyAudit(val figures: List<Figure>, @SerialName("excluded_trades") val excludedTrades: Int)

@Serializable
data class InstitutionalIssue(val code: String, val severity: String, val explanation: String)

@Serializable
data class InstitutionalBook(
    val revision: Long,
    @SerialName("as_of_ms") val asOfMs: Long? = null,
    @SerialName("age_ms") val ageMs: Long,
    val positions: Int,
    val equity: String,                                // display string; render verbatim
    val issues: List<InstitutionalIssue> = emptyList(),
    val verified: Boolean = false,
)

@Serializable
data class ApiError(val error: ErrorBody) {
    @Serializable data class ErrorBody(val code: String, val message: String = "")
}
```

After decoding, the app must check `meta.contract.startsWith("vincent.rupaiyya.advisory/v1")` and
`meta.isAdvisoryOnly`; if either fails, discard the body and show the unavailable state.

## 9. Versioning policy

* `vincent.rupaiyya.advisory/v1` changes **additively only**: new optional fields/sections (e.g. `segments_omitted`,
  `served_at_ms`, `institutional_book`), new warning ids and categories, new figure names. Clients must ignore
  unknown fields (`ignoreUnknownKeys = true`) and render unknown categories/severities neutrally.
* Anything else (renaming/removing a field, changing a type, changing meaning, numbers instead of display
  strings) is a new major, `v2`. A client asks for a major with `X-Vincent-Contract` (or the vendor `Accept` type);
  a server that cannot serve it answers **406 `unsupported_contract`**, so an app ahead of the server keeps its
  cache instead of mis-parsing.
* Proposed (not yet agreed): when a v2 ships, v1 stays served for at least 90 days and the app's minimum version
  is raised before v1 is removed.
* The schema file and golden example are regenerated in the same change as any contract change, and the server
  refuses (503 `payload_invalid`) to serve a body that does not validate against its own schema.

## 10. Acceptance checklist (Android + proxy)

- [ ] No Vincent token, hash or Vincent host credential anywhere in the APK, resources, `BuildConfig`, Remote Config or logs (verify by decompiling a release build and grepping).
- [ ] The app calls only the Rupaiyya proxy, with the user's Firebase ID token; the proxy rejects unauthenticated users.
- [ ] Proxy sends `Authorization`, `Accept`, `X-Vincent-Contract: vincent.rupaiyya.advisory/v1`, `If-None-Match`; no `Origin`, no query string; 5 s timeout; token never logged.
- [ ] Golden file `advisory_v1_real_20261209.json` decodes with the Kotlin models above without error, and a copy with an extra unknown field at every level still decodes.
- [ ] Every value is rendered verbatim with its unit; `null` renders as "—" with the `note`.
- [ ] Severity chips use colour + icon + text; unknown severity renders as info.
- [ ] Verified badge appears only when `verified == true`; unverified warnings are muted and labelled.
- [ ] Disclaimer is visible on the main feed screen; no action buttons on warnings.
- [ ] "As of …" and age are shown from `meta.age_ms`; stale banner appears when `meta.stale` or cached age > 15 min.
- [ ] ETag round-trip works: second load within 5 min sends `If-None-Match` and handles 304 by reusing the cache.
- [ ] Error envelope is parsed for every non-2xx and mapped by `error.code` (table in §4); unknown codes → generic unavailable state.
- [ ] 406 `unsupported_contract` keeps the cached copy and shows an "update pending" message.
- [ ] 429 honours `Retry-After`; 5xx backs off exponentially; no tight retry loops.
- [ ] Offline: cached copy with offline banner; no cache → empty state; caches older than 72 h are discarded.
- [ ] Body is rejected if `meta.boundary != "advisory_only"` or any capability is true.
- [ ] Accessibility: severity is announced by TalkBack ("High severity warning: …"); contrast meets WCAG AA.
- [ ] Nothing in this feed is labelled as live trading, real money or a recommendation to trade.
