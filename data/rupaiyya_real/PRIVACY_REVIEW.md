# Privacy review: `paper_export_20261209.txt`

Reviewed 2026-12-09, offline, read-only. Every number below was computed from the committed file (296 rows, md5
`9e3e07260727ba9f9f2262a2d4b058f3`) and from `vincent/quant/supervision/ingest.py`. The file was not changed, and
no git history was rewritten. These are findings and recommendations only.

The file has been in git history since commit `0ff64c2`, which is on `origin/dev/quant-intelligence`. Any change
made now affects future exports only, not the copy that has already been pushed. I could not check whether the
GitHub repository is private or public, because this review had no network access.

## What the file contains

| field group | content | identifying? |
|---|---|---|
| `signal_id` | `composite_shadow_v1_<decision-cycle unix time>_<coin>` | No. It names the strategy and its hourly cadence. |
| symbol, side, plan levels, fills, exits, costs, R | market data and paper-trading results | No. These are public market prices for a paper (simulated) account. |
| `user` (column 11) | the 12-hex-character pseudonym `left(sha256('vincent-anon\|' \|\| firebase_uid), 12)` | **Pseudonymous.** See finding 1. |
| `created_ms`, `expires_ms`, `expired_ms` | server-side plan timestamps | No. They come from the server schedule. |
| `armed_ms` | when the user approved the plan, with millisecond precision (295 of 296 values carry milliseconds) | **Behavioural.** See finding 2. |
| `entry_ms`, `tp1_ms`, `term_ms`, `closed_ms` | simulator timestamps, rounded to whole seconds | No. |

No emails, names, phone numbers, IP addresses, device identifiers, raw Firebase UIDs, venue/account ids or balances
appear. The tests check for these patterns (`tests/test_quant_real_items_audit.py`). The export SQL exports venues as
a count only. There is exactly one distinct user pseudonym. It appears only in this export file. The derived
datasets (`data/quant/real_v1`, `data/quant/real_v2`) and their audit files do not carry it: the audit records
only the count of pseudonyms.

## Findings

1. **The user hash is a stable, linkable pseudonym, not anonymisation (medium).** The salt `vincent-anon|` is a
   public constant in the repository, and there is no secret key. The same account therefore maps to the same
   12-character value in every export, and anyone who has the Firebase UID (the owner, Rupaiyya's Firebase or
   Supabase admins, or anyone with database access) can confirm a match. Recovering a random 28-character Firebase
   UID from the hash alone is not feasible. With 48 bits, accidental collisions are negligible at this scale. With
   a single user in the export, the pseudonym effectively *is* the owner's account.
2. **Approval timestamps form a behavioural and timezone fingerprint (low to medium).** `armed_ms` has millisecond
   precision.
   - The 296 approvals fall into 62 bursts, using a gap of more than 5 s between bursts. The median spacing inside
     a burst is 0.547 s, which suggests an "approve all" action or automation.
   - Approvals occur in UTC hours 0-11, 13-14 and 17-19. The longest pause is 5.65 h, from 2026-12-05 19:19 to
     2026-12-06 00:57 UTC. That is consistent with a sleep window in IST (UTC+5:30).
   - The approval delay after publication is 0.15-54.59 min (median 12.02).

   Together these reveal when and how the owner uses the app. That is not sensitive for a paper account, but it is
   personal behavioural data once the owner is known.
3. **An infrastructure identifier is committed (low).** The Supabase project ref `tzdttlynhakorlvremwt` appears in
   `paper_export_20261209.manifest.json` and in `HANDOFF.md`. It is not a credential, because no key or password
   is committed. However, it names the production project and combines with the public anon key that a client app
   ships. Its exposure matters if row-level security is ever weak.
4. **Data minimisation is otherwise good (info).** The hashing is done in the database, so the raw UID never left
   Supabase. The query is pinned by `query_sha256`, with md5 and row count in the manifest. Venues are exported as
   a count only. Execution timestamps are rounded to seconds.

## Recommendations (no history rewrite)

1. **Pseudonym.** For future exports, use a keyed hash: `hmac(secret, uid)` with the secret kept in Supabase
   Vault or with the operator, never in the repository. Alternatively, drop the `user` column entirely while the
   data is single-user, and export a per-export ordinal (`u1`) instead. The current hash cannot be "un-published";
   rotating to a keyed hash prevents linking future exports to this one.
2. **Timestamps.** Export `armed_ms` rounded to the minute, or export only `approval_delay_ms` rounded to 1 s. That
   keeps every quantity the supervision and training code uses (delay, drift, fill timing) and removes the
   sub-second burst pattern. Seconds-level server and simulator timestamps are fine as they are.
3. **Project ref.** Leave it out of future committed manifests (write `supabase:rupaiyya`), and keep it only where
   operators need it. Rotating the ref is not needed. Keeping RLS strict and the service-role key out of all
   repositories is what matters.
4. **Repository visibility.** Keep `ahmednabeelshah/vincent-ai` private while it holds real-account exports. If it
   ever becomes public, treat the committed export as published. Rewriting history is the owner's decision and has
   not been done here.
5. **Process.** Re-run `tests/test_quant_real_items_audit.py::test_privacy_*` on every new export. The tests check
   for a single pseudonym column, no emails or IPs, and no pseudonym in the derived datasets.
