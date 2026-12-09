# Rupaiyya corrective-action handoff (from Vincent's independent audit)

**For:** the Rupaiyya development agent. **From:** Vincent (advisory-only auditor). **Prepared:** 2026-12-09.

Vincent did **not** modify Rupaiyya, Supabase or rupaiyya-mcp. Every finding below comes from one of two sources:

* read-only `SELECT` queries on Supabase project `tzdttlynhakorlvremwt`, run on 2026-12-09 between 05:00 and 06:00 UTC;
* static reading of Rupaiyya source at commit **`5cf084a`** (main). The paper simulator is unchanged from `c896a58`.

No Rupaiyya code was executed, no backtest was re-run and nothing was deployed. Line numbers refer to `5cf084a`.

Vincent re-checks each item after Rupaiyya's fix lands, using its own code (see "How Vincent re-verifies" at the end).

## Contents

* **Part A:** 14 defects in the simulator, the data and the operations (D1–D14).
* **Part B:** the 23 confirmed research findings (R1–R23), with the 6 rejected or downgraded findings listed separately.

Severity scale: **high** means the numbers are wrong or misleading enough to change a go/no-go decision; **medium** means material bias; **low** means minor; **info** means context only.

## Priority order (implement top to bottom)

| # | ID | Title | Sev | Where |
|---|----|-------|-----|-------|
| 1 | D1 | Entry fills outside the plan (through stop / through TP1) | high | `paper_trade_simulator.py::advance` L120–130 |
| 2 | D2 | Exit labels classified against plan levels, not the fill | high | `paper_trade_simulator.py::exit_event` L93–101, `advance` L139 |
| 3 | R11 | Screening gate that can never pass (`markets >= 10` with 3 markets) | high | `databricks/independent_archive_research.py::development_pass` L212–214 |
| 4 | R6–R13 | Multiple-testing bias (uncorrected grids, best-of selection) | high/med | see Part B |
| 5 | D3 | Plans priced at a stale decision reference price | high | plan publisher (not in repo), `composite_paper_scanner.py::publish_app_paper_feed` L125–137 |
| 6 | D4 | Missing decision lineage (1,005/1,088 plans untraceable) | high | `supabase/migrations/20261204213000_rupaiyya_paper_lifecycle.sql` L3–17 |
| 7 | D5 | Approval delay unbounded, so arming happens on stale plans | medium | `rupaiyya_decide_paper_plan` (same migration L58+) |
| 8 | D11 | Institutional book stale (90 min old with a 5-min schedule) | high | `institutional_paper_worker.py::tick`, `.github/workflows/institutional-paper.yml` |
| 9 | D6 | Trading costs are 35% of risk per trade and decide the sign of results | high | `scanner_5m.py::DEFAULT_PARAMS` L36–45, `paper_trade_simulator.py` L11–12 |
| 10 | D7 | Funding omitted and cost models inconsistent across tracks | medium | `composite_paper_scanner.py::label` L90–106 and others |
| 11 | D8 | Signals resolved before the user could act are scored | high | legacy signal producer (not in repo) and its aggregators |
| 12 | D9 | `actual_outcome_r` is a copy of `shadow_outcome_r` | high | `scanner_5m.py::manage_open_signals` L216–217 |
| 13 | D10 | Stop exits lose more than 1R (42/42; mean −1.3752) | medium | legacy producer; `scanner_1h.py::advance` L244–245 |
| 14 | D12 | Directional shadow decisions without outcomes | medium | OKX 5m shadow pipeline |
| 15 | D13 | Two composite outcome stores that disagree | medium | `composite_paper_scanner.py` (`paper_composite_outcomes` vs `..._outcome_batches`) |
| 16 | D14 | Constant 60/60/120 bps level geometry | info | `scanner_5m.py::DEFAULT_PARAMS` L41–43 |
| 17 | R1–R5, R14–R23 | Remaining research findings | med/low | Part B |

---

# Part A: simulator, data and operations defects

## D1: Entry fills outside the plan (high)

**Location:** `paper_trade_simulator.py`, function `advance(store, position, plan, events, quote, now_ms)`, lines 120–130. This is the `position["state"] == "armed"` branch.

**Evidence:** 296 positions, 232 entered.

* **64/232** fills sit at or through the planned stop: `side·(fill − sl) ≤ 0`.
* **47/232** fills sit at or through TP1 while the stop is intact.
* Expectancy is **−0.43 R** for out-of-plan fills vs **−0.20 R** inside the plan.
* Median approval delay is **13.6 min** for out-of-plan fills vs **6.7 min** inside.
* All 232 stored outcomes reproduce exactly with Vincent's re-implementation of the simulator. So the defect is in the simulator's logic, not in how the results were recorded.

**Root cause:** On the first fresh quote newer than `armed`, the code records `entry` at `quote["price"]`, with `fill_assumption="FIRST_FRESH_OBSERVED_QUOTE"`. It never compares that price with `plan["sl"]`, `plan["tp1"]` or `plan["entry"]`. If the market moved past a level between plan creation and arming, the position opens already stopped out, or with its reward already gone.

**Proposed correction:** Before recording `entry`, compute `side = ±1` and apply these rules:

* If `side*(price - sl) <= 0`, record a terminal non-fill event, e.g. `entry_rejected` with `reason="price_through_stop"`, and move the position to `expired` (or a new `rejected` state). Charge no cost.
* If `side*(price - tp1) >= 0`, reject with `reason="price_through_tp1"`.
* Optionally cap entry slippage: reject if `abs(price/plan.entry - 1) > MAX_ENTRY_SLIPPAGE`, a new constant (suggested: 20% of the stop distance, i.e. 12 bps on 60 bps stops).
* Persist `plan_entry`, `fill`, `slippage_bps` and the reject reason in `details`, so the audit trail stays complete.

The `rupaiyya_record_paper_event` RPC must accept the new event key. The event ordering and state machine in the lifecycle migration need the matching state.

**Regression tests** (`tests/test_paper_trade_simulator.py`):

```python
plan = {"side":"LONG","entry":100,"sl":99.4,"tp1":100.6,"tp2":101.2,"expires_at":timestamp(500_000)}
armed = {"armed":{"event_at":timestamp(100_000),"details":{}}}
for px, why in ((99.4,"price_through_stop"), (99.0,"price_through_stop"), (100.6,"price_through_tp1"), (101.0,"price_through_tp1")):
    store = Recorder()
    assert advance(store, {"state":"armed",...}, plan, armed, {"price":px,"received_at":101_000,"venues":["A","B","C"]}, 101_000) in ("rejected","expired")
    assert store.calls[-1][1] != "entry" and store.calls[-1][3]["reason"] == why
# mirror for SHORT; inside-plan fill (100.05) still enters
```

**Acceptance criteria:**

1. The tests above pass for LONG and SHORT.
2. On a fresh live window of at least 50 fills, Vincent's `EXE-FILL-BEYOND-STOP` and `EXE-FILL-BEYOND-TP1` rules (`vincent/quant/audit_rules.py`) report **0**.
3. Rejections are visible as their own state and are counted, not silently dropped.

## D2: Exit labels contradict P&L (high)

**Location:**

* `paper_trade_simulator.py::exit_event(plan, price, has_tp1)`, lines 93–101;
* the call in `advance`, line 139;
* `returns(...)`, lines 104–115.

**Evidence:** **24/232** closed positions have a label whose sign contradicts their realised R: `sl` with R > 0, or `tp2` with R < 0.

**Root cause:** `exit_event` classifies the quote against the **plan** levels only. After an out-of-plan fill (D1), the very next quote is labelled `sl`, because the price is "beyond the stop" relative to the plan. The R value, however, is computed from the **actual fill**. Labels and P&L therefore measure different things.

A secondary cause: when a gap carries the price through a level, the exit is booked at the quote, not the level. That is correct for P&L but leaves the label ambiguous.

**Proposed correction:**

* Fix D1 first; that removes most cases.
* Make the outcome record self-consistent:
  * store `close_reason` (the level that triggered);
  * add `exit_vs_level_bps` and `fill_relative_r_sign`;
  * add an assertion before writing: `close_reason=='sl'` implies `realized_r <= 0` unless `details["gap_through"]` is set; `close_reason=='tp2'` implies `realized_r >= 0`.
* If an assertion would fail, record `close_reason="sl_after_out_of_plan_fill"`, or reject the position under D1.

**Regression tests:**

* A LONG with fill 99.2 (below the 99.4 stop) followed by a quote at 99.3 must either be rejected at entry (D1) or close with a label that is not plain `sl` with R > 0.
* A property test: for random fills inside the plan and random paths, `sign(R)` agrees with the label for `sl` and `tp2`.

**Acceptance criteria:** `EXE-LABEL-SIGN` reports 0 on new live data, and the property test passes for 10,000 random paths.

## D3: Plans priced at a stale decision reference (high)

**Location:** the code that **inserts** `rupaiyya_paper_plans` rows. It is **not present in Rupaiyya main at `5cf084a`**:

* the table only grants `insert` to `service_role` (migration `20261204213000_rupaiyya_paper_lifecycle.sql` L53);
* no file in the repo inserts into it.

Please locate the publisher, whether a deployed function, a Modal service or app code. The candidate feed it consumes comes from `composite_paper_scanner.py::publish_app_paper_feed`, L125–137:

* `reference_price` = median close of the decision bar;
* `decision_at = latest + HOUR`;
* `expires_at = latest + 2*HOUR`.

**Evidence:** the 83 plans that can be traced to a composite decision were all created a median of **1,946 s (~32 min)** after `decision_at`. In **83/83** of them, `plan.entry` equals the decision's `reference_price` exactly. The plan is therefore priced at a value that is 30–90 minutes old by the time it can be armed.

**Root cause:** the plan copies the decision's reference price instead of re-pricing at creation. Levels are fixed offsets from that stale price.

**Proposed correction:**

* At plan creation, fetch a fresh multi-venue quote. The age guard already exists as `MAX_QUOTE_AGE_MS=120_000` in the simulator.
* Set `entry` to that quote and derive levels from it.
* Store both `decision_reference_price` and `plan_reference_price`.
* Refuse to publish if `now - decision_at > MAX_PLAN_LAG` (suggested: 300 s), or if the fresh quote has moved more than X·stop distance from the reference.

**Regression test:** given a decision with reference 100 and a fresh quote of 100.5, the published plan has `entry == 100.5` and `decision_reference_price == 100`. A decision older than `MAX_PLAN_LAG` is not published.

**Acceptance criteria:** Vincent's `LIN-STALE-REFERENCE-PRICE` rule reports 0 on new plans, and the plan-creation lag has p95 ≤ 300 s.

## D4: Missing decision lineage (high)

**Location:** `supabase/migrations/20261204213000_rupaiyya_paper_lifecycle.sql`, L3–17. The `rupaiyya_paper_plans` table has no `decision_id` column and no reference to the composite decision document. The plan publisher (D3) is the writer.

**Evidence:**

* **1,005 / 1,088** plans have no source decision document in `rupaiyya_documents`, collection `paper_composite_decisions`. Only 83 can be traced, by matching `signal_id` to a decision id.
* 7,128 composite decisions exist; only 83 became plans.

**Root cause:** lineage is implicit, an id naming convention `composite_shadow_v1_<bar>_<COIN>`. Decision documents are not retained, or are written to a different id, for most plans.

**Proposed correction:**

* Add `decision_id text not null` and `decision_sha256 text not null` to `rupaiyya_paper_plans`. Use a new migration; do not edit applied ones.
* Set `decision_sha256` to the hash of the canonical decision JSON.
* Have the publisher write the decision document **before** the plan, in the same transaction or with a check.
* Add a nightly reconciliation that fails loudly if any plan's `decision_id` is missing from the decision store.

**Regression test:** inserting a plan with an unknown `decision_id` fails. The reconciliation job returns a non-zero exit code when a decision document is deleted.

**Acceptance criteria:** `LIN-MISSING-DECISION` reports 0 for every plan created after the migration.

## D5: Approval delay unbounded (medium)

**Location:** `rupaiyya_decide_paper_plan(p_signal_id, p_firebase_uid, p_decision)`. It is defined in `20261204213000_rupaiyya_paper_lifecycle.sql` L58+ and later replaced in `20261205200000_rupaiyya_paper_slot_cap.sql`. It only checks `expires_at`. The Android approve path goes through `supabase/functions/rupaiyya-paper-decisions/index.ts` L70–87.

**Evidence:** out-of-plan fills follow approvals made a median of 13.6 min after plan creation, vs 6.7 min for in-plan fills (x2.02). Their expectancy is −0.43 R vs −0.20 R.

**Root cause:** a plan can be approved at any time before expiry. Nothing checks whether price is still inside the plan when the user approves.

**Proposed correction:**

* At approval, either reject when `now - created_at > MAX_APPROVAL_AGE` (suggested: 10 min), or re-validate against a fresh quote. Reject with a new error code (e.g. `409 plan_stale`) that the app can show.
* D1 remains the final guard at fill time.

**Regression test:** approval at `created_at + MAX_APPROVAL_AGE + 1s` returns `plan_stale`; approval inside the window succeeds.

**Acceptance criteria:** `EXE-DELAY-DEGRADES` no longer fires (delay ratio < 1.5), and no fill is out of plan.

## D6: Trading costs decide the sign of results (high)

**Location:**

* `paper_trade_simulator.py` L11–12: `ENTRY_COST=0.00045` and `EXIT_COST=0.00165`, i.e. 21 bps round trip;
* the plan geometry 60/60/120 bps, which matches `scanner_5m.py::DEFAULT_PARAMS` L41–43 (`sl_pct=tp1_pct=0.006`, `tp2_pct=0.012`).

**Evidence:**

* Paper ledger: **gross +9.83 R vs costs 81.14 R** over 232 trades, net −71.32 R.
* 21 bps on a 60 bps stop is **0.35 R per round trip**.
* Expectancy is −0.3074 R (t = −3.86).
* The composite counterfactual batches show the same picture: mean gross long +0.05% to +0.06% per horizon, but net −0.15% to −0.16% after 0.17–0.26% costs.

**Root cause:** the cost model itself is not unrealistically low; it is roughly realistic for taker fills. The defect is that the strategy geometry makes realistic costs a third of the risk unit, while research screens rank strategies on cheaper or differently charged costs (see D7, R4, R5).

**Proposed correction:**

* Make cost-to-risk an explicit gate: publish no plan whose `round_trip_cost / stop_distance > 0.15`.
* Widen stops, or use volatility-scaled stops (D14).
* Report gross and cost R separately in every outcome and committee report.

**Regression test:** a 60 bps stop with 21 bps costs is rejected by the gate; a 150 bps stop passes.

**Acceptance criteria:** every new plan has a stored `cost_to_risk` ≤ 0.15, and committee reports show gross, cost and net R.

## D7: Funding omitted and cost models inconsistent across tracks (medium)

**Location:**

* `composite_paper_scanner.py::label`, L90–106: `"funding_included": False`, `cost = ENTRY_COST + EXIT_COST*exit/entry`;
* `okx_taker_flow_probe.py` L78: `funding_included: False`, fixed `COST`;
* research scripts R4 and R5.

**Evidence:**

* 63,527 batch counterfactual rows: **0** include funding, with 12 h and 24 h holds.
* OKX shadow: net = gross − 0.0021 in 616/616 outcomes.
* Research uses 20 bps per side (`scalp_5m_calibration.py`) and 42 bps per trade (`validate_intraday_backtests.py`). Paper uses 4.5 + 16.5 bps.
* The institutional book (`institutional_paper.py`) is the only track that does settle funding.

**Root cause:** there is no shared cost and funding module; each track hard-codes its own constants.

**Proposed correction:**

* Create a single `costs.py`, used by every track, with taker and maker fees per venue, slippage and historical funding settlement. `institutional_paper.py` already settles funding through `/fapi/v1/fundingRate`.
* Stamp `cost_model_version` on every outcome.

**Regression test:** the same trade replayed through the paper, composite and research paths yields identical net return under the same `cost_model_version`. A trade held across a funding stamp has a non-zero funding term.

**Acceptance criteria:** Vincent's `CST-NO-FUNDING` rule reports 0 for holds of 1 h or more, and all tracks report the same `cost_model_version`.

## D8: Signals resolved before the user could act are scored (high)

**Location:** the producer of the legacy `signals` collection. Setups include `S01_IND_RSI_ADX_*`, `S03_BRK_2WAY_*`, `S08_SMC_BOS_*` and `S30_MACD_DIVERGENCE_*`. **This producer is not in Rupaiyya main at `5cf084a`**: `scanner_1h.py::SETUPS` holds different ids. Statuses `*_BEFORE_ACTION` / `DISCONTINUED` are set there. The fix also applies to every aggregator that reads `actual_outcome_r` (`signal_store.py` L126 and the weekly committee).

**Evidence:** 206 signals (28 Nov – 1 Dec), 203 closed. **155** are DISCONTINUED yet carry R:

| reason | n | sum R |
|---|---|---|
| SL_HIT_BEFORE_ACTION | 95 | −129.76 |
| TP2_HIT_BEFORE_ACTION | 51 | +144.42 |
| TP1_HIT_BEFORE_ACTION | 5 | +5.556 |
| ENTRY_WINDOW_CLOSED | 4 | +1.478 |

* All closed signals: mean −0.1125 R (sd 1.8776).
* The **48 actionable** closed signals: sum −44.53 R, mean about **−0.93 R**.

**Root cause:** outcomes are computed for every published signal, including ones that resolved before anyone could act, and are pooled with actionable ones.

**Proposed correction:**

* Add `actionable: bool` and `resolved_before_action: bool` fields.
* Exclude non-actionable signals from every performance aggregate. Report them separately as a publication-latency metric.

**Regression test:** a signal with status `TP2_HIT_BEFORE_ACTION` contributes 0 to the aggregate's `n` and to the mean.

**Acceptance criteria:** Vincent's `SIG-SCORED-BEFORE-ACTION` rule reports 0, and the committee shows the actionable-only mean.

## D9: "Actual" outcome is a copy of the shadow outcome (high)

**Location:** `scanner_5m.py::manage_open_signals`, L216–217. It writes `"actual_outcome_r": realized_r, "shadow_outcome_r": realized_r` from the same variable. The legacy producer (D8) shows the same pattern: `actual == shadow` in **206/206** documents.

**Root cause:** there is no independent realised-fill source. The field name implies a user-realised result that does not exist.

**Proposed correction:**

* Write `actual_outcome_r = null` until a real or paper fill is linked to the signal (the `user_trades` / `rupaiyya_paper_outcomes` join).
* Rename the shadow series to make clear it is model-only.

**Regression test:** `manage_open_signals` with no user fill writes `actual_outcome_r is None`.

**Acceptance criteria:** Vincent's `SIG-ACTUAL-COPIES-SHADOW` rule does not fire.

## D10: Stop exits lose more than 1R (medium)

**Location:** the legacy producer (D8). In current code, the analogous logic is `scanner_1h.py::advance`, L244–245, which books a gap-through stop at `min(stop, open)`. That is correct, but it produces values below −1R without labelling them.

**Evidence:**

* Legacy signals: **42/42** `SL_HIT` outcomes are below −1R, mean **−1.3752 R**.
* Paper ledger: mean stop gap 78.8 bps beyond the stop; 15/93 stop exits below −1.25 R after costs.

**Root cause:** not separable from the stored data. It is either a systematic gap fill at the bar open, or costs subtracted inside R without a separate field. Every one of 42 being worse than −1R points to costs or a systematic offset rather than random gaps.

**Proposed correction:** store `gross_r`, `gap_r` (exit vs level) and `cost_r` as separate fields, with `realized_r = gross_r − cost_r`. Flag `gap_through=true` when the exit is worse than the level.

**Regression test:** a stop exit exactly at the level gives `gross_r == -1` and `gap_r == 0`. A gap exit sets `gap_through` and `gap_r < 0`.

**Acceptance criteria:** Vincent's `EXE-STOP-LOSS-BEYOND-1R` fires only on records with `gap_through=true`.

## D11: Institutional paper book stale (high, operational)

**Location:**

* `institutional_paper_worker.py::tick`, L32–84, which commits a new revision on **every** successful run;
* `.github/workflows/institutional-paper.yml` (cron `3-58/5 * * * *`, gated by `github.ref == 'refs/heads/main' && vars.INSTITUTIONAL_PAPER_ENABLED != 'false'`).

**Evidence:**

* `rupaiyya_institutional_paper_book` is at revision **1**, `committed_at 2026-12-09 04:28:47Z`.
* `rupaiyya_institutional_paper_ticks` holds **2** rows. At DB time 05:59:07Z the book was **90.3 min old**, against a 5-minute schedule, so about 18 runs did not commit.

**Root cause:** not determinable read-only; Vincent has no Actions access to Rupaiyya. The code raises (instead of committing) on several conditions:

* `scanner state unavailable`;
* `invalid funding window`;
* `funding history incomplete`;
* `funding boundary crossed during polling`.

Alternatively, scheduled runs are disabled, or `INSTITUTIONAL_PAPER_ENABLED` is `false`.

**Proposed correction:**

* Inspect the workflow run history.
* Make every run leave evidence: commit a heartbeat tick with `events=[{"kind":"NO_CHANGE"}]` or `[{"kind":"ERROR","reason":...}]`, so staleness becomes an explicit state.
* Expose `book_age_s` in the snapshot.
* Alert when `book_age_s > 900`.

**Regression test:** the worker run with a failing market fetch still records an `ERROR` heartbeat (or exits non-zero), and the workflow marks the run failed.

**Acceptance criteria:** over 24 h, the book's `committed_at` gaps are ≤ 10 min, or each gap has an `ERROR` heartbeat. Vincent's `institutional.check` reports no `stale_book`.

## D12: Directional shadow decisions without outcomes (medium)

**Location:** the OKX 5m shadow pipeline: `okx_5m_shadow_decisions` → `okx_5m_shadow_outcomes` writer.

**Evidence:**

* 8,493 decisions, 630 directional, 616 outcomes, 0 orphan outcomes.
* **14** directional decisions have no outcome. **12** of them were already past their 55-min horizon by the last decision time. Entry bars span 1796331300000–1796795100000.

**Root cause:** outcomes are written opportunistically. A missed run is never back-filled, so the shadow record is survivorship-filtered.

**Proposed correction:** add an idempotent back-fill pass that, for every due directional decision without an outcome, computes it from archived bars or writes `status="UNRESOLVABLE"` with a reason.

**Regression test:** delete one outcome in a fixture; the back-fill recreates it, or writes `UNRESOLVABLE`.

**Acceptance criteria:** Vincent's `DEC-OVERDUE-NO-OUTCOME` rule reports 0.

## D13: Two composite outcome stores that disagree (medium)

**Location:** `composite_paper_scanner.py` writes both `paper_composite_outcomes` (single documents) and `paper_composite_outcome_batches` (hourly JSON batches, up to 2 parts).

**Evidence:**

| | Per-document store | Batch store |
|---|---|---|
| Rows | 14,390 | 63,527 |
| Decisions | 1,800 | 5,400 |
| Hourly bars | one 24 h entry window | 72 |
| Mean gross long | −2.8% (12 h), −4.3% (24 h) | +0.05% to +0.06% per horizon |

* 216 decisions appear in both stores, but **0** `(decision_id, venue, horizon)` keys match, so they cannot be cross-checked.
* Bar geometry in the batch store is exact (entry = decision + 1 h; exit bar open = entry + (h−1) h).

**Root cause:** two writers or two schema versions with different keys. The per-document store covers one market window, so any conclusion drawn from it alone is window-specific.

**Proposed correction:** designate one store as authoritative, give rows a shared primary key, migrate or retire the other, and record `window_start` / `window_end` in every summary.

**Regression test:** writing one outcome produces exactly one row in the authoritative store, with key `(decision_id, venue, horizon_hours)`.

**Acceptance criteria:** one store remains; for every decision, the count of rows equals venues × horizons.

## D14: Constant level geometry (info)

**Location:** `scanner_5m.py::DEFAULT_PARAMS`, L41–43. All 1,088 paper plans use stop 60 bps / TP1 60 bps / TP2 120 bps for every symbol, from BTC to 1000BONK.

**Root cause:** fixed percentage levels ignore volatility, so stops on volatile coins are noise-hit. This compounds D6.

**Proposed correction:** ATR-scaled levels, with a cost-to-risk gate (D6).

**Acceptance criteria:** Vincent's `EXE-CONSTANT-GEOMETRY` rule stops firing, and the stop distance correlates with recent ATR.

---

# Part B: confirmed research findings (23)

These come from Vincent's static audit at `5cf084a`, stored in `vincent-ai/data/rupaiyya_real/research_audit_5cf084a.json` and checked by `tests/test_quant_research_audit.py`. Each finding was reviewed by hand against the pinned lines.

**Common correction for every multiple-testing item:** record `hypotheses_tested` in the report, apply Holm (FWER) or Benjamini–Hochberg (FDR) to per-config p-values, or report the Deflated Sharpe Ratio, and never rank on the hold-out. Vincent can audit any report that carries `hypotheses_tested`, `correction` and per-config p-values (`vincent/quant/research_integrity/`).

| ID | File:line | Function | Check | Sev |
|----|-----------|----------|-------|-----|
| R1 | `research/scalp_5m_calibration.py:15` | module (`SYMBOLS`) | survivorship: hard-coded 10-symbol universe | low |
| R2 | `research/scalp_5m_calibration.py:17` | module (`GRID`) → `main` L123 best-of | uncorrected 8-config grid | medium |
| R3 | `research/scalp_5m_calibration.py:77` | `evaluate` | look-ahead: future-row availability filter | low |
| R4 | `research/scalp_5m_calibration.py:130` | `main` | reused hold-out (author-acknowledged) | medium |
| R5 | `databricks/validate_intraday_backtests.py:64` | module | reused hold-out | medium |
| R6 | `databricks/mass_quant_v2_backtest.py:35` | module | perp backtest without funding (12 h holds) | medium |
| R7 | `databricks/mass_quant_v2_backtest.py:74` | module (rules) → L128 sort | uncorrected grid (12-rule family) | medium |
| R8 | `databricks/mass_quant_v2_backtest.py:77` | module (rules) | uncorrected grid (same family) | medium |
| R9 | `databricks/mass_quant_v2_backtest.py:133` | module (report) | hold-out "previously exposed" reported beside candidates | medium |
| R10 | `databricks/independent_archive_research.py:26` | module (`SYMBOLS`) | survivorship: BTC/ETH/SOL replayed from 2021 | medium |
| R11 | `databricks/independent_archive_research.py:213` | `development_pass` | **unreachable gate** `markets >= 10` with 3 markets | medium (impact high) |
| R12 | `databricks/independent_archive_research.py:28` | module (`EXPERIMENTS`) | uncorrected 144-config screen | high |
| R13 | `databricks/independent_archive_research.py:42` | module (archive) | perp backtest without funding (3–12 h holds) | medium |
| R14 | `databricks/independent_archive_research.py:167` | module (rules) | uncorrected grid (part of 144) | medium |
| R15 | `databricks/independent_archive_research.py:171` | module (rules) | uncorrected grid (part of 144) | medium |
| R16 | `databricks/independent_archive_research.py:178` | module (rules) | uncorrected grid (part of 144) | medium |
| R17 | `research/SCALP_5M_HANDOFF.md:17` | report | 402,523 hypotheses vs 763 candidates | medium |
| R18 | `research/SCALP_5M_HANDOFF.md:17` | report | 118/688 folds beat zero | info |
| R19 | `research/SCALP_5M_HANDOFF.md:31` | report | selection did not transfer (PF 0.066 vs 0.063) | info |
| R20 | `research/SCALP_5M_HANDOFF.md:34` | report | 30-trade floor; cohort 21/131 best-of | medium |
| R21 | `databricks/artifacts/weekly_committee/latest_weekly_report.json:12` | `weekly_committee.py::fetch_supabase_weekly_summary` | 0 closed outcomes → verdict on no data | medium |
| R22 | `.../latest_weekly_report.json:13` | `weekly_committee.py::fetch_supabase_weekly_summary` L63/L82 | win_rate 0.0 for 0 trades | low |
| R23 | `.../latest_weekly_report.json:6` | `weekly_committee.py::run_end_to_end_weekly_job` / `ask_committee` L98 | status "ok" despite HTTP 401 | medium |

Details follow. "Test" means the regression test Rupaiyya should add; "Accept" means the acceptance criterion.

### R11: Unreachable screening gate (top research priority)

* **Evidence:** `development_pass(row)` requires `row["markets"] >= 10`. `SYMBOLS` (L26) has 3 entries, and L118 raises unless `coverage.markets == len(SYMBOLS)`. No candidate can ever pass, so "0 development candidates" says nothing about rule quality.
* **Note:** `databricks/mass_quant_v2_backtest.py::development_pass` (L112–113) copies the same `markets >= 10` gate. It is reachable only if that snapshot has ≥ 10 markets. Please assert this at runtime too.
* **Root cause:** the gate was copied from the mass-universe screen into a 3-symbol pilot.
* **Correction:** derive the gate from the universe, e.g. `markets >= min(10, len(SYMBOLS))`, or a fraction such as ≥ 2/3 of the markets. Add a start-up assertion that every gate threshold is ≤ the maximum attainable value.
* **Test:** `assert MARKET_GATE <= len(SYMBOLS)`. A synthetic summary where all 3 markets are profitable passes `development_pass`.
* **Accept:** the assertion exists in both scripts, and a planted positive control passes the screen.

### R12, R14–R16, R7, R8, R2: Uncorrected parameter searches (multiple testing)

* **Evidence:**
  * independent_archive: 36 batches × 4 rules = **144** configurations screened, ranked by `development_min_pf` (L225). The family-wise false-positive rate at α = 0.05 is about 1 − 0.95^144 ≈ 0.9994.
  * mass_quant_v2: 12 rules × cohorts × market types, ranked at L128.
  * scalp: 8 configs, `max(eligible, key=net)` at L123.
* **Root cause:** best-of selection on noisy profit-factor estimates, with no record of the family size and no correction.
* **Correction:**
  * put `rules_tested` (already present) **and** `hypotheses_tested = rules × cohorts × market_types × cost_cases` in every report;
  * compute a per-config p-value from a HAC t-statistic on per-trade net returns;
  * apply Holm or BH;
  * replace raw-PF ranking with Deflated Sharpe or a corrected lower confidence bound.
* **Test:** on a synthetic all-null family of 144 configs (random returns, seed fixed), fewer than 5% of runs produce a "candidate" after correction; before correction most runs do.
* **Accept:** Vincent's `RES-MULTIPLE-TESTING` rule does not fire, meaning `correction` is present.

### R17, R20: Handoff-level selection bias

* **Evidence:**
  * 402,523 hypotheses with 763 kept. At α = 0.05 with no correction, about 20,126 false positives are expected.
  * The 5m cohort keeps 21/131 using ≥ 30 trades plus positive net.
* **Correction:**
  * state the family size and correction method in the handoff;
  * raise the floor to ≥ 100 trades, matching Rupaiyya's own Databricks screens;
  * validate the 21 frozen configs **only** on bars after the freeze.
* **Accept:** `RES-SMALL-SAMPLE` and `RES-UNSUPPORTED-PROFIT-CLAIM` do not fire on the updated handoff.

### R18, R19: Info items

* 118/688 folds beat zero (17%).
* November test PF 0.066 (baseline) vs 0.063 (train-selected).

These are context: both already record a FAIL verdict. **Correction:** none required; keep them in the summary as negative results.

### R4, R5, R9: Reused hold-out

* **Evidence:** each author's own output says the hold-out is "not independent" or "previously exposed".
* **Correction:**
  * reserve a forward-only window that starts after the code freeze;
  * keep a ledger of hold-out accesses (`holdout_uses`);
  * stop printing `historical_screen_passed` next to candidates as if it were confirmation.
* **Test:** a report with `holdout_uses > 1` is labelled `RETROSPECTIVE_ONLY`.
* **Accept:** `RES-REUSED-HOLDOUT` reports 0 for new reports.

### R6, R13: Perpetual backtests without funding

* **Evidence:** 12 h holds (mass_quant) and 3–12 h holds (independent_archive) span 1–2 funding stamps per trade, with no funding term.
* **Correction:** use the shared cost and funding module (D7) with Binance `fundingRate` history, which is already used by `institutional_paper.py`.
* **Accept:** `CST-NO-FUNDING` reports 0.

### R1, R10: Survivorship

* **Evidence:** hard-coded universes chosen today and replayed historically: 10 symbols (scalp), and BTC/ETH/SOL from 2021.
* **Correction:** use a point-in-time universe (top-N by volume as of each month, including later-delisted perps), or label the result "survivor sample".
* **Accept:** the report carries `universe_method` in {`point_in_time`, `survivor_sample`}.

### R3: Look-ahead in an eligibility filter

* **Evidence:** `evaluate` drops signals when bar i+1 is missing (`rows[i+1][0] != rows[i][0] + STEP`). The live system cannot apply this filter. The same pattern appears via `next_ts` in `validate_intraday_backtests.py:46`.
* **Correction:** decide eligibility on bars ≤ i only. Treat a missing entry bar as an unfilled trade and count it.
* **Test:** an archive with a gap at i+1 yields an "unfilled" record, not a silently dropped signal.

### R21–R23: Weekly committee reports a verdict without data

* **Evidence:**
  * `supabase_status.outcomes = http_401 (42501 permission denied)`;
  * `total_closed = 0` and `win_rate = 0.0`;
  * the LLM audit `status = "ok"`, with empty `pause_symbols` and drift notes.
* **Root cause:**
  * `fetch_supabase_weekly_summary` swallows HTTP errors into a status string and still returns zero metrics;
  * `round(wins / max(n, 1), 3)` turns "undefined" into 0.0;
  * `ask_committee` reports `status: ok` for the model call, not for the data.
* **Correction:**
  * if any source status is not 2xx, set the report status to `DATA_UNAVAILABLE` and skip the committee;
  * report `win_rate = null` when `n = 0`;
  * grant `SELECT` on `rupaiyya_paper_outcomes` to the committee's role. This is a Rupaiyya operator action; Vincent does not change grants.
* **Test:** with a mocked 401, the job writes `DATA_UNAVAILABLE`, does not call the LLM, and `win_rate` is `None`.
* **Accept:** Vincent's `RES-STATUS-HIDES-ERROR` and `RES-ZERO-TRADE-METRICS` rules do not fire.

### Rejected or downgraded (no action required)

| File:line | Disposition | Why |
|---|---|---|
| `scalp_5m_calibration.py:20` | false positive | `FEES` are per side, and `metrics()` charges both legs |
| `scalp_5m_calibration.py:58` | false positive | baseline uses `window[:-1]`; entry is at the next open |
| `independent_archive_research.py:231` | false positive | that script excludes the hold-out |
| `scalp_5m_calibration.py:19` | downgraded | 15-min holds rarely cross funding; acknowledged |
| `validate_intraday_backtests.py:22` | downgraded | one-bar holds; acknowledged |
| `scalp_5m_calibration.py:122` | downgraded | the 30-trade floor is not binding in practice |

---

# How Vincent re-verifies (after Rupaiyya ships fixes)

All checks below are read-only and run on CPU in `vincent-ai` (branch `dev/quant-intelligence`).

1. **Re-export the paper ledger** with `vincent.quant.supervision.ingest.EXPORT_SQL_V1`, a single read-only SELECT that pseudonymises users with sha256 inside the database. Then run:
   ```python
   from vincent.quant.supervision.ingest import load_export
   from vincent.quant.supervision.snapshot import load_snapshot
   from vincent.quant import audit_rules as A
   snap = load_snapshot(load_export(blob, n, md5, as_of_ms, exported_at, "supabase:rupaiyya"))
   print(A.audit({"execution": A.execution_records_from_snapshot(snap)}))
   ```
   Acceptance for D1 and D2: no `EXE-FILL-*` hits and no `EXE-LABEL-SIGN` hits on positions created after the fix.
2. **Run `supervise(snap)`** (`vincent/quant/supervision`). This re-derives every stored outcome with exact arithmetic and must reproduce 100% of them.
3. **Run the research audit** `python -m vincent.quant.research_audit` against the new Rupaiyya commit. R-items must move to resolved.
4. **Run the institutional book check** with `vincent.quant.supervision.institutional.check(book, ticks, now_ms)`: no `stale_book`, and both accounting identities hold.
5. **Run the reconciliation:** repeat the queries recorded in `data/rupaiyya_real/reconciliation_20261209.json` (section `signals_and_decisions`).

Vincent remains advisory-only. It does not trade, does not write to Supabase and does not change Rupaiyya.
