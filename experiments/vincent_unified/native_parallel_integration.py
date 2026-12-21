"""Protected-driver integration of native research and per-campaign UC custody.

No deployment, credentials, provider grants, scheduler activation or source
review bypass. The current global provider execution policy remains authoritative.
A selected root is a *research overlay descriptor*, not a new full model.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from .remote_candidate_journal import canonical, require, sha
from .uc_candidate_storage import (
    CampaignBundle, ManagedVolumeCAS, digest, run_durable_ticket,
)
from .uc_signed_admission import ProviderAdmission, SignedDeltaRootRegistry

PROMOTION_TABLE = "workspace.default.vincent_research_promotion_registry"


def _private_write(path, data):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


class NativeCampaign:
    """One admitted plan/candidate; separate scratch and journal for every job."""

    def __init__(self, spark, admission, *, config):
        require(isinstance(admission, ProviderAdmission) and admission.check(),
                "PROVIDER_ADMISSION_REQUIRED")
        # Copy canonical data so caller mutation cannot change the reviewed plan.
        self.config = json.loads(canonical(config))
        self.parent = self.config["plan"]["parent"]
        self.plan = sha(canonical(self.config["plan"]))
        expected = admission._expected
        require(expected["purpose"] == "native" and expected["campaign"] == self.plan
                and expected["parent"] == self.parent
                and self.config["plan"]["tokenizer"] == self.config["tokenizer_sha256"],
                "NATIVE_CAMPAIGN_IDENTITY_MISMATCH")
        self.registry = SignedDeltaRootRegistry(
            spark, admission=admission, campaign=self.plan, run_id=expected["run_id"],
            fence=expected["fence"], capacity_bytes=expected["capacity_bytes"])
        self.bundle = CampaignBundle(ManagedVolumeCAS(self.registry, self.plan),
                                     self.registry, parent=self.parent, plan=self.plan)

    def _scratch(self, work, root):
        c, m = work / "campaign", work / "memory"
        c.mkdir(mode=0o700)
        m.mkdir(mode=0o700)
        if root is None:
            _private_write(c / "config.json", canonical(self.config))
        else:
            self.bundle.restore_scratch(root, c, m)
            require((c / "config.json").read_bytes() == canonical(self.config),
                    "RECOVERED_CONFIG_DRIFT")
        return c, m

    def run_one(self, *, deadline):
        """Restore committed cursor, run exactly one existing native worker ticket.

        No global Python lock. A live provider lease and capacity are required;
        a pending/ambiguous ticket is never automatically retried.
        """
        from .native_autonomous_worker import run_worker
        require(time.monotonic() < deadline, "DEADLINE")
        self.registry.assert_lease()
        root = self.registry.get_root()
        with TemporaryDirectory(prefix="vincent-native-candidate-") as work:
            c, m = self._scratch(Path(work).resolve(), root)
            return run_durable_ticket(
                self.bundle, c, m,
                lambda folder, tickets: run_worker(folder, m, tickets, deadline))

    def review(self, comparisons, *, verify_receipt, verify_admission):
        """Run the existing independent native scorecard over a committed bundle.

        Restore only into disposable scratch. The review path cannot load/train
        any model, and no acceptance records are put into a training journal.
        """
        from .autonomous_native import NativeResearch
        root = self.registry.get_root()
        require(digest(root), "NO_COMMITTED_CAMPAIGN")
        with TemporaryDirectory(prefix="vincent-native-review-") as work:
            c, m = self._scratch(Path(work).resolve(), root)
            def forbidden(*a, **kw):
                raise ValueError("REVIEW_MUST_NOT_TRAIN")
            controller = NativeResearch(c, self.config["plan"], self.config["rows"],
                                        forbidden, forbidden, memory_root=m)
            score = controller.review_adapter_candidate(
                comparisons, verify_receipt=verify_receipt, verify_admission=verify_admission)
            require(score.get("status") == "REVIEW_REQUIRED"
                    and score.get("reason") == "MATCHED_SIGNED_ADAPTER_EVIDENCE",
                    "CANDIDATE_NOT_QUALIFIED")
            # The existing scorecard identifies the *overlay snapshot*, not
            # the full parent. Resolve the exact committed matched arm.
            journal = json.loads((c / "journal.json").read_bytes())
            require(journal["status"] == "COMPLETE" and journal["current"] is None,
                    "CAMPAIGN_NOT_COMPLETE")
            candidates = [a for a in journal["completed"] if a["arm"] == 1]
            require(len(candidates) == 1, "ADAPTER_ARM_NOT_UNIQUE")
            item = candidates[0]["checkpoint"]
            require(item["sha256"] == score["candidate_sha256"]
                    and sha((c / item["file"]).read_bytes()) == item["sha256"],
                    "EVALUATED_SNAPSHOT_DRIFT")
            require(self.registry.get_root() == root, "CANDIDATE_ROOT_CHANGED")
            return dict(schema="vincent-qualified-overlay-v1", parent=self.parent,
                        campaign=self.plan, bundle_root=root,
                        snapshot_sha256=item["sha256"], tokenizer=self.config["tokenizer_sha256"],
                        evaluation_sha256=sha(canonical(score)))


    @contextmanager
    def restored_overlay(self, overlay, *, verify_selected, engine_factory, verify_parent_engine):
        """Reconstruct exact selected contextual adapter in disposable private scratch.

        The protected caller supplies an expanded-parent engine factory and
        checks actual native inventory/tokenizer. No new optimizer step, plan
        transfer, or production load is performed by this method. Restored
        optimizer clocks, moments and RNG remain those of the selected arm.
        The caller must not escape the engine from this context.
        """
        from .scoped_snapshot import baseline, restore
        require(isinstance(overlay, dict) and set(overlay) == {
            "schema","parent","campaign","bundle_root","snapshot_sha256","tokenizer","evaluation_sha256"}
            and overlay["schema"] == "vincent-qualified-overlay-v1"
            and overlay["parent"] == self.parent and overlay["campaign"] == self.plan
            and overlay["tokenizer"] == self.config["tokenizer_sha256"]
            and all(digest(overlay[k]) for k in overlay if k != "schema"),
            "SELECTED_OVERLAY_IDENTITY")
        overlay = json.loads(canonical(overlay))
        require(callable(verify_selected) and verify_selected(overlay) is True
                and callable(engine_factory) and callable(verify_parent_engine),
                "SELECTED_OVERLAY_ADMISSION_REQUIRED")
        plan = self.config["plan"]
        require(plan["arms"][1]["adapter_weights"] == "contextual",
                "SELECTED_OVERLAY_MODE")
        with TemporaryDirectory(prefix="vincent-selected-overlay-") as work:
            c, _ = self._scratch(Path(work).resolve(), overlay["bundle_root"])
            journal = json.loads((c / "journal.json").read_bytes())
            require(journal["status"] == "COMPLETE" and journal["current"] is None,
                    "CAMPAIGN_NOT_COMPLETE")
            arms = [a for a in journal["completed"] if a["arm"] == 1]
            require(len(arms) == 1 and arms[0]["step"] == plan["steps"],
                    "SELECTED_OVERLAY_CURSOR")
            item = arms[0]["checkpoint"]
            path = c / item["file"]
            require(item["sha256"] == overlay["snapshot_sha256"]
                    and sha(path.read_bytes()) == item["sha256"], "SELECTED_SNAPSHOT_DRIFT")
            scratch = c / "optimizer"
            scratch.mkdir(mode=0o700)
            e = engine_factory(scratch, plan["arms"][1]["lr"])
            try:
                require(verify_parent_engine(e, self.parent, overlay["tokenizer"]) is True,
                        "ACTUAL_PARENT_ENGINE_NOT_VERIFIED")
                ref = baseline(e, self.parent)
                active = e.configure_adapter_weights(
                    "contextual", max_parameters=plan["adapter_parameter_budget"],
                    max_snapshot_bytes=plan["max_bytes"])
                e.switch("adaptive", active)
                arm_pin = sha(canonical([self.plan,1]))
                cursor = restore(e, ref, self.parent, arm_pin, path,
                                 item["sha256"], max_bytes=plan["max_bytes"])
                require(cursor == e.steps == arms[0]["step"] and
                        self.registry.assert_lease() is True and verify_selected(overlay) is True,
                        "SELECTED_RESTORE_CURSOR_OR_ADMISSION")
                yield e, cursor
            finally:
                e.close()


class DeltaPromotionRegistry:
    """Proposed protected Databricks research-only promotion root, not deployed.

    Requires administrator-created private Serializable Delta table with one
    row per immutable parent: parent STRING, generation BIGINT, root STRING,
    history_json STRING. Initial generation=0, root=parent, history_json='[]'.
    An event references the exact evaluated overlay and includes authorization
    receipt hash. History and pointer are updated in ONE conditional DML.
    SQL exceptions/ambiguous outcomes require readback/reconciliation.
    """

    def __init__(self, spark, *, parent, verify_registry_admission,
                 verify_owner_event, verify_overlay, verify_recovery):
        require(digest(parent) and all(callable(f) for f in (
            verify_registry_admission, verify_owner_event, verify_overlay, verify_recovery)),
            "PROTECTED_PROMOTION_AUTHORITY_REQUIRED")
        self.spark, self.parent = spark, parent
        self.verify_registry_admission = verify_registry_admission
        self.verify_owner_event, self.verify_overlay = verify_owner_event, verify_overlay
        self.verify_recovery = verify_recovery

    def _query(self, sql, args=None):
        return [r.asDict() for r in self.spark.sql(sql, args=args or {}).collect()]

    def _guard(self):
        require(self.verify_registry_admission(self.parent) is True,
                "PRIVATE_FREE_PROMOTION_REGISTRY_REQUIRED")

    def _read(self):
        self._guard()
        details = self._query(f"DESCRIBE DETAIL {PROMOTION_TABLE}")
        require(len(details) == 1 and details[0].get("format") == "delta"
                and details[0].get("properties", {}).get("delta.isolationLevel") == "Serializable",
                "PROMOTION_REGISTRY_REQUIRES_SERIALIZABLE_DELTA")
        rows = self._query(f"""SELECT parent,generation,root,history_json FROM {PROMOTION_TABLE}
                              WHERE parent=:parent""", {"parent": self.parent})
        require(len(rows) == 1, "PROMOTION_ROW_NOT_UNIQUE")
        row = rows[0]
        history = json.loads(row["history_json"])
        require(row["parent"] == self.parent and type(row["generation"]) is int
                and isinstance(history, list) and row["generation"] == len(history)
                and canonical(history).decode() == row["history_json"],
                "PROMOTION_HISTORY_INVALID")
        prior, known = self.parent, {self.parent}
        for n, event in enumerate(history, 1):
            require(event["generation"] == n and event["previous"] == prior
                    and event["parent"] == self.parent and digest(event["root"])
                    and digest(event["authorization"]), "PROMOTION_HISTORY_INVALID")
            if event["operation"] == "promote":
                require(sha(canonical(event["overlay"])) == event["root"],
                        "PROMOTION_OVERLAY_INVALID")
                known.add(event["root"])
            else:
                require(event["operation"] == "rollback" and event["root"] in known,
                        "ROLLBACK_HISTORY_INVALID")
            prior = event["root"]
        require(row["root"] == prior, "PROMOTION_ROOT_HISTORY_MISMATCH")
        return row, history

    def head(self):
        row, _ = self._read()
        return row["generation"], row["root"]

    def _move(self, row, history, event, authorization):
        require(digest(authorization), "OWNER_AUTHORIZATION_REQUIRED")
        # Protected verifier must authenticate exact event, expiry, and scope,
        # not just accept a boolean from a public or training process.
        require(self.verify_owner_event(event, authorization) is True,
                "OWNER_AUTHORIZATION_REQUIRED")
        self._guard()
        event = dict(event, authorization=authorization)
        old = row["history_json"]
        new = canonical(history + [event]).decode()
        report = self._query(f"""UPDATE {PROMOTION_TABLE} SET generation=:generation,
             root=:root, history_json=:new_history WHERE parent=:parent
             AND generation=:old_generation AND root=:old_root AND history_json=:old_history""",
             dict(generation=event["generation"], root=event["root"], new_history=new,
                  parent=self.parent, old_generation=row["generation"],
                  old_root=row["root"], old_history=old))
        require(len(report) == 1 and type(report[0].get("num_affected_rows")) is int,
                "PROMOTION_OUTCOME_UNKNOWN_RECONCILE")
        require(report[0]["num_affected_rows"] == 1, "STALE_PROMOTION_HEAD")
        _, committed = self._read()
        require(len(committed) >= event["generation"]
                and committed[event["generation"]-1] == event,
                "PROMOTION_READBACK_UNKNOWN_RECONCILE")
        return event

    def promote(self, overlay, expected, *, authorization):
        """Auto-CAS ONLY after independently verified exact evidence + owner grant.

        verify_overlay must re-verify durable bundle/snapshot and the signed
        matched scorecard; when incumbent != parent it must also verify an
        independent candidate-vs-incumbent retention/quality comparison.
        An approval for the original parent is not approval to replace an
        improved incumbent. This callback must live in a protected service.
        """
        row, history = self._read()
        require(expected == (row["generation"], row["root"]), "STALE_PROMOTION_HEAD")
        require(isinstance(overlay, dict) and set(overlay) == {
            "schema","parent","campaign","bundle_root","snapshot_sha256","tokenizer","evaluation_sha256"}
            and overlay["schema"] == "vincent-qualified-overlay-v1"
            and overlay["parent"] == self.parent
            and all(digest(overlay[k]) for k in overlay if k != "schema"),
            "QUALIFIED_OVERLAY_REQUIRED")
        overlay = json.loads(canonical(overlay))
        require(self.verify_overlay(overlay, expected) is True, "INDEPENDENT_OVERLAY_REVIEW_REQUIRED")
        root = sha(canonical(overlay))
        require(root != row["root"], "ALREADY_SELECTED")
        return self._move(row, history, dict(operation="promote", parent=self.parent,
                          generation=row["generation"]+1, previous=row["root"],
                          root=root, overlay=overlay), authorization)

    def rollback(self, expected, target_generation, *, authorization):
        row, history = self._read()
        require(expected == (row["generation"], row["root"]), "STALE_PROMOTION_HEAD")
        require(type(target_generation) is int and 0 <= target_generation < row["generation"],
                "INVALID_ROLLBACK")
        target = self.parent if target_generation == 0 else history[target_generation-1]["root"]
        if target != self.parent:
            overlay = next(e["overlay"] for e in history
                           if e["operation"] == "promote" and e["root"] == target)
            require(self.verify_recovery(overlay) is True,
                    "ROLLBACK_TARGET_NOT_RECOVERABLE")
        return self._move(row, history, dict(operation="rollback", parent=self.parent,
                          generation=row["generation"]+1, previous=row["root"], root=target,
                          target_generation=target_generation), authorization)
