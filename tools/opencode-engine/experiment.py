"""Immutable preregistration and matched-evidence adjudication."""
from math import isfinite

from state import canonical, digest

TOPICS = {"fusion", "alignment", "gradient_interference", "routing", "learning_efficiency",
          "reasoning", "self_correction"}


def register(state, spec):
    required = {"topic", "hypothesis", "literature", "commit", "protocol", "seeds", "budget",
                "minimum_gain", "maximum_regression", "metric", "retention_metric"}
    if set(spec) != required or spec["topic"] not in TOPICS:
        raise ValueError("Invalid preregistration schema")
    seeds = spec["seeds"]
    if not isinstance(seeds, list) or not 3 <= len(seeds) <= 20 or not all(type(x) is int for x in seeds):
        raise ValueError("At least three integer seeds required")
    if (len(set(seeds)) != len(seeds) or type(spec["budget"]) is not int or spec["budget"] <= 0
            or not all(type(spec[k]) in (int, float) and isfinite(spec[k]) and spec[k] >= 0
                       for k in ("minimum_gain", "maximum_regression"))
            or not isinstance(spec["literature"], list) or not spec["literature"]
            or not all(isinstance(x, str) and x.startswith("https://") for x in spec["literature"])
            or not all(isinstance(spec[k], str) and spec[k].strip()
                       for k in ("hypothesis", "protocol", "metric", "retention_metric"))):
        raise ValueError("Missing matched budget, literature, protocol or criteria")
    raw = canonical(spec)
    identifier = digest(raw.encode())
    state.db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?,NULL)", (identifier, raw))
    return identifier


def adjudicate(state, identifier, spec, rows):
    if digest(canonical(spec).encode()) != identifier:
        raise ValueError("Preregistration digest mismatch")
    keys = {"seed", "arm", "budget", "integrity", "primary", "retention", "source"}
    expected = {(seed, arm) for seed in spec["seeds"] for arm in ("control", "candidate")}
    observed = {}
    for row in rows:
        if (set(row) != keys or type(row["seed"]) is not int
                or (row["seed"], row["arm"]) not in expected
                or (row["seed"], row["arm"]) in observed or row["budget"] != spec["budget"]
                or type(row["integrity"]) is not bool
                or not isinstance(row["source"], str) or not row["source"].startswith("https://github.com/")
                or not all(type(row[k]) in (int, float) and isfinite(row[k]) for k in ("primary", "retention"))):
            raise ValueError("Invalid, unmatched or duplicate observation")
        observed[(row["seed"], row["arm"])] = row
    outcome = {"decision": "incomplete", "observations": len(observed)}
    if any(not row["integrity"] for row in observed.values()):
        outcome["decision"] = "stop_integrity"
    elif set(observed) == expected:
        gains, retention = [], []
        for seed in spec["seeds"]:
            control, candidate = (observed[seed, arm] for arm in ("control", "candidate"))
            gains.append(candidate["primary"] - control["primary"])
            retention.append(candidate["retention"] - control["retention"])
        outcome.update(paired_gains=gains, paired_retention=retention, mean_gain=sum(gains)/len(gains))
        if min(retention) < -spec["maximum_regression"]:
            outcome["decision"] = "stop_regression"
        elif min(gains) > 0 and outcome["mean_gain"] >= spec["minimum_gain"]:
            outcome["decision"] = "criteria_met_pending_independent_evidence_review"
        else:
            outcome["decision"] = "unsupported"
    if outcome["decision"] != "incomplete":
        result = canonical({"assessment": outcome, "rows": rows})
        with state.transaction():
            if state.db.execute("UPDATE experiments SET result=? WHERE id=? AND result IS NULL",
                                (result, identifier)).rowcount != 1:
                prior = state.db.execute("SELECT result FROM experiments WHERE id=?", (identifier,)).fetchone()
                if not prior or prior[0] != result:
                    raise ValueError("Experiment result already recorded or not registered")
    return outcome


def continuation(previous, proposal):
    """Pure verification for a candidate bounded session. Submission is a separate gate."""
    # Resumption uses an independently verified immutable manifest, never a moving alias.
    if (previous["terminal"] != "SUCCESS" or previous["validation"] != "PASS"
            or proposal["parent_manifest"] != previous["output_manifest"]
            or proposal["start_step"] != previous["end_step"]
            or proposal["protocol"] != previous["protocol"]
            or proposal["output_namespace"] == previous["output_namespace"]
            or not 0 < proposal["end_step"] - proposal["start_step"] <= proposal["step_budget"]):
        return "HOLD"
    return "REVIEW_EXACT_CONTINUATION"
