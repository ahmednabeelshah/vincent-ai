"""Bounded public-only trading context/credit-assignment experiment.

No native 617M weights; no private panel, external teacher, solver at inference,
acceptance or promotion. Existing Factory models and trainer are reused.
"""
from dataclasses import replace
import json
import re
import time

import torch
from torch.nn.functional import pad
from vincent.factory import ArchitectureCompiler, CurriculumEngine, model_state_digest
from vincent.factory.contracts import ResourceBudget, assert_public_cpu_isolation, require, stable_digest
from vincent.factory.orchestrator import UnifiedTrainingOrchestrator, TrainingConfig
from vincent.factory.search import holm_bonferroni
from vincent.scientist.clustered_stats import paired_question_cluster_inference
from vincent.scientist.integrated_cycle import CompleteContextCodec

WIDTH = 160
GENERATION = 56
SEEDS = (262819, 262843)
ARMS = ("direct", "full", "compact", "shuffled")
STEPS = 24
BATCH = 8
TOTAL_POSITIONS = len(ARMS) * len(SEEDS) * STEPS * BATCH * WIDTH
TRACE = re.compile(r"gross=(-?\d+) - fees=(\d+) - funding=(\d+) = (-?\d+)\Z")
PROMPT = re.compile(r"TRADING long qty=(\d+) entry=(\d+) exit=(\d+) fee_per_side=(\d+) funding=(\d+) net_pnl \| ANSWER:\Z")


def trading_trace(task):
    """Verify the procedural labels independently before admitting any task."""
    m, p = TRACE.fullmatch(task.trace), PROMPT.fullmatch(task.prompt)
    require(m is not None and p is not None and task.domain == "trading", "unexpected trading task")
    gross, fees, funding, net = map(int, m.groups())
    qty, entry, exit_, fee, fund = map(int, p.groups())
    require((gross, fees, funding) == (qty*(exit_-entry), qty*fee*2, fund),
            "invalid primitive trace")
    require(net == gross-fees-funding == int(task.answer), "invalid signed net")
    return f"gross={gross}; fees={fees}; funding={funding}", f"G{gross};F{fees};U{funding}"


def representations(tasks, arm):
    require(arm in ARMS, "unknown arm")
    values = [trading_trace(t) for t in tasks]
    require(len(tasks) >= 2 and len({t.semantic_id for t in tasks}) == len(tasks), "training dedup")
    if arm == "direct":
        return list(tasks)
    # Shuffled primitive labels are a negative control; the true answer is unchanged.
    # No duplicate final-net label in either trace representation.
    traces = [x[0 if arm == "full" else 1] for x in values]
    if arm == "shuffled":
        for offset in range(1, len(tasks)):
            candidate = traces[offset:] + traces[:offset]
            if all(a != b for a, b in zip(traces, candidate)):
                traces = candidate
                break
        else:
            raise ValueError("no distinct shuffled trace control")
    return [replace(t, trace=trace, problem_id=stable_digest([t.problem_id, arm, trace]))
            for t, trace in zip(tasks, traces)]


class MatchedContextCodec(CompleteContextCodec):
    """All arms process exactly the same tensor shape; masked padding is never a target."""
    def encode_task(self, task, *, max_seq_len=WIDTH, include_trace=False):
        return super().encode_task(task, max_seq_len=max_seq_len,
                                   include_trace=include_trace and task.domain == "trading")

    def collate(self, tasks, *, max_seq_len=WIDTH, include_trace=False):
        x, y = super().collate(tasks, max_seq_len=max_seq_len, include_trace=include_trace)
        require(x.shape == y.shape and x.shape[1] <= max_seq_len, "invalid tensor width")
        n = max_seq_len - x.shape[1]
        return pad(x, (0, n), value=self.PAD_ID), pad(y, (0, n), value=-100)


@torch.inference_mode()
def generated_rows(model, tasks, codec):
    correct, ended, tokens = [], 0, 0
    for t in tasks:
        p = [codec.BOS_ID] + codec.encode_text(t.prompt.rstrip()+" ")
        require(len(p)+GENERATION <= model.max_seq_len, "generation would truncate prompt")
        gen, _ = model.generate_greedy(torch.tensor([p]), max_new_tokens=GENERATION,
                                      stop_token_id=codec.EOS_ID)
        seq = gen[0].tolist()
        eos = bool(seq) and seq[-1] == codec.EOS_ID
        # Do not let the decoder silently discard unexpected control tokens.
        valid = eos and all(32 <= v < 127 for v in seq[:-1])
        ended += int(eos)
        tokens += len(seq)
        correct.append(bool(valid and t.verify(codec.decode_ids(seq))))
    return correct, ended, tokens


def fresh(engine, split, domain, size, complexity=1, ood=False):
    # Reject exact/semantic collisions before registering a candidate. A fixed,
    # bounded deterministic scan uses IDs alone, never answers or model scores.
    panel = []
    for index in range(max(64, size*8)):
        task = engine.generate_one(domain, split=split, index=index,
                                   complexity=complexity, ood_structure=ood)
        if (task.semantic_id in engine.firewall._semantic_split or
                task.problem_id in engine.firewall._problem_split):
            continue
        engine.firewall.register(task)
        panel.append(task)
        if len(panel) == size:
            break
    require(len(panel) == size and len({t.semantic_id for t in panel}) == size, "panel dedup")
    return panel


def run():
    start = time.monotonic()
    isolation = assert_public_cpu_isolation()
    require(torch.get_num_threads() <= 2, "thread limit")
    torch.use_deterministic_algorithms(True)
    engine = CurriculumEngine(master_seed=262801)
    train = fresh(engine, "train", "trading", 48, 2)
    replay = fresh(engine, "train", "arithmetic", 24)
    for t in train:
        trading_trace(t)
    codec = MatchedContextCodec()
    admissions = {}
    for arm in ARMS:
        tasks = representations(train, arm)
        by_width = {}
        for width in (96, WIDTH):
            count = 0
            for t in tasks:
                try:
                    codec.encode_task(t, max_seq_len=width, include_trace=arm != "direct")
                    count += 1
                except ValueError:
                    pass
            by_width[str(width)] = count
        require(by_width[str(WIDTH)] == len(tasks), "training context overflow")
        admissions[arm] = by_width
    compiler = ArchitectureCompiler()
    spec = replace(compiler.registry.get_template("vincent-factory-synthetic-tiny"),
                   name="trading-context-public", max_seq_len=WIDTH)
    budget = ResourceBudget(max_steps_per_candidate=STEPS, max_training_tokens=STEPS*BATCH*WIDTH,
                            max_wall_seconds=90, max_ram_mib=2048)
    models, train_receipts, parents = {}, {}, []
    for seed in SEEDS:
        parent, _ = compiler.compile(spec, seed=seed)
        parents.append(parent)
        pin = model_state_digest(parent)
        for arm in ARMS:
            require(time.monotonic()-start < 210, "aggregate training wall limit")
            task_set = representations(train, arm)
            trainer = UnifiedTrainingOrchestrator(budget=budget, codec=codec)
            cfg = TrainingConfig(seed=seed, steps=STEPS, batch_size=BATCH,
                                 include_trace=arm!="direct", replay_ratio=.25)
            model, receipt = trainer.train_candidate(parent, task_set, cfg, replay_tasks=replay)
            require(receipt.steps_completed == STEPS and
                    receipt.tokens_processed == STEPS*BATCH*WIDTH, "unmatched training work")
            require(receipt.final_state_digest == model_state_digest(model) and
                    receipt.parent_state_digest == pin and model_state_digest(parent) == pin,
                    "candidate lineage or parent mutation")
            models[arm, seed] = model
            train_receipts[arm, seed] = receipt.to_dict()

    # Mint fresh public question cohorts only AFTER training; no results feed learning.
    hold = fresh(engine, "heldout", "trading", 12, 2)
    ood = fresh(engine, "heldout", "trading", 12, 3, True)
    retain = fresh(engine, "retention", "arithmetic", 8)
    panel = hold + ood
    exposure = {t.semantic_id for t in train+replay}
    all_eval = panel + retain
    require(len({t.semantic_id for t in all_eval}) == len(all_eval) and
            not exposure.intersection(t.semantic_id for t in all_eval), "semantic overlap")
    for t in panel:
        trading_trace(t)
    rows, retention, metrics = {}, {}, {}
    for arm in ("parent",)+ARMS:
        rows[arm], retention[arm] = [], []
        end_count = generated = 0
        for seed, parent in zip(SEEDS, parents):
            require(time.monotonic()-start < 300, "aggregate evaluation wall limit")
            model = parent if arm=="parent" else models[arm, seed]
            result, ended, tokens = generated_rows(model, panel, codec)
            rr, er, tr = generated_rows(model, retain, codec)
            rows[arm].append(result)
            retention[arm].append(rr)
            end_count += ended+er
            generated += tokens+tr
        metrics[arm] = {
            "accuracy": sum(map(sum, rows[arm]))/(len(SEEDS)*len(panel)),
            "id_accuracy": sum(sum(row[:len(hold)]) for row in rows[arm])/(len(SEEDS)*len(hold)),
            "ood_accuracy": sum(sum(row[len(hold):]) for row in rows[arm])/(len(SEEDS)*len(ood)),
            "retention_accuracy": sum(map(sum,retention[arm]))/(len(SEEDS)*len(retain)),
            "generated_tokens": generated, "eos_completed": end_count,
            "retention_lost": sum(a and not b for arow,brow in zip(retention["parent"],retention[arm])
                                  for a,b in zip(arow,brow)),
        }
        if arm!="parent":
            metrics[arm]["training"] = [train_receipts[arm,s] for s in SEEDS]
    # Predeclared primary compact intervention vs all necessary comparators.
    comparisons = {arm:paired_question_cluster_inference(rows[arm], rows["compact"]).to_dict()
                   for arm in ("parent", "direct", "full", "shuffled")}
    adjusted = holm_bonferroni([x["two_sided_signflip_p"] for x in comparisons.values()])
    for c,p in zip(comparisons.values(),adjusted):
        c["holm_p"] = p
    total = sum(x["tokens_processed"] for x in train_receipts.values())
    require(total == TOTAL_POSITIONS, "aggregate token budget mismatch")
    require(time.monotonic()-start < 330, "wall limit")
    return {
        "schema":"vincent-trading-context-public-v1", "scope":"public_synthetic_only",
        "actual_617m_training":False, "scientific_admission":False, "auto_promoted":False,
        "external_llm_api_used":False, "context_width":WIDTH, "generation_limit":GENERATION,
        "admissions":admissions, "training_questions":len(train), "primitive_replay_questions":len(replay),
        "distinct_questions":len(panel), "retention_questions":len(retain),
        "train_semantic_digest":stable_digest(sorted(exposure)),
        "eval_semantic_digest":stable_digest(sorted(t.semantic_id for t in all_eval)),
        "seeds":list(SEEDS), "total_processed_positions":total, "metrics":metrics,
        "comparisons":comparisons, "elapsed_seconds":round(time.monotonic()-start,4),
        "isolation":isolation, "interpretation":"development screen only; no promotion or private eligibility"
    }


if __name__ == "__main__":
    print("TRADING_CONTEXT_RECEIPT",json.dumps(run(),sort_keys=True,allow_nan=False),flush=True)
