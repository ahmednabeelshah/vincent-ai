"""Free CPU model-backed review-only coding helper.

Only a fixed public task is sent to the pinned local model. Generated source
is data, statically parsed, never executed, committed or deployed by this job.
No inference API, private model, credential, checkpoint or provider access.
"""
import argparse
import ast
import hashlib
import json
import os
import re
from pathlib import Path

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
TASK = {
    "version": 1,
    "id": "independent-cpu-serving-comparison",
    "evidence_run": 554421616622376,
    "description": "Generate Python code for an independent CPU-serving latency comparison, not a training experiment. Write exactly one pure function compare_cpu_samples(parent_ms, candidate_ms) which takes equal nonempty lists of positive finite milliseconds, returns median parent/candidate latency and speedup ratio, rejects invalid data and does not mutate inputs. Use only Python builtins, no imports or I/O. Output code only.",
    "owner": "controller",
    "scope": "PUBLIC_NUMERIC_ONLY",
}
MAX_CHARS = 8000


def task_id():
    return hashlib.sha256(json.dumps({"task": TASK, "model": MODEL, "revision": REVISION},
                        sort_keys=True).encode()).hexdigest()


def parse_source(raw):
    if not isinstance(raw, str) or len(raw) > MAX_CHARS:
        raise ValueError("invalid model output")
    code = raw.strip()
    fenced = re.fullmatch(r"```(?:python)?\s*\n(.*?)\n```", code, re.S)
    if fenced:
        code = fenced.group(1).strip()
    tree = ast.parse(code, mode="exec")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("expected one pure helper")
    func = tree.body[0]
    if func.name != "compare_cpu_samples" or [a.arg for a in func.args.args] != ["parent_ms", "candidate_ms"] or func.decorator_list:
        raise ValueError("unexpected function")
    forbidden = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Attribute,
                 ast.With, ast.AsyncWith, ast.ClassDef, ast.Lambda, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if isinstance(node, forbidden):
            raise ValueError("unsafe review candidate")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("dunder access")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or
            node.func.id not in {"len", "sorted", "sum", "min", "max", "all", "any",
                                 "float", "int", "isinstance", "ValueError", "abs",
                                 "range", "enumerate", "zip", "list", "tuple", "type"}):
            raise ValueError("unapproved call")
    # Static compilation verifies syntax only, not semantic correctness or safety.
    compile(tree, "<model-proposal>", "exec")
    return code + "\n"


def proposal(raw):
    try:
        code = parse_source(raw)
    except (ValueError, SyntaxError, TypeError):
        return result("MODEL_OUTPUT_REJECTED")
    return result("MODEL_SOURCE_GENERATED_REVIEW_REQUIRED", code)


def result(state, code=None):
    out = {"schema": 1, "task_id": task_id(), "model": MODEL, "revision": REVISION,
           "state": state, "source": code, "source_sha256": None,
           "native_model": False, "paid_api": False, "executed": False,
           "approval": False, "promotion_authorized": False}
    if code is not None:
        out["source_sha256"] = hashlib.sha256(code.encode()).hexdigest()
    return out


def validate_receipt(r):
    try:
        if r["task_id"] != task_id() or r["model"] != MODEL or r["revision"] != REVISION:
            return False
        if r["state"] == "MODEL_SOURCE_GENERATED_REVIEW_REQUIRED":
            return r == proposal(r["source"])
        return r["state"] in ("MODEL_OUTPUT_REJECTED", "MODEL_UNAVAILABLE") and r == result(r["state"])
    except (ValueError, KeyError, TypeError):
        return False


def prior_receipt(api):
    """Recover already attempted task from the existing owned issue. Never infer
    authorization from issue text; malformed/closed issue refuses generation.
    """
    from scripts import vincent_controller as C
    issue = api.get("/issues/8")
    body = issue.get("body", "")
    if issue.get("title") != C.TITLE or issue.get("state") != "open" or not body.startswith(C.MARKER):
        raise ValueError("owner queue unavailable")
    if len(body) > 60000 or body.count("```json\n") != 1:
        raise ValueError("invalid queue")
    data = json.loads(body.split("```json\n", 1)[1].split("\n```", 1)[0])
    item = data.get("model_coding")
    if item and validate_receipt(item):
        return item
    return None


def generate():
    # No arbitrary remote model code and no inference service; CPU only.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False, token=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False,
        use_safetensors=True, torch_dtype=torch.float32, low_cpu_mem_usage=True, token=False).eval()
    if next(model.parameters()).device.type != "cpu":
        raise RuntimeError("CPU required")
    prompt = tokenizer.apply_chat_template([{"role": "system", "content": "You produce reviewable Python source. Do not use tools or execute source."},
        {"role": "user", "content": TASK["description"]}], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=384, do_sample=False)
    text = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return proposal(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--generate", action="store_true")
    p.add_argument("--output", default="/tmp/vincent-model-proposal.json")
    args = p.parse_args()
    if args.prepare:
        from scripts.vincent_autonomy import RetryingGitHub
        existing = prior_receipt(RetryingGitHub(os.environ.get("GITHUB_TOKEN")))
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write("needed=" + str(existing is None).lower() + "\n")
        return
    if not args.generate:
        p.error("choose prepare or generate")
    try:
        r = generate()
    except Exception:
        r = result("MODEL_UNAVAILABLE")
    Path(args.output).write_text(json.dumps(r, sort_keys=True)+"\n", encoding="utf-8")
    print(json.dumps(r, sort_keys=True))


if __name__ == "__main__":
    main()
