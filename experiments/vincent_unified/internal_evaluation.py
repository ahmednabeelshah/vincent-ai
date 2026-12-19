"""General-purpose, internal development evaluation. No model training."""
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import random
import re

SCHEMA = "vincent-internal-evaluation-v1"
DECODE = {"temperature": 0.0, "max_new_tokens": 8, "batch_size": 2}
SKILLS = ("arithmetic", "logic", "instruction", "trading")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Task:
    id: str
    skill: str
    split: str
    semantic: str
    prompt: str
    answer: str
    kind: str


def build_tasks(seed, per_skill=6):
    """Use a fresh private seed after candidate freeze for new paired panels.

    Public seed runs are development diagnostics. Paraphrase/semantic overlap
    with unknown historical corpora cannot be ruled out by this generator.
    """
    if type(seed) is not int or not 0 <= seed < 2**128 or not 4 <= per_skill <= 16:
        raise ValueError("bounded evaluation seed and size required")
    rng = random.Random(seed)
    tasks = []
    for skill in SKILLS:
        for i in range(per_skill):
            split = "retention" if i >= per_skill - 2 else "development"
            # Separate operand ranges and canonical semantics across splits.
            lower = 10 if split == "development" else 200
            a, b = rng.sample(range(lower + i*20, lower + i*20+20), 2)
            c = rng.randrange(2, 10)
            pattern = i % 4
            kind = "integer"
            if skill == "arithmetic":
                if pattern == 0:
                    prompt, answer, sem = f"What is {a} plus {b}?", a+b, ("add", min(a,b), max(a,b))
                elif pattern == 1:
                    prompt, answer, sem = f"What is {a} minus {b}?", a-b, ("sub",a,b)
                elif pattern == 2:
                    prompt, answer, sem = f"Compute {a} times {c}.", a*c, ("mul", min(a,c), max(a,c))
                else:
                    prompt, answer, sem = f"Compute {a*c} divided by {c}.", a, ("div",a*c,c)
            elif skill == "logic":
                kind = "literal"
                if pattern == 0:
                    prompt, answer, sem = f"Is {a} greater than {b}? Answer Y or N.", "Y" if a>b else "N", ("gt",a,b)
                elif pattern == 1:
                    b = a if i % 3 == 1 else b
                    prompt, answer, sem = f"Are {a} and {b} equal? Answer Y or N.", "Y" if a==b else "N", ("eq",min(a,b),max(a,b))
                elif pattern == 2:
                    prompt, answer, sem = f"Is {a} even? Answer Y or N.", "Y" if a%2==0 else "N", ("even",a)
                else:
                    prompt, answer, sem = f"If X={a} and Y={b}, is X smaller than Y? Answer Y or N.", "Y" if a<b else "N", ("gt",b,a)
            elif skill == "instruction":
                kind = "literal"
                # Random short strings prevent a fixed answer exploiting the template.
                alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ"
                word = "".join(rng.sample(alphabet, 4))
                if pattern == 0:
                    prompt, answer, sem = f"Copy exactly: {word}.", word, ("copy",word)
                elif pattern == 1:
                    prompt, answer, sem = f"Give only the last letter of {word}.", word[-1], ("last",word)
                elif pattern == 2:
                    prompt, answer, sem = f"Give only the first letter of {word}.", word[0], ("first",word)
                else:
                    prompt, answer, sem = f"Reverse the letters of {word}.", word[::-1], ("reverse",word)
            else:
                if pattern == 0:
                    prompt, answer, sem = f"Paper trade: long 1 unit, entry {a}, exit {b}, total fee {c}. Net PnL?", b-a-c, ("long",a,b,c)
                elif pattern == 1:
                    prompt, answer, sem = f"Paper trade: short 1 unit, entry {a}, exit {b}, total fee {c}. Net PnL?", a-b-c, ("short",a,b,c)
                elif pattern == 2:
                    prompt, answer, sem = f"Fictional position: notional {a*c}, leverage {c}x. Initial margin (ignore fees)?", a, ("margin",a*c,c)
                else:
                    prompt, answer, sem = f"Paper trade gross profit {a}, fee {c} per fill, 2 fills. Net profit?", a-2*c, ("fee",a,c,2)
            prompt += " Reply with only the final answer."
            semantic = digest([skill,sem])
            ident = digest([SCHEMA,skill,split,prompt])
            tasks.append(Task(ident,skill,split,semantic,prompt,str(answer),kind))
    validate_tasks(tasks)
    return tasks


def validate_tasks(tasks):
    if not tasks or len(tasks)>64:
        raise ValueError("panel size invalid")
    for field in ("id","semantic","prompt"):
        if len({getattr(t,field) for t in tasks})!=len(tasks):
            raise ValueError("duplicate evaluation "+field)
    if any(t.skill not in SKILLS or t.split not in ("development","retention")
           or t.kind not in ("integer","literal") for t in tasks):
        raise ValueError("unknown evaluation task")


def panel_id(tasks):
    validate_tasks(tasks)
    return digest([asdict(t) for t in tasks])


def prompt_panel(tasks):
    """Export prompts and identities to an inference adapter, never answers."""
    return {"schema":SCHEMA,"panel_sha256":panel_id(tasks),"decode":dict(DECODE),
            "tasks":[{"id":t.id,"prompt":t.prompt} for t in tasks]}


def correct(task, text):
    """One complete answer, integer or case-sensitive literal; no substring matches."""
    if not isinstance(text,str) or len(text)>256:return False
    text=text.strip()
    if text.startswith("ANSWER:"):
        text=text[len("ANSWER:"):].strip()
    if task.kind=="integer":
        if not re.fullmatch(r"[+-]?\d{1,12}",text,flags=re.ASCII):return False
        return int(text)==int(task.answer)
    return text==task.answer


def score_outputs(tasks, outputs, *, model_sha256, ce=None):
    """Require one explicit ID per completion, even for a malformed output."""
    validate_tasks(tasks)
    if not isinstance(model_sha256,str) or not re.fullmatch("[a-f0-9]{64}",model_sha256):
        raise ValueError("immutable model identifier required")
    if len(outputs)!=len(tasks) or len({o["id"] for o in outputs})!=len(tasks):
        raise ValueError("incomplete or duplicate generation")
    by_id={o["id"]:o for o in outputs}
    if set(by_id)!={t.id for t in tasks}:raise ValueError("mismatched task identities")
    rows=[]
    for task in tasks:
        out=by_id[task.id]
        if set(out)!={"id","text","terminated"} or type(out["terminated"]) is not bool or not isinstance(out["text"],str):
            raise ValueError("invalid generation record")
        answer_ok=correct(task,out["text"])
        rows.append(dict(id=task.id,skill=task.skill,split=task.split,
                         answer_correct=answer_ok,terminated=out["terminated"],
                         correct=answer_ok and out["terminated"]))
    if ce is not None:
        if not isinstance(ce,dict) or set(ce)!={"ce","supervised_tokens"} or type(ce["supervised_tokens"]) is not int or ce["supervised_tokens"]<1 or not math.isfinite(ce["ce"]) or ce["ce"]<0:
            raise ValueError("invalid CE")
    return dict(schema=SCHEMA,panel_sha256=panel_id(tasks),decode=dict(DECODE),model_sha256=model_sha256,rows=rows,validation_ce=ce)


def groups(rows):
    def totals(rs):
        n=len(rs)
        return dict(tested=n,correct=sum(r["correct"] for r in rs),
                    answer_correct=sum(r["answer_correct"] for r in rs),
                    terminated=sum(r["terminated"] for r in rs))
    return dict(overall=totals(rows),
                skills={s:totals([r for r in rows if r["skill"]==s]) for s in SKILLS},
                splits={s:totals([r for r in rows if r["split"]==s]) for s in ("development","retention")})


def validate_result(tasks, result):
    if result.get("schema")!=SCHEMA or result.get("panel_sha256")!=panel_id(tasks) or result.get("decode")!=DECODE:
        raise ValueError("unmatched panel or decoding")
    if not re.fullmatch("[a-f0-9]{64}",result.get("model_sha256","")):
        raise ValueError("missing model identity")
    rows=result["rows"]
    by_id={r["id"]:r for r in rows}
    if len(rows)!=len(tasks) or len(by_id)!=len(tasks) or set(by_id)!={t.id for t in tasks}:
        raise ValueError("invalid result coverage")
    for t in tasks:
        r=by_id[t.id]
        if (r["skill"],r["split"])!=(t.skill,t.split) or any(type(r[k]) is not bool for k in ("answer_correct","terminated","correct")) or r["correct"]!=(r["answer_correct"] and r["terminated"]):
            raise ValueError("invalid result row")
    return by_id


def compare(tasks, baseline, candidate):
    a=validate_result(tasks,baseline);b=validate_result(tasks,candidate)
    wins=Counter();losses=Counter()
    for t in tasks:
        x,y=a[t.id]["correct"],b[t.id]["correct"]
        labels=("overall",t.skill,t.split)
        if y and not x:wins.update(labels)
        if x and not y:losses.update(labels)
    labels=("overall",*SKILLS,"development","retention")
    paired={s:dict(wins=wins[s],regressions=losses[s]) for s in labels}
    return dict(schema=SCHEMA,panel_sha256=panel_id(tasks),decode=dict(DECODE),
                baseline_model=baseline["model_sha256"],candidate_model=candidate["model_sha256"],
                baseline=groups(baseline["rows"]),candidate=groups(candidate["rows"]),
                baseline_ce=baseline["validation_ce"],candidate_ce=candidate["validation_ce"],
                paired=paired,
                exploratory_improvement=wins["development"]>0 and losses["overall"]==0,
                statistical_acceptance=False,promotion_allowed=False)
