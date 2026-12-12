"""Run locally: python -m vincent.aws_unified.cli --help."""
import argparse,json
from pathlib import Path
from .engine import REGISTRY,Store,Engine,Blocked,Uncertain

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--db",default=str(Path.home()/".vincent_aws_unified.sqlite3"))
    p.add_argument("--config",default=str(Path.home()/".vincent_aws_budget.json"))
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("models")
    sub.add_parser("usage")
    sub.add_parser("template")
    q=sub.add_parser("create");q.add_argument("plan")
    q=sub.add_parser("show");q.add_argument("task")
    q=sub.add_parser("run");q.add_argument("task");q.add_argument("--segments",type=int,default=8);q.add_argument("--confirm-credit-use",action="store_true")
    a=p.parse_args()
    if a.command=="models":print(json.dumps(list(REGISTRY.values()),indent=2));return
    if a.command=="template":
        print(json.dumps({"budget_usd":0,"total_token_budget":0,"models":{m:{"input_usd_per_million":None,"output_usd_per_million":None} for m in REGISTRY}},indent=2));return
    s=Store(a.db)
    if a.command=="usage":print(json.dumps(s.usage(),indent=2));return
    if a.command=="show":print(json.dumps(s.load(a.task),indent=2,ensure_ascii=False));return
    cfg=json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    e=Engine(s,cfg)
    if a.command=="create":
        plan=json.loads(Path(a.plan).read_text(encoding="utf-8-sig"));print(e.create(plan["goal"],plan["steps"]));return
    if not a.confirm_credit_use:raise Blocked("Explicit --confirm-credit-use required")
    print(json.dumps(e.run(a.task,a.segments),indent=2,ensure_ascii=False))
if __name__=="__main__":
    try:main()
    except (Blocked,Uncertain) as e:raise SystemExit(str(e)) from None
