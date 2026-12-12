"""Local extended-context CLI. Source text is not sent to AWS until run."""
import argparse,json
from pathlib import Path
from .context_index import ContextIndex
from .extended import Extended
from .engine import Blocked,Uncertain
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--db",default=str(Path.home()/".vincent_aws_unified.sqlite3"))
    p.add_argument("--config",default=str(Path.home()/".vincent_aws_budget.json"))
    s=p.add_subparsers(dest="command",required=True)
    q=s.add_parser("ingest");q.add_argument("scope");q.add_argument("file")
    q=s.add_parser("inventory");q.add_argument("scope")
    q=s.add_parser("search");q.add_argument("scope");q.add_argument("question")
    q=s.add_parser("create");q.add_argument("scope");q.add_argument("question");q.add_argument("--mode",choices=["retrieve","fusion","scan"],default="fusion")
    q=s.add_parser("run");q.add_argument("task");q.add_argument("--steps",type=int,default=8);q.add_argument("--confirm-credit-use",action="store_true")
    q=s.add_parser("show");q.add_argument("task")
    q=s.add_parser("node");q.add_argument("task");q.add_argument("level",type=int);q.add_argument("ordinal",type=int)
    a=p.parse_args()
    if a.command in ("ingest","inventory","search"):
        i=ContextIndex(a.db)
        if a.command=="ingest":out={"source":i.ingest_file(a.scope,a.file)}
        elif a.command=="inventory":out=i.inventory(a.scope)
        else:out=i.search(a.scope,a.question)
    else:
        cfg=json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
        e=Extended(a.db,cfg)
        if a.command=="create":out={"task":e.create(a.scope,a.question,a.mode)}
        elif a.command=="show":out=e.show(a.task)
        elif a.command=="node":out=e.nodes(e.show(a.task),a.level,a.ordinal,1)
        else:
            if not a.confirm_credit_use:raise Blocked("Explicit --confirm-credit-use required")
            out=e.run(a.task,a.steps)
    print(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=="__main__":
    try:main()
    except (Blocked,Uncertain) as e:raise SystemExit(str(e)) from None
