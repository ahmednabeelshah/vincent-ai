"""Bounded CLI. No external inference service or exchange access."""
from pathlib import Path
import argparse
import json
import re

from vincent.factory.contracts import require, stable_digest
from .campaign import persist
from .discovery import matrix, predict
from .engine import encode, train, export
from .language import execute

WEIGHTS = Path(__file__).with_name("weights")


def read(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 2**20,
            "expected a small regular JSON file")
    return json.loads(path.read_text())


def learn(request, root, limit=96):
    require(isinstance(request,dict) and set(request)=={"name","columns","train","dev"},"schema")
    name = request["name"]
    cols = request["columns"]
    require(isinstance(name,str) and re.fullmatch("[a-z][a-z0-9_]{0,39}",name),"task name")
    require(isinstance(cols,list) and 1<=len(cols)<=8 and all(
        isinstance(c,str) and re.fullmatch("[a-z][a-z0-9_]{0,39}",c) for c in cols)
        and len(set(cols))==len(cols),"columns")
    for split in ("train","dev"):
        rows = request[split]
        require(isinstance(rows,list) and all(isinstance(row,list) and len(row)==2
            and isinstance(row[0],list) and len(row[0])==len(cols) for row in rows),"input shape")
    key = stable_digest(request)
    target = Path(root)/key
    target.mkdir(parents=True,exist_ok=True)
    head,state = train(target/"research.sqlite",{name:(request["train"],request["dev"])},525313,limit=limit)
    result = dict(task=name,request=key,head=head,frozen=state["frozen"],events=len(state["events"]))
    if state["frozen"]:
        solved = state["events"][-1]["solved_dev"]
        persist(target/"research.json",export(state))
        result.update(dev_exact=solved, status="exploratory" if solved else "hold")
        if solved:
            persist(target/"skills.json",dict(scope="unverified_development",columns={name:cols},
                    models={name:state["skills"][name]["model"]}))
    persist(target/"status.json",result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action",required=True)
    learn_cmd = sub.add_parser("learn")
    learn_cmd.add_argument("request",type=Path)
    learn_cmd.add_argument("--output",type=Path,default=Path("vincent-work"))
    learn_cmd.add_argument("--limit",type=int,choices=range(1,97),default=96)
    calc = sub.add_parser("predict")
    calc.add_argument("task")
    calc.add_argument("values",type=json.loads)
    calc.add_argument("--skills",type=Path,default=WEIGHTS/"skills.json")
    command = sub.add_parser("sequence")
    command.add_argument("text")
    command.add_argument("values",type=json.loads)
    args = ap.parse_args()
    if args.action=="learn":
        result = learn(read(args.request),args.output,args.limit)
    elif args.action=="predict":
        bundle = read(args.skills)
        cols = bundle["columns"][args.task]
        require(isinstance(args.values,dict) and set(args.values)==set(cols),"expected "+str(cols))
        x = matrix([[args.values[c] for c in cols]])
        result = dict(scope=bundle["scope"],value=predict(bundle["models"][args.task],x).item())
    else:
        result = execute(read(WEIGHTS/"language.json"),args.text,args.values)
    print(encode(result))


if __name__ == "__main__":
    main()
