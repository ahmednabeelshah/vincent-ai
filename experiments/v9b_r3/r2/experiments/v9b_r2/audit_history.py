"""CPU-only subset of the public checkout audit. No weight access or model generation."""
import ast, json, math, hashlib, sys, random, zipfile, tempfile
from fractions import Fraction
from pathlib import Path
from gates import digest,INV,EVIDENCE,require,R1_DATA,R1_FILES
from curriculum import build
from native_probe import r1_texts
from reconstruct import sha, ARCHIVE

def audit(root,archive,tmp,inspect=None):
    pins=json.loads((EVIDENCE/"git_pins.json").read_text())
    require(sha(archive)==ARCHIVE and all(sha(root/k)==v for k,v in pins.items()),"dependency changed")
    prefix="Vincent_V9B_R1/experiments/v9b_programs/"
    with zipfile.ZipFile(archive) as z:
        for f in ("panels","challenge","second_language","learner","screen","compare","context","holdout"):
            (tmp/(f+".py")).write_bytes(z.read(prefix+f+".py"))
    sys.path[:0]=[str(tmp),str(root)]
    from vincent.neural_fusion.arithmetic_continuation import curriculum
    from vincent.neural_fusion.structured_arithmetic import make_curriculum
    from vincent.neural_fusion.vincent_native.generated_references import round_4
    from vincent.neural_fusion.build_trading_corpus import normalized,digest as old_hash
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from compare import dataset,learn,measure,lexical
    # Isolate only the pure builders from pinned source with heavy training imports.
    def extract(module,functions,env):
        p=root/"vincent/neural_fusion"/(module+".py")
        tree=ast.parse(p.read_bytes())
        tree.body=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name in functions)
                   or (isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None)=="FAMILIES")]
        exec(compile(tree,str(p),"exec"),env)
        return env
    env=dict(math=math,json=json,hashlib=hashlib,random=random,Fraction=Fraction,round_4=round_4,
             normalized=normalized,digest=old_hash,curriculum=curriculum,make_curriculum=make_curriculum,
             __package__="vincent.neural_fusion")
    g=extract("paired_checkpoint_eval",{"canonical_hash","fresh_tasks","build_panels"},env.copy())
    tasks,meta=g["build_panels"]([],[])
    require(len(tasks)==176 and meta["task_sha256"]==INV["blocked_panel"],"panel digest")
    extra=extract("v8_progressive",{"training_rows","sha"},env.copy())["training_rows"]()
    past=[q["prompt"] for q in tasks]
    past.extend(r["messages"][0]["content"] for r in curriculum()[0]+make_curriculum()[0]+extra)
    class Prompts:
        def encode_chat(self,messages,**kwargs):
            return messages[0]["content"]
    past.extend(extract("v9_retention",{"traces"},env.copy())["traces"](Prompts(),[]))
    # Only construct the 24 public exclusion prompts. Stop before generation.
    tree=ast.parse((root/"vincent/neural_fusion/v9_retention.py").read_text())
    fn=next(n for n in tree.body if getattr(n,"name","")=="transfer")
    end=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and getattr(n.targets[0],"id","")=="prompts")
    fn.body=[n for n in fn.body[:end+1] if not isinstance(n,ast.ImportFrom)]+[ast.parse("return prompts").body[0]]
    tree.body=[fn]
    exec(compile(ast.fix_missing_locations(tree),"transfer-builder","exec"),env)
    transfer=env["transfer"](None,None,[])
    require(len(transfer)==24,"old transfer count")
    past.extend(transfer)
    r1=list(r1_texts()); past.extend(r1)
    data=build(past)
    if inspect: inspect(tasks,past,data,extract,env)
    r1_data=dataset()
    require(digest(r1_data)==R1_DATA,"R1 data")
    train,groups,negative,*_=r1_data
    model,_=learn(train,"paired",41,lexical)
    r=measure(model,groups,negative)
    tok=VincentNeutralTokenizer([])
    sizes=[]
    for bank in data.values():
        for x in bank:
            answers=["ANSWER: "+str(x["answer"])]
            if "trace" in x: answers.append(x["trace"])
            for answer in answers:
                item=tok.encode_chat([dict(role="user",content=x["prompt"]),dict(role="assistant",content=answer)],max_length=192)
                require(item and tok.decode(item["input_ids"][item["prompt_tokens"]:-2])==answer,"chat boundary")
                sizes.append(len(item["input_ids"]))
    return dict(fixed=meta["task_sha256"],fixed_count=len(tasks),old_transfer=len(transfer),
                public_exclusions=len(past),r1_questions=len(r1),r1_lexical={k:v for k,v in r.items() if k!="mask"},
                byte_only_chat_cases=len(sizes),max_length=max(sizes),masked_or_near_collisions=0,
                private_corpus_checked=False,model_evaluated=False,development_sha256=digest(data))

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as t:
        print(json.dumps(audit(Path(sys.argv[1]).resolve(),Path(sys.argv[2]),Path(t)),indent=2,sort_keys=True))
