"""Recount duplicates in frontier batches under explicit definitions."""
import json,re,sys,hashlib
from collections import Counter
from pathlib import Path
d=Path(sys.argv[1] if len(sys.argv)>1 else 'data/frontier')
files=sorted(d.glob('batch_*.jsonl'))
def norm(s): return re.sub(r'\s+',' ',str(s or '').strip().lower())
def dupes(keys):
    c=Counter(keys); return {'unique':len(c),'duplicate_rows':sum(v-1 for v in c.values() if v>1),'duplicate_keys':sum(1 for v in c.values() if v>1)}
exact=[];prompt=[];pair=[];rows=0;per={}
for f in files:
    n=0
    for line in f.read_text().splitlines():
        if not line.strip(): continue
        rows+=1;n+=1;r=json.loads(line)
        exact.append(hashlib.sha256(line.encode()).hexdigest())
        p=norm(r.get('prompt') or r.get('problem') or r.get('question') or r.get('instruction') or r.get('text'))
        a=norm(r.get('answer') or r.get('final_answer') or r.get('response') or r.get('output') or r.get('solution'))
        prompt.append(hashlib.sha256(p.encode()).hexdigest())
        pair.append(hashlib.sha256((p+'\x00'+a).encode()).hexdigest())
    per[f.name]=n
print(json.dumps({'files':len(files),'rows':rows,'per_file_min':min(per.values()) if per else 0,'per_file_max':max(per.values()) if per else 0,'exact_line':dupes(exact),'normalized_prompt':dupes(prompt),'normalized_prompt_answer':dupes(pair)},indent=2))
