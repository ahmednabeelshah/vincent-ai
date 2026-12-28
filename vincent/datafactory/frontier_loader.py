"""Load frontier batch JSONL into native-training texts."""
from __future__ import annotations
import json, re
from pathlib import Path
def _text(row):
    for k in ('text','training_text','content'):
        if isinstance(row.get(k),str) and row[k].strip(): return row[k]
    parts=[]
    for k in ('prompt','question','instruction','input','answer','response','output','solution'):
        if isinstance(row.get(k),str) and row[k].strip(): parts.append(row[k])
    if parts: return '\n\n'.join(parts)
    msgs=row.get('messages')
    if isinstance(msgs,list):
        return '\n'.join(str(m.get('content','')) for m in msgs if isinstance(m,dict)).strip()
    return ''
def load_frontier_texts(directory,limit=None):
    files=sorted(Path(directory).glob('batch_*.jsonl'),key=lambda p:int(re.search(r'(\d+)',p.stem).group(1)))
    texts=[]; rows=0
    for f in files:
        for line in f.read_text().splitlines():
            if not line.strip(): continue
            rows+=1; t=_text(json.loads(line))
            if t: texts.append(t)
            if limit and len(texts)>=limit: break
        if limit and len(texts)>=limit: break
    return texts,{'files':len(files),'rows':rows,'consumed':len(texts)}
