"""Compute the prespecified larger-task comparison separately from the original series."""
import json,sys
from pathlib import Path
from experiments.v9b_next.common import check,digest
from .compare import summarize
from .replicate import FRESH,rows,MODES

def compare(root):
    train,held=rows(True),rows(False)
    trials={s:json.loads((root/f'repeat-{s}.json').read_text()) for s in FRESH}
    for v in trials.values():
        check(v['split']==digest([r.prompt for r in train+held]) and
              all(v[m]['intervention']['self']==v[m]['intervention']['earlier'] for m in MODES),
              'unverified replication')
    result=summarize(held,trials,'cross',['within','shuffle'],'novel',['novel'],seeds=FRESH)
    result['competent']=all(v['cross']['fit']['correct']>=.9*len(train) and
                            v['cross']['novel']['correct']>=.8*len(held) for v in trials.values())
    result['replicated']=result['competent'] and result['screen_pass']
    return result

if __name__=='__main__':
    root=Path(sys.argv[1])
    result=compare(root)
    print(result['replicated'],result['contrasts'])
    with (root/'replication.json').open('x') as f:
        json.dump(result,f,sort_keys=True,allow_nan=False)
