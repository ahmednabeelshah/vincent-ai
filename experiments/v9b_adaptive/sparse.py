"""Check sparse routing on every development row, not just the timing batch."""
from pathlib import Path
import json
import sys
from experiments.v9b_next.common import cpu, check
from experiments.v9b_learn.native import fingerprint
from . import feedback, refine
from .worlds import panel, fold
from .mixed import mixed
from .measure import grade, lost


def stress(root,seed,k):
    m = refine.load(root,seed,'decorrelate')
    f = fold(seed)
    grades = json.loads((root/f'transfer-{seed}-decorrelate.json').read_text())
    check(grades['state']==fingerprint(m), 'unmatched parent')
    grades.update(json.loads((root/f'mixed-{seed}-decorrelate.json').read_text()))
    result = {}
    for key in ('old','single','joint','deep','2','4'):
        rows = mixed(f,int(key)) if key.isdigit() else panel(key,f)
        ref = grades[key]
        trial = grade(m,rows,feedback.Memory(sparse=k),feedback.recurrent)
        check(trial['bank_tokens']*9 == k*ref['bank_tokens'], 'skipped work')
        result[key] = dict(measured=trial,exact=trial['raw']==ref['raw'],
                           lost=lost(ref,trial),wins=lost(trial,ref))
    with (root/f'sparse-{seed}-{k}.json').open('x') as file:
        json.dump(result,file,allow_nan=False)
    print(seed,k,[(v['exact'],v['lost'],v['wins']) for v in result.values()],flush=True)


if __name__ == '__main__':
    cpu()
    stress(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
