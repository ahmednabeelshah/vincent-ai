"""Fixed, previously unused engineering canaries. No learning or accuracy claim."""
from experiments.v9b_round5.curriculum import make_row
from experiments.v9b_engine.resources import require


def cases(tok):
    rows = []
    for i,(word,count) in enumerate((('iris',6),('fern',16),('reed',26))):
        prompt = 'R8 scratch parity '+str(i)+' | '+(word+' ')*count
        item = dict(id='r8-scratch-'+word,provenance=dict(split='train',
                    source_kind='synthetic_reference'),messages=[
                    dict(role='user',content=prompt),
                    dict(role='assistant',content='ANSWER: '+str(count))])
        row = make_row(tok,item,256)
        require(row and row.split=='train','complete row required')
        rows.append(row)
    panel = [dict(id=i,prompt=f'R8 check {word} | return {number}.',expected=str(number))
             for i,(word,number) in enumerate((('elmwood',29),('briar',53),('acacia',107)))]
    return rows,panel
