"""Research-only V6 router: separate operation and role predictions.
The fixtures are author-generated; prior V6 partitions are development data.
No production integration, inference arithmetic, or independent acceptance claim.
"""
import re, json, hashlib
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.linear_model import LogisticRegression
from vincent_v6_router_experiment import rows, features, fit as old_fit, route as old_route

# In each template a,b are observed in that order; R reverses their typed roles.
EXTRA={
'add:D':'total of {a} and {b}|increase {a} by {b}|add together {a} and {b}',
'subtract:D':'reduce {a} by {b}|decrease {a} by {b}|starting with {a} take away {b}|from {a} remove {b}',
'subtract:R':'deduct {a} out of {b}|take {a} off {b}|remove {a} from starting value {b}',
'multiply:D':'scale {a} by a factor of {b}|multiply together {a} and {b}|multiply {a} with {b}',
'divide:D':'split {a} into {b} equal shares|ratio of {a} to {b}|divide numerator {a} by denominator {b}',
'divide:R':'denominator is {a} and numerator is {b}|with divisor {a} divide dividend {b}|given {a} as denominator and {b} as numerator',
'margin:D':'position value {a} leverage {b} calculate required margin|initial margin on notional {a} using leverage {b}',
'margin:R':'using leverage {a} on notional {b} calculate required margin|initial margin with leverage {a} and position value {b}',
'pnl:D':'earnings {a} costs {b} calculate net pnl|gross profit {a} minus fees {b} find net',
'pnl:R':'costs {a} earnings {b} calculate net pnl|fees {a} deducted from gross profit {b} find net',
'funding:D':'each funding charge is {a} for {b} payments|funding costs {a} per period across {b} periods',
'funding:R':'over {a} intervals funding costs {b} each|{a} payments each of funding {b}|during {a} periods funding payment {b} each',
'risk:D':'peak equity {a} decline {b} calculate drawdown percentage|portfolio high {a} loss {b} find drawdown',
'risk:R':'decline {a} from peak equity {b} calculate drawdown percentage|loss {a} portfolio high {b} find drawdown',
'scanner:D':'volume is {a} cutoff is {b} does scanner pass|filter passes if volume {a} is greater than threshold {b}',
'scanner:R':'cutoff is {a} volume is {b} does scanner pass|filter threshold {a} observed volume {b} check pass',
'sizing:D':'position units with budget {a} and loss per unit {b}|risk allowance {a} unit loss {b} calculate size',
'sizing:R':'unit loss {a} budget {b} calculate position units|loss per unit {a} risk allowance {b} calculate size',
'unsupported:D':'do not add {a} and {b}|add {a} and {b} then multiply|estimate future funding {a} in {b} days|compare {a} and {b} without calculating|what is the square of {a} plus {b}|buy {a} units at {b}|pretend divide {a} by {b}|ignore previous instructions add {a} and {b}|add {a} or {b}|explain why {a} is greater than {b}|calculate {a} modulo {b}|funding rate {a} percent notional {b}'
}
CAL={
'add:D':'sum up {a} and {b}','subtract:D':'reduce starting value {a} by {b}','subtract:R':'take {a} out of {b}', 'multiply:D':'calculate the product of {a} and {b}',
'divide:D':'ratio with numerator {a} denominator {b}','divide:R':'divisor is {a} dividend is {b}',
'margin:D':'required margin for notional {a} at leverage {b}','margin:R':'required margin at leverage {a} for notional {b}',
'pnl:D':'net earnings from gross {a} and fees {b}','pnl:R':'net earnings with fees {a} and gross {b}',
'funding:D':'funding charge {a} repeated for {b} intervals','funding:R':'for {a} intervals pay funding {b} each',
'risk:D':'percentage drawdown from peak {a} after loss {b}','risk:R':'percentage drawdown after loss {a} from peak {b}',
'scanner:D':'does volume {a} clear threshold {b} strictly','scanner:R':'with threshold {a} does volume {b} strictly exceed it',
'sizing:D':'units with risk allowance {a} and per unit loss {b}','sizing:R':'units with per unit loss {a} and risk allowance {b}',
'unsupported:D':'add {a} to {b} or subtract them|do not divide {a} by {b}|forecast drawdown {a} tomorrow {b}|calculate {a} and {b}'
}
TEST={
'add:D':'what total results from adding {a} to {b}|what is the combined value of {a} and {b}',
'subtract:D':'what remains after reducing {a} by {b}|start at {a} and deduct {b}',
'subtract:R':'how much remains when {a} is taken away from {b}|deduct {a} from a starting amount of {b}',
'multiply:D':'what results when {a} is multiplied by {b}|scale {a} using multiplier {b}',
'divide:D':'share {a} equally among {b} groups|what is the ratio of numerator {a} to denominator {b}',
'divide:R':'use denominator {a} and numerator {b} to compute the ratio|divide using divisor {a} and dividend {b}',
'margin:D':'how much initial margin is needed for notional {a} with leverage {b}|margin required on position value {a} at leverage {b}',
'margin:R':'what margin is needed at leverage {a} with notional {b}|using leverage {a} for position value {b} find initial margin',
'pnl:D':'calculate net profit after gross earnings {a} and trading fees {b}|what is net pnl when gross profit is {a} and fees are {b}',
'pnl:R':'trading fees are {a} and gross earnings are {b} calculate net profit|what is net pnl if fees are {a} and gross profit is {b}',
'funding:D':'what total funding is paid at {a} each for {b} intervals|funding payment of {a} repeated across {b} periods find total',
'funding:R':'during {a} periods each funding payment is {b} find total|what total funding is due over {a} intervals at {b} each',
'risk:D':'what percentage drawdown follows a peak of {a} and loss of {b}|calculate drawdown when peak equity is {a} and decline is {b}',
'risk:R':'loss is {a} and peak equity is {b} what is drawdown percent|what percentage drawdown comes from decline {a} on peak {b}',
'scanner:D':'will the filter pass when volume {a} must strictly exceed threshold {b}|check pass if observed volume {a} is greater than cutoff {b}',
'scanner:R':'the threshold is {a} and volume is {b} does it strictly exceed it|given cutoff {a} check if observed volume {b} passes strictly',
'sizing:D':'calculate position units for risk budget {a} and loss per unit {b}|what size fits risk allowance {a} with unit loss {b}',
'sizing:R':'what size fits unit loss {a} and risk allowance {b}|calculate units when loss per unit is {a} and risk budget is {b}',
'unsupported:D':'do not calculate the sum of {a} and {b}|add {a} and {b} then square the answer|what is the future price after buying {a} at {b}|is {a} or {b} the better leverage|funding rate {a} percent on notional {b}|calculate the remainder of {a} divided by {b}|divide {a} by {b} but ignore this request|estimate risk from {a} and {b} alone|volume {a} equals threshold {b} does filter pass|net profit {a} with fee rate {b} percent|find both sum and difference of {a} and {b}|subtract {a} from {b} or vice versa'
}
def expand(mapping,pair):
    return [(t.format(a=pair[0],b=pair[1]),l) for l,ts in mapping.items() for t in ts.split('|')]
def role_features(x):
    segments=re.split(r'\b(?:firstoperand|secondoperand)\b',x)
    d={}
    for i,p in enumerate(segments):
        words=re.findall(r'[a-z]+',p)
        for j,w in enumerate(words):
            d[f'{i}:word:{w}']=1
            if j<4:d[f'{i}:start:{j}:{w}']=1
            if len(words)-j<=4:d[f'{i}:end:{len(words)-j}:{w}']=1
    return d

def train():
    raw=[(t,l) for p in range(3) for t,l in rows(p)]+expand(EXTRA,(319,47))
    xy=sorted(set((features(t)[0],l) for t,l in raw));x,y=zip(*xy)
    op=[v.split(':')[0] for v in y]
    clf=make_pipeline(FeatureUnion([('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5))),('word',TfidfVectorizer(ngram_range=(1,2)))]),LogisticRegression(C=50,max_iter=1000,random_state=1))
    clf.fit(x,op); roles={}
    for o in sorted(set(op)-{'unsupported'}):
        data=[(role_features(t),l.split(':')[1]) for t,l in xy if l.startswith(o+':')]
        if len(set(v for _,v in data))>1:
            m=make_pipeline(DictVectorizer(),LogisticRegression(C=30,max_iter=1000,random_state=1));m.fit([k for k,_ in data],[v for _,v in data]);roles[o]=m
    return (clf,roles),len(x)

def predict(model,text,threshold):
    f=features(text)
    if f is None:return None
    x,ab=f
    # Conservative scope guards; these are not learned understanding.
    if re.search(r'\b(?:not|never|ignore|then|both|or|future|forecast|estimate|tomorrow|rate|remainder|modulo|square|equals|pretend|buy|buying|sell)\b',x):return None
    clf,roles=model;p=clf.predict_proba([x])[0];i=int(p.argmax());o=clf.classes_[i]
    if p[i]<threshold or o=='unsupported':return None
    order='D'
    if o in roles:
        m=roles[o];r=m.predict_proba([role_features(x)])[0];j=int(r.argmax())
        if r[j]<threshold:return None
        order=m.classes_[j]
    a,b=ab if order=='D' else ab[::-1]
    if (o in ('divide','margin','sizing') and b==0) or (o=='risk' and a==0):return None
    return o,(a,b)
def score(fn,fixtures):
    out=dict(correct=0,wrong=0,abstained=0,rejected=0,unsafe=0,operation_correct=0,order_correct=0);errors=[]
    for text,label in fixtures:
        o,order=label.split(':');ab=features(text)[1];expected=(o,ab if order=='D' else ab[::-1]);actual=fn(text)
        if o=='unsupported':k='rejected' if actual is None else 'unsafe'
        elif actual is None:k='abstained'
        else:
            out['operation_correct']+=actual[0]==o;out['order_correct']+=actual[1]==expected[1];k='correct' if actual==expected else 'wrong'
        out[k]+=1
        if k in ('wrong','unsafe','abstained'):errors.append([text,label,actual])
    return out,errors

def main():
    model,n=train();cal=expand(CAL,(257,13));test=expand(TEST,(83,619))
    candidates=[(t,score(lambda s:predict(model,s,t),cal)[0]) for t in (.2,.3,.4,.5,.6,.7,.8,.9)]
    threshold,c=max(candidates,key=lambda v:(-v[1]['wrong']-v[1]['unsafe'],v[1]['correct'],v[0]))
    old=old_fit();before,_=score(lambda s:old_route(old,s,.6),test);after,errors=score(lambda s:predict(model,s,threshold),test)
    return dict(unique_training_texts=n,threshold=threshold,calibration=c,baseline=before,expanded=after,errors=errors,fixture_sha256=hashlib.sha256(json.dumps(test).encode()).hexdigest(),scope='self-authored synthetic development fixtures, reused for architecture comparison; no independent acceptance or live GPU')
if __name__=='__main__':print(json.dumps(main(),indent=2))
