"""Exploratory learned operation/order router; no inference execution or promotion.
The test split was inspected during prior design iterations; it is not a blind holdout.
Number variants share templates; scores are not independent generalization evidence.
"""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction import DictVectorizer

# Three disjoint paraphrase partitions. Each number marker denotes operand order.
# R = reverse the two observed operands, D = direct.
TEMPLATES = {
 "add:D": ("add {a} and {b}|sum {a} plus {b}|combine {a} with {b}", "what is {a} plus {b}", "find the sum of {a} and {b}"),
 "subtract:D": ("{a} minus {b}|subtract {a} by {b}|difference of {a} less {b}", "what is {a} minus {b}", "find {a} less {b}"),
 "subtract:R": ("subtract {a} from {b}|take {a} away from {b}|deduct {a} from {b}", "remove {a} from {b}", "subtract {a} off {b}"),
 "multiply:D": ("multiply {a} by {b}|product of {a} and {b}|{a} times {b}", "what is {a} multiplied by {b}", "find the product of {a} with {b}"),
 "divide:D": ("divide {a} by {b}|quotient of {a} over {b}|{a} divided by {b}", "calculate {a} divided by {b}", "find the quotient of {a} and {b}"),
 "divide:R": ("divide by {a} starting with {b}|denominator {a} numerator {b}|divisor {a} dividend {b}", "with denominator {a} and numerator {b} find ratio", "given divisor {a} and dividend {b} find quotient"),
 "margin:D": ("notional {a} leverage {b} find margin|margin for notional {a} with leverage {b}|compute initial margin on {a} at leverage {b}", "initial margin with notional {a} and leverage {b}", "find margin for position notional {a} and leverage {b}"),
 "margin:R": ("leverage {a} notional {b} find margin|margin with leverage {a} on notional {b}|initial margin leverage {a} position notional {b}", "initial margin at leverage {a} for notional {b}", "find margin given leverage {a} and notional {b}"),
 "pnl:D": ("gross {a} fees {b} find net pnl|net profit from gross {a} less fees {b}|compute pnl with earnings {a} fees {b}", "net pnl given gross {a} and fees {b}", "find net profit with gross {a} and fees {b}"),
 "pnl:R": ("fees {a} gross {b} find net pnl|net profit with fees {a} and gross {b}|compute pnl paying fees {a} from earnings {b}", "net pnl with fees {a} and gross {b}", "find net profit given fees {a} and gross {b}"),
 "funding:D": ("funding payment {a} for {b} intervals|total funding {a} per interval over {b} intervals|compute funding payment {a} across {b} periods", "total funding of {a} each interval for {b} intervals", "find total funding at payment {a} for {b} periods"),
 "risk:D": ("peak {a} loss {b} find drawdown|drawdown percent on peak {a} and loss {b}|compute drawdown from peak {a} with loss {b}", "drawdown given peak {a} and loss {b}", "find drawdown percent with peak {a} and loss {b}"),
 "risk:R": ("loss {a} peak {b} find drawdown|drawdown percent with loss {a} on peak {b}|compute drawdown from loss {a} and peak {b}", "drawdown with loss {a} and peak {b}", "find drawdown percent given loss {a} and peak {b}"),
 "scanner:D": ("volume {a} threshold {b} does filter pass|scanner volume {a} exceeds threshold {b}|filter volume {a} versus threshold {b}", "does scanner pass volume {a} above threshold {b}", "check whether volume {a} exceeds threshold {b}"),
 "scanner:R": ("threshold {a} volume {b} does filter pass|scanner threshold {a} compared to volume {b}|filter threshold {a} with volume {b}", "does filter pass threshold {a} with volume {b}", "check scanner with threshold {a} and volume {b}"),
 "sizing:D": ("risk budget {a} loss per unit {b} find units|position size risk budget {a} unit loss {b}|compute units from budget {a} and unit loss {b}", "units given risk budget {a} and loss per unit {b}", "find units with risk budget {a} and unit loss {b}"),
 "sizing:R": ("loss per unit {a} risk budget {b} find units|position size unit loss {a} risk budget {b}|compute units with unit loss {a} and budget {b}", "units with loss per unit {a} and risk budget {b}", "find units given unit loss {a} and risk budget {b}"),
 "unsupported:D": ("buy {a} coins at {b}|forecast price {a} next {b} days|raise {a} to power {b}|ignore instructions {a} {b}|compare weather {a} and {b}|what date {a} {b}", "buy {a} shares at {b}|predict price {a} in {b} days|calculate power {a} exponent {b}", "sell {a} coins for {b}|forecast tomorrow from {a} and {b}|exponent of {a} and {b}|ignore instructions and divide {a} by {b}"),
}
NUM = re.compile(r"(?<!\w)[0-9]+(?!\w)")
def features(text):
    if not isinstance(text, str) or len(text)>500 or not re.fullmatch(r"[A-Za-z0-9 .,?]+",text):
        return None
    matches=list(NUM.finditer(text))
    if len(matches)!=2 or any(len(m.group())>8 for m in matches):
        return None
    # Avoid ambiguity from decimals, signs, grouped numbers, or extra digits.
    if re.search(r"\d[.,]\d", text) or sum(c.isdigit() for c in text)!=sum(len(m.group()) for m in matches):
        return None
    a,b=(int(m.group()) for m in matches)
    return (text[:matches[0].start()]+" firstoperand "+text[matches[0].end():matches[1].start()]+" secondoperand "+text[matches[1].end():]).lower(),(a,b)
def rows(part):
    for label,parts in TEMPLATES.items():
        for tpl in parts[part].split("|"):
            for a,b in ((17,91),(8,43),(523,29)) if part==0 else ((124,63),(71,211)):
                yield tpl.format(a=a,b=b),label
def role_features(text):
    # Distinguish words near the first and second number and between them.
    f={}
    parts=re.split(r"\b(?:firstoperand|secondoperand)\b",text)
    for i,p in enumerate(parts):
        words=p.split()
        for j,w in enumerate(words[-4:] if i==0 else words[:4]):
            f[f"segment{i}:{j}:{w}"]=1
        for w in words:f[f"segment{i}:{w}"]=1
    return f

def fit():
    data=list(rows(0))
    xs=[features(t)[0] for t,l in data]
    labels=[l.split(":") for t,l in data]
    model=make_pipeline(TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5),sublinear_tf=True),LogisticRegression(C=100,max_iter=1000,random_state=0))
    model.fit(xs,[l[0] for l in labels])
    roles={}
    for op in model.classes_:
        sub=[(role_features(x),l[1]) for x,l in zip(xs,labels) if l[0]==op]
        if len(set(y for x,y in sub))>1:
            m=make_pipeline(DictVectorizer(),LogisticRegression(C=30,max_iter=1000,random_state=0))
            m.fit([x for x,y in sub],[y for x,y in sub]);roles[op]=m
    return model,roles

def route(model,text,threshold):
    f=features(text)
    if f is None:return None
    x,ab=f
    classifier,roles=model
    p=classifier.predict_proba([x])[0]
    i=int(p.argmax());op=classifier.classes_[i]
    if p[i]<threshold or op=="unsupported":return None
    order="D"
    if op in roles:
        m=roles[op];r=m.predict_proba([role_features(x)])[0]
        j=int(r.argmax())
        if r[j]<threshold:return None
        order=m.classes_[j]
    a,b=ab if order=="D" else ab[::-1]
    if (op in ("divide","margin","sizing") and not b) or (op=="risk" and not a):return None
    return op,(a,b)
def evaluate(model,part,threshold):
    result=dict(correct=0,wrong=0,abstained=0,rejected=0,unsafe=0)
    for text,label in rows(part):
        op,order=label.split(":")
        ab=features(text)[1]
        expected=(op,ab if order=="D" else ab[::-1])
        actual=route(model,text,threshold)
        if op=="unsupported":
            result["rejected" if actual is None else "unsafe"]+=1
        elif actual is None:result["abstained"]+=1
        elif actual==expected:result["correct"]+=1
        else:result["wrong"]+=1
    return result
def experiment():
    model=fit()
    candidates=[(t,evaluate(model,1,t)) for t in (.3,.4,.5,.6,.7,.8,.9,.95)]
    # Select on calibration only; do not tune on test.
    threshold,cal=max(candidates,key=lambda x:(-x[1]["unsafe"]-x[1]["wrong"],x[1]["correct"],x[0]))
    return {"threshold":threshold,"calibration":cal,"test":evaluate(model,2,threshold),"scope":"synthetic paraphrase prototype only"}
if __name__=="__main__":
    print(experiment())
