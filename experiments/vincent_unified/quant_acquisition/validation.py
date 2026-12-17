"""Public synthetic quantitative intelligence: leakage-safe selection and multiplicity."""
import hashlib
import json
import math
import random
import statistics
import time

WINDOWS=(1,2,3,5,8,13)
THRESHOLDS=(0,.001,.003,.005)
FAMILIES=tuple((w,z,d) for w in WINDOWS for z in THRESHOLDS for d in (1,-1))
SEEDS=tuple(range(701,713))
N=550
CUT=350
BLOCK=12
RESAMPLES=199
FEE_BPS=4.5
SLIP_BPS=5.0


def prices(seed):
    rng=random.Random(seed)
    p=[100.]
    for _ in range(N-1):
        p.append(p[-1]*math.exp(rng.gauss(0,.008)))
    return p


def panel(opens,closes,fee_bps,slip_bps):
    """Decision after t close, t+1 open entry and t+2 open exit.
    Each decision's strategy return is marked at exit; flat decisions count as zero.
    Consecutive signals pay full round-trip cost; not a live portfolio simulator."""
    if len(opens)!=len(closes) or len(opens)<=max(WINDOWS)+2:
        raise ValueError("invalid series length")
    if any(not math.isfinite(x) or x<=0 for x in [*opens,*closes]):
        raise ValueError("invalid prices")
    if any(not math.isfinite(x) or not 0<=x<10000 for x in (fee_bps,slip_bps)):
        raise ValueError("invalid costs")
    fee,slip=fee_bps/10000,slip_bps/10000
    times=list(range(max(WINDOWS),len(opens)-2))
    matrix=[]
    for w,z,d in FAMILIES:
        ret=[]
        for t in times:
            momentum=closes[t]/closes[t-w]-1
            side=d*((momentum>z)-(momentum<-z))
            if not side:ret.append(0.);continue
            entry=opens[t+1]*(1+side*slip)
            exit=opens[t+2]*(1-side*slip)
            ret.append((side*(exit-entry)-fee*(entry+exit))/entry)
        matrix.append(ret)
    return times,matrix


def split(times,matrix,cut):
    # Strict embargo: every training label ends BEFORE the first heldout decision.
    train=[i for i,t in enumerate(times) if t+2<cut]
    test=[i for i,t in enumerate(times) if t>=cut]
    if len(train)<40 or len(test)<40:
        raise ValueError("insufficient independent period")
    assert max(times[i]+2 for i in train)<min(times[i] for i in test)
    return [[row[i] for i in train] for row in matrix],[[row[i] for i in test] for row in matrix],len(times)-len(train)-len(test)


def summarize(row):
    n=len(row);mu=statistics.mean(row)
    sd=statistics.stdev(row)
    return {"mean_bps":mu*10000,"t":mu*math.sqrt(n)/sd if sd else 0.,
            "nonzero":sum(x!=0 for x in row)}


def maxstat(rows,seed,block=BLOCK,resamples=RESAMPLES):
    """Approximate one-sided centered circular moving-block max-t test.
    Uses shared resample indices across all candidates to preserve dependence.
    Original SD scale is fixed, not re-estimated in each resample. Stationarity
    and suitable block length are assumptions; not exact FWER guarantee."""
    n=len(rows[0])
    if any(len(x)!=n for x in rows) or not 1<=block<=n or resamples<99:
        raise ValueError("invalid aligned bootstrap")
    moments=[(statistics.mean(x),statistics.stdev(x)) for x in rows]
    eligible=[i for i,(mu,sd) in enumerate(moments) if sd>0]
    if not eligible:raise ValueError("no nonconstant strategy")
    # Precompute circular block sums. Common sampled starts across strategies.
    sums={}
    for i in eligible:
        row=rows[i];mu,sd=moments[i]
        centered=[v-mu for v in row]
        ext=centered+centered
        pref=[0.]
        for v in ext:pref.append(pref[-1]+v)
        sizes={block,n%block}-{0}
        sums[i]={k:[pref[j+k]-pref[j] for j in range(n)] for k in sizes}
    observed={i:moments[i][0]*math.sqrt(n)/moments[i][1] for i in eligible}
    winner=max(observed,key=observed.__getitem__)
    rng=random.Random(seed)
    maxima=[];single=[]
    for _ in range(resamples):
        sizes=[block]*(n//block)+([n%block] if n%block else [])
        starts=[rng.randrange(n) for k in sizes]
        scores={i:sum(sums[i][k][j] for k,j in zip(sizes,starts))/(math.sqrt(n)*moments[i][1])
                for i in eligible}
        maxima.append(max(scores.values()))
        single.append(scores[winner])
    threshold=observed[winner]
    return {"selected":winner,"observed_t":threshold,
            "naive_selected_p":(1+sum(x>=threshold for x in single))/(resamples+1),
            "family_max_p":(1+sum(x>=threshold for x in maxima))/(resamples+1),
            "eligible":len(eligible),"resamples":resamples,"block":block}


def contracts():
    p=prices(700);times,zero=panel(p,p,0,0);_,cost=panel(p,p,FEE_BPS,SLIP_BPS)
    assert all(y<=x+1e-12 for a,b in zip(zero,cost) for x,y in zip(a,b))
    altered=p[:100]+[x*3 for x in p[100:]]
    _,other=panel(altered,altered,0,0)
    idx=[i for i,t in enumerate(times) if t+2<100]
    assert all(a[i]==b[i] for a,b in zip(zero,other) for i in idx)
    fit,held,purged=split(times,zero,CUT)
    assert purged==2 and len(fit[0])+len(held[0])+purged==len(times)
    proof=maxstat(fit,1)
    assert proof["family_max_p"]>=proof["naive_selected_p"]
    assert proof==maxstat(fit,1)
    rng=random.Random(17)
    strong=[[rng.gauss(.02,.002) for _ in range(100)],[rng.gauss(0,.002) for _ in range(100)]]
    sig=maxstat(strong,1)
    assert sig["selected"]==0 and sig["family_max_p"]<=.05
    print("QUANT_CONTRACTS_PASS",flush=True)


def main():
    start=time.monotonic()
    contracts()
    results=[]
    for seed in SEEDS:
        p=prices(seed);times,gross=panel(p,p,0,0);_,net=panel(p,p,FEE_BPS,SLIP_BPS)
        train,test,purged=split(times,gross,CUT)
        net_train,net_test,_=split(times,net,CUT)
        proof=maxstat(train,seed+10000)
        # Only training returns select the candidate; heldout never participates.
        i=proof["selected"]
        results.append({"seed":seed,"strategy":FAMILIES[i],"fit_gross":summarize(train[i]),
                        "heldout_gross":summarize(test[i]),"fit_net":summarize(net_train[i]),
                        "heldout_net":summarize(net_test[i]),"test":proof,"purged":purged,
                        "fit_n":len(train[i]),"heldout_n":len(test[i])})
    summary={"gross_fit_mean_bps":statistics.mean(x["fit_gross"]["mean_bps"] for x in results),
             "gross_heldout_mean_bps":statistics.mean(x["heldout_gross"]["mean_bps"] for x in results),
             "net_heldout_mean_bps":statistics.mean(x["heldout_net"]["mean_bps"] for x in results),
             "naive_selected_p_lt_05":sum(x["test"]["naive_selected_p"]<.05 for x in results),
             "family_max_p_lt_05":sum(x["test"]["family_max_p"]<.05 for x in results)}
    print("QUANT_RECEIPT "+json.dumps({"schema":1,"fixture":"independent_log_return_random_walk_null_v1",
          "fixture_sha256":hashlib.sha256(json.dumps([prices(s) for s in SEEDS]).encode()).hexdigest(),
          "candidates":len(FAMILIES),"seeds":SEEDS,"n_bars":N,"cut":CUT,
          "fee_bps_per_side":FEE_BPS,"slip_bps_per_side":SLIP_BPS,"summary":summary,"results":results,
          "seconds":time.monotonic()-start,"scope":"synthetic null selection bias; no market strategy evidence"},sort_keys=True),flush=True)


if __name__=="__main__":main()
