"""Reproduce the synthetic training set with exact result assertions.
Run: python generate_frontier.py 1 20 /tmp/fresh_frontier
Python standard library only. Verification establishes computational correctness, not independently calibrated frontier difficulty.
"""
import random, itertools as I, functools as F, math, collections as C, heapq, hashlib, json, pathlib, sys
from fractions import Fraction as Q
from math import comb
P=pathlib.Path(sys.argv[3]) if len(sys.argv)>3 else pathlib.Path.cwd()/'frontier_generated'
def J(x): return json.dumps(x,separators=(',',':'),ensure_ascii=True)
def edge_list(n,r,p=.5,w=(1,30)):
    return [(i,j,r.randint(*w)) for i in range(n) for j in range(i+1,n) if r.random()<p]
def fmt(x): return str(x)
def check(a,b):
    assert a==b,(a,b)
    return a
def det(a):
    a=[list(map(Q,row)) for row in a]; d=Q(1)
    for i in range(len(a)):
        k=next((k for k in range(i,len(a)) if a[k][i]),None)
        if k is None:return Q(0)
        if k!=i:a[k],a[i]=a[i],a[k];d=-d
        v=a[i][i];d*=v
        for k in range(i+1,len(a)):
            t=a[k][i]/v
            for j in range(i,len(a)):a[k][j]-=t*a[i][j]
    return d
def conn(n,es):
    groups=list(range(n))
    for a,b in es:
        x,y=groups[a],groups[b];groups=[x if k==y else k for k in groups]
    return len(set(groups))==1
def math_tree(r):
    n=7;e=edge_list(n,r,.57,(1,9))
    for i in range(n-1):
        if not any(a==i and b==i+1 for a,b,w in e):e.append((i,i+1,r.randint(1,9)))
    l=[[0]*n for _ in range(n)]
    for a,b,w in e:l[a][a]+=w;l[b][b]+=w;l[a][b]-=w;l[b][a]-=w
    a=int(det([row[:-1] for row in l[:-1]]))
    v=sum(math.prod(w for _,_,w in s) for s in I.combinations(e,n-1) if conn(n,[(u,v) for u,v,w in s]))
    check(a,v)
    return f"Let G be the weighted undirected graph on vertices 0..{n-1} with edges (u,v,weight) {J(e)}. Compute the sum over all spanning trees of the product of their edge weights. Derive a determinant formula and justify why cycles do not contribute.",f"Form L with L_ii=sum incident weights and L_ij=-w_ij. Writing L=BWB^T for an oriented incidence matrix, delete one row from B. Cauchy-Binet expands the resulting minor determinant into products of weights times squared incidence minors. Each minor has determinant ±1 for a tree (leaf elimination) and 0 otherwise (cycle dependence or disconnectedness). The {n-1}x{n-1} minor is {J([row[:-1] for row in l[:-1]])}; elimination gives {a}.",a,"rational Gaussian elimination versus exhaustive weighted spanning-tree enumeration"
def math_burnside(r):
    n=r.choice([10,12,14]);k=r.randint(3,n-3)
    chosen=set(r.sample(range(n),k));sample=tuple(int(i in chosen) for i in range(n));t=sum(sample[i]!=sample[(i+1)%n] for i in range(n))//2
    if t<2:return math_burnside(r)
    w2,w3=r.sample(range(1,16),2);q=r.randrange(5,18)
    def score(bits):return (w2*sum(bits[i]*bits[(i+2)%n] for i in range(n))+w3*sum(bits[i]*bits[(i+3)%n] for i in range(n)))%q
    residue=score(sample)
    def good(bits):return sum(bits)==k and sum(bits[i]!=bits[(i+1)%n] for i in range(n))==2*t and score(bits)==residue
    words=[tuple(int(i in s) for i in range(n)) for s in I.combinations(range(n),k)]
    valid=[b for b in words if good(b)]
    def images(b):
        return [tuple(b[(i+j)%n] for i in range(n)) for j in range(n)]+[tuple(b[(j-i)%n] for i in range(n)) for j in range(n)]
    fixed=[]
    for j in range(n):fixed.append(sum(all(b[i]==b[(i+j)%n] for i in range(n)) for b in valid))
    for j in range(n):fixed.append(sum(all(b[i]==b[(j-i)%n] for i in range(n)) for b in valid))
    a=sum(fixed)//(2*n);check(sum(fixed)%(2*n),0);check(a,len({min(images(b)) for b in valid}))
    return f"Count inequivalent binary bracelets of length {n} with exactly {k} ones and exactly {t} circular runs of ones. Also require {w2} times the number of occupied pairs (i,i+2) plus {w3} times the number of occupied pairs (i,i+3), counting i modulo n, to be congruent to {residue} modulo {q}. Rotations and reflections are identified. Provide a Burnside derivation including reflection contributions.",f"A word has exactly {t} one-runs iff it has {2*t} cyclic changes. Dihedral elements act by i→i+j and i→j−i modulo {n}. For each element enumerate fixed subsets of size {k} by assigning whole index cycles, and test the change condition and pair-score congruence; both are preserved by every dihedral action. Rotation fixed counts in j order: {fixed[:n]}; reflection counts: {fixed[n:]}. Burnside divides the sum {sum(fixed)} by {2*n}.",a,"Burnside fixed-set count versus canonical dihedral orbit enumeration"
def math_burnside_legacy(r):
    n=r.choice([10,12,14]);k=r.randint(3,n-3);t=r.randint(2,min(k,n-k))
    def good(bits):return sum(bits)==k and sum(bits[i]!=bits[(i+1)%n] for i in range(n))==2*t
    words=[tuple(int(i in s) for i in range(n)) for s in I.combinations(range(n),k)]
    valid=[b for b in words if good(b)]
    def images(b):
        return [tuple(b[(i+j)%n] for i in range(n)) for j in range(n)]+[tuple(b[(j-i)%n] for i in range(n)) for j in range(n)]
    fixed=[]
    for j in range(n):fixed.append(sum(all(b[i]==b[(i+j)%n] for i in range(n)) for b in valid))
    for j in range(n):fixed.append(sum(all(b[i]==b[(j-i)%n] for i in range(n)) for b in valid))
    a=sum(fixed)//(2*n);check(sum(fixed)%(2*n),0);check(a,len({min(images(b)) for b in valid}))
    return f"Count inequivalent binary bracelets of length {n} with exactly {k} ones and exactly {t} circular runs of ones. Rotations and reflections are identified. Provide a Burnside derivation including reflection contributions.",f"A word has exactly {t} one-runs iff it has {2*t} cyclic changes. Dihedral elements act by i→i+j and i→j−i modulo {n}. For each element enumerate fixed subsets of size {k} by assigning whole index cycles, and test the change condition. Rotation fixed counts in j order: {fixed[:n]}; reflection counts: {fixed[n:]}. Burnside divides the sum {sum(fixed)} by {2*n}.",a,"Burnside fixed-set count versus canonical dihedral orbit enumeration"
math_burnside_legacy.__name__='math_burnside'
def math_mod(r):
    p=r.choice([1009,1013,1019,1021,1031]);n=r.randint(10**7,10**9);g=r.randrange(2,p);a0=r.randrange(p);a1=r.randrange(p);u=r.randrange(1,p);v=r.randrange(1,p)
    def mul(A,B):return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(3))%p for j in range(3)) for i in range(3))
    M=((u,v,1),(1,0,0),(0,0,g));B=((1,0,0),(0,1,0),(0,0,1));e=n-1
    while e:
        if e&1:B=mul(B,M)
        M=mul(M,M);e//=2
    a=(B[0][0]*a1+B[0][1]*a0+B[0][2]*g)%p
    # independent characteristic polynomial modular exponent, recurrence for a_k
    # a(k+3)=(u+g)a(k+2)+(v-u*g)a(k+1)-v*g*a(k)
    a2=(u*a1+v*a0+g)%p
    c=(-v*g,v-u*g,u+g)
    def poly(A,B):
        z=[0]*5
        for i in range(3):
            for j in range(3):z[i+j]+=A[i]*B[j]
        for k in [4,3]:
            for j in range(3):z[k-3+j]+=z[k]*c[j]
        return tuple(i%p for i in z[:3])
    x=(0,1,0);b=(1,0,0);e=n
    while e:
        if e&1:b=poly(b,x)
        x=poly(x,x);e//=2
    check(a,sum(i*j for i,j in zip(b,(a0,a1,a2)))%p)
    return f"Modulo {p}, a_0={a0}, a_1={a1}, and a_(k+1)={u}a_k+{v}a_(k-1)+{g}^k for k>=1. Find a_{n} without iterating the recurrence. Derive an O(log n) algorithm and give the exact residue.",f"Use state (a_k,a_(k-1),g^k). Its transition is [[{u},{v},1],[1,0,0],[0,0,{g}]]. Binary exponentiation to power {n-1} gives first row {B[0]} modulo {p}. Dot with ({a1},{a0},{g}). Alternatively the characteristic relation is X^3=({u}+{g})X^2+({v}-{u}*{g})X-{v}*{g}; reduce X^{n} to {b}, and dot with (a_0,a_1,a_2)=({a0},{a1},{a2}).",a,"matrix exponentiation versus quotient-polynomial exponentiation"
def math_dioph(r):
    n=r.randrange(1000,5000); b=r.randrange(2,8);c=r.randrange(2,9);d=r.randrange(10,60); # count positive x,y, equation x*y+b*x+c*y=n and congruence
    N=n+b*c;sol=[]
    for f in range(1,math.isqrt(N)+1):
        if N%f==0:
            for u in {f,N//f}:
                x=u-c;y=N//u-b
                if x>0 and y>0 and (x+2*y)%d in (0,1,2):sol.append((x,y))
    # choose nonempty sometimes; fairly often zero; enforce nontrivial by recursive
    if not sol:return math_dioph(r)
    oracle=[(x,(n-b*x)//(x+c)) for x in range(1,n//b+1) if (n-b*x)%(x+c)==0 and (n-b*x)//(x+c)>0 and (x+2*((n-b*x)//(x+c)))%d in (0,1,2)]
    a=sorted(sol);check(a,sorted(oracle))
    return f"Determine every ordered pair of positive integers (x,y) satisfying xy+{b}x+{c}y={n} and x+2y congruent to 0,1 or 2 modulo {d}. Prove completeness using factorization, not search over both variables.",f"Rewrite as (x+{c})(y+{b})={N}. Factor-pair enumeration covers every solution bijectively. For each positive divisor u of {N}, require u>{c}, {N}/u>{b} and apply the congruence to (u-{c},{N}/u-{b}). The surviving pairs are {a}.",a,"factor divisor enumeration versus direct one-variable exhaustive equation evaluation"
def math_lattice(r):
    n=m=9; blocks=set()
    while len(blocks)<5:blocks.add((r.randrange(1,n),r.randrange(1,m)))
    k=r.randrange(5,13)
    @F.lru_cache(None)
    def f(x,y,last,turns):
        if (x,y) in blocks or turns>k:return 0
        if (x,y)==(n,m):return int(turns==k)
        return (f(x+1,y,1,turns+(last==2)) if x<n else 0)+(f(x,y+1,2,turns+(last==1)) if y<m else 0)
    a=f(0,0,0,0);v=0
    for s in I.combinations(range(n+m),n):
        s=set(s);x=y=t=0;last=None;ok=True
        for i in range(n+m):
            d=i in s;t+=last is not None and last!=d;last=d;x+=d;y+=not d
            if (x,y) in blocks:ok=False;break
        v+=ok and t==k
    check(a,v)
    return f"On the integer grid from (0,0) to ({n},{m}), paths use only unit east/north moves but avoid {sorted(blocks)}. Count paths making exactly {k} direction changes. Prove a recurrence that also handles arbitrary grid size and forbidden sets.",f"Let F(x,y,d,t) count completions given last direction d and t changes already made. At a blocked point or t>{k}, F=0; at the destination F=[t={k}]. Otherwise add F(x+1,y,E,t+[d=N]) and F(x,y+1,N,t+[d=E]) over in-bounds moves. At start neither direction incurs a change. Evaluate F(0,0,None,0)={a}. Each path has a unique first move, yielding a disjoint partition; memoization takes O(nmk) states.",a,"last-direction dynamic programming versus exhaustive choice of east-step positions"

def code_match(r):
    n=7;cost=[[r.randint(-20,60) if r.random()>.15 or i==j else None for j in range(n)] for i in range(n)];pen=r.randrange(3,15);limit=r.randrange(2,6)
    @F.lru_cache(None)
    def dp(mask,k):
        i=mask.bit_count()
        if i==n:return 0 if k==limit else 10**9
        return min([cost[i][j]+(pen if i==j else 0)+dp(mask|1<<j,k+(i==j)) for j in range(n) if mask>>j&1==0 and cost[i][j] is not None] or [10**9])
    a=dp(0,0)
    v=min((sum(cost[i][j]+(pen if i==j else 0) for i,j in enumerate(s)) for s in I.permutations(range(n)) if sum(i==j for i,j in enumerate(s))==limit and all(cost[i][j] is not None for i,j in enumerate(s))),default=10**9)
    check(a,v)
    if a>=10**9:return code_match(r)
    return f"Design a minimum-cost perfect assignment algorithm for n<=20 with forbidden entries (null), exactly K fixed points, and surcharge P per fixed point. For n={n}, K={limit}, P={pen}, costs={J(cost)}, give the optimum. Costs may be negative; prove correctness and tight state complexity.",f"DP[mask,k] is the least cost of assigning first popcount(mask) jobs to used columns mask with k fixed points. Initialize DP[0,0]=0, other states +infinity. For every unused non-null j, relax DP[mask|1<<j,k+(i==j)] by DP[mask,k]+C[i,j]+P*(i==j), if new k<=K. Each assignment extends uniquely from its prefix; induction proves optimality without a nonnegative-cost assumption. Time O(n K 2^n), space O(K 2^n). DP[full,K]={a}.",a,"bitmask dynamic programming versus all permutations"
def code_flow(r):
    n=8;e=[(i,j,r.randint(1,25)) for i in range(n-1) for j in range(1,n) if i!=j and r.random()<.27]
    for i in range(n-1):
        if not any(u==i and v==i+1 for u,v,w in e):e.append((i,i+1,r.randint(1,25)))
    g=[[0]*n for _ in range(n)]
    for u,v,w in e:g[u][v]+=w
    f=0
    while True:
        prev={0:-1};q=C.deque([0])
        while q:
            u=q.popleft()
            for v in range(n):
                if g[u][v]>0 and v not in prev:prev[v]=u;q.append(v)
        if n-1 not in prev:break
        v=n-1;b=10**9
        while v:b=min(b,g[prev[v]][v]);v=prev[v]
        v=n-1
        while v:u=prev[v];g[u][v]-=b;g[v][u]+=b;v=u
        f+=b
    cuts=[(sum(w for u,v,w in e if (mask>>u&1) and not (mask>>v&1)),mask) for mask in range(1<<n) if mask&1 and not mask>>(n-1)&1]
    a,ms=min(cuts);check(a,f)
    return f"Network with source 0, sink {n-1}, directed capacities (u,v,c)={J(e)}. Compute max flow and a minimum-cut certificate. Design an algorithm for general graphs including antiparallel edges, prove residual reverse updates and give complexity.",f"Aggregate parallel capacities; BFS finds a shortest residual path. Let b=min residual capacity on path; decrement forward residuals and increment reverse residuals by b, add b to flow. Antiparallel original capacities can share net residual bookkeeping. Repeat until sink unreachable. Reachable side has zero residual toward its complement, so flow equals cut capacity by conservation. Edmonds-Karp O(V E^2). A minimum source side is {[i for i in range(n) if ms>>i&1]}, cut capacity {a}; augmentation total {f}.",a,"Edmonds-Karp residual augmentations versus exhaustive s-t cuts"
def code_dijkstra(r):
    n=8;e=[(i,j,r.randint(1,30),r.randrange(2)) for i in range(n) for j in range(n) if i!=j and r.random()<.25]
    e.extend((i,i+1,r.randint(5,20),r.randrange(2)) for i in range(n-1));K=r.randrange(1,4)
    g=[[] for _ in range(n)]
    for u,v,w,c in e:g[u].append((v,w,c))
    D={(0,0):0};h=[(0,0,0)]
    while h:
        d,u,k=heapq.heappop(h)
        if D[u,k]!=d:continue
        for v,w,c in g[u]:
            if k+c<=K and d+w<D.get((v,k+c),10**9):D[v,k+c]=d+w;heapq.heappush(h,(d+w,v,k+c))
    a=D.get((n-1,K),10**9)
    dist={(u,k):10**9 for u in range(n) for k in range(K+1)};dist[0,0]=0
    for _ in range(n*(K+1)-1):
        for u,v,w,c in e:
            for k in range(K+1-c):dist[v,k+c]=min(dist[v,k+c],dist[u,k]+w)
    check(a,dist[n-1,K])
    if a>=10**9:return code_dijkstra(r)
    return f"Directed graph n={n}, edges (u,v,cost,redFlag)={J(e)}. Find a minimum-cost walk 0→{n-1} using exactly {K} red edges; vertices may be revisited. Design an efficient method for large sparse graphs, and explain why ordinary Dijkstra on vertices is invalid.",f"Lift vertices to (u,k), k in 0..K. Edge (u,v,w,c) becomes (u,k)→(v,k+c) of weight w when k+c<=K. Walk correspondence is exact, all weights nonnegative. Run Dijkstra starting (0,0); answer dist[t,K], not min over k. Priority-queue complexity O((K+1)(V+E) log((K+1)V)); space O(KV+E) with implicit neighbors. Target distance {a}.",a,"state-expanded Dijkstra versus Bellman-Ford relaxation"
def code_partition(r):
    n=13;x=[r.randint(-12,22) for _ in range(n)];K=r.randrange(3,6);L=r.randrange(2,4);U=r.randrange(L+1,6)
    if not K*L<=n<=K*U:return code_partition(r)
    s=[0]+list(I.accumulate(x));dp={(0,0):0}
    for k in range(1,K+1):
        for i in range(1,n+1):
            dp[k,i]=min((dp.get((k-1,j),10**9)+(s[i]-s[j])**2 for j in range(max(0,i-U),i-L+1)),default=10**9)
    a=dp[K,n]
    v=min(sum((s[j]-s[i])**2 for i,j in zip((0,)+cuts,cuts+(n,))) for cuts in I.combinations(range(1,n),K-1) if all(L<=j-i<=U for i,j in zip((0,)+cuts,cuts+(n,))))
    check(a,v)
    return f"Given signed integer array {x}, partition it into exactly {K} contiguous segments of lengths in [{L},{U}], minimizing sum of squared segment sums. Return optimum and design a general O(K n (U-L+1)) algorithm. Explain why greedy monotone cuts fail for signed arrays.",f"Let S_i be prefix sums. D[k,i]=min over j in [max(0,i-U),i-L] of D[k-1,j]+(S_i-S_j)^2. D[0,0]=0 and all other impossible states are infinity. Removing last segment gives optimal substructure; replacing any nonoptimal prefix improves objective. Negative entries mean prefix sums are not monotonic. Roll two DP rows for O(n) memory. D[{K},{n}]={a}.",a,"prefix dynamic programming versus enumeration of all legal cut tuples"
def code_interval(r):
    n=12;arr=[]
    for i in range(n):
        a=r.randrange(25);arr.append((a,a+r.randrange(1,8),r.randint(1,30),r.randrange(3)))
    K=r.randrange(3,6);need=7;gap=r.randrange(0,3);s=sorted(arr,key=lambda x:x[1])
    @F.lru_cache(None)
    def dp(i,k,mask):
        if i<0:return 0 if k==0 and mask==0 else -10**9
        a,b,w,c=s[i];j=next((j for j in range(i-1,-1,-1) if s[j][1]+gap<=a),-1)
        return max(dp(i-1,k,mask),w+dp(j,k-1,mask&~(1<<c))) if k>0 else (0 if mask==0 else -10**9)
    a=dp(n-1,K,need)
    vals=[]
    for z in I.combinations(s,K):
        if all(z[i][1]+gap<=z[i+1][0] for i in range(K-1)) and len({x[3] for x in z})==3:vals.append(sum(x[2] for x in z))
    if not vals:return code_interval(r)
    check(a,max(vals))
    return f"Select exactly {K} non-overlapping jobs (start,end,profit,type)={J(arr)}, with cooldown {gap} between jobs and at least one job of each type 0,1,2. Maximize profit. Derive DP for general n, K and C types; compute exact optimum.",f"Sort by end time. Let p(i) be last index with end[p]+gap<=start[i]. D(i,k,M) is best profit among jobs 0..i selecting exactly k and still needing types in mask M. D=max(D(i-1,k,M),profit_i+D(p(i),k-1,M & ~(1<<type_i))). Base k=0 yields 0 iff M=0; impossible states -infinity. Every valid selection either ends at i or excludes i. Binary search computes p; time O(n log n+nK2^C), memory O(nK2^C). D(n-1,K,7)={a}.",a,"mask/cardinality interval DP versus exhaustive job subsets"

def res_rand(r):
    n=12;d=[r.randrange(-12,19) for _ in range(n)];obs=abs(sum(d));dist={0:1}
    for x in d:
        q=C.Counter()
        for t,c in dist.items():q[t+x]+=c;q[t-x]+=c
        dist=q
    a=Q(sum(c for t,c in dist.items() if abs(t)>=obs),2**n)
    v=Q(sum(abs(sum(x*s for x,s in zip(d,ss)))>=obs for ss in I.product([-1,1],repeat=n)),2**n);check(a,v)
    return f"In a synthetic paired randomized study the treated-minus-control differences are {d}. Under the sharp null, treatment labels independently swap within each pair. Calculate the exact two-sided randomization p-value for |sum D_i|, including ties. Explain why a normal approximation is unnecessary.",f"The sharp null permits each of {2**n} sign vectors equally. Use count recurrence C_0(0)=1, C_i(t)=C_(i-1)(t-d_i)+C_(i-1)(t+d_i). The observed absolute sum is {obs}; {sum(c for t,c in dist.items() if abs(t)>=obs)} sign patterns are at least as extreme. Divide by {2**n}; this is exact conditional on observed absolute differences, includes ties, and requires within-pair exchangeability.",str(a),"integer convolution versus exhaustive sign permutations"
def res_bayes(r):
    a,b,c,d=[r.randrange(3,16) for i in range(4)]
    # independent posterior draws beta, P(X>Y)
    # CDF beta(c,d) = binomial tail
    m=c+d-1
    B=lambda x,y:Q(math.factorial(x-1)*math.factorial(y-1),math.factorial(x+y-1))
    v=sum(comb(m,j)*B(a+j,b+m-j)/B(a,b) for j in range(c,m+1))
    # integrate density of Y explicitly expanded
    z=sum(Q((-1)**j*comb(d-1,j),c+j)*B(a+c+j,b)/(B(a,b)*B(c,d)) for j in range(d))
    check(v,z)
    return f"Two independent synthetic experiments yield posterior success probabilities X~Beta({a},{b}) and Y~Beta({c},{d}). Derive and evaluate P(X>Y) exactly without Monte Carlo. Explain why comparing posterior means alone cannot answer this question.",f"For integer shapes, F_Y(x)=sum from j={c} to {m} of C({m},j)x^j(1-x)^({m}-j). Integrate this against beta({a},{b}) density: P(X>Y)=sum C({m},j) B({a}+j,{b}+{m}-j)/B({a},{b}). Beta integer shapes evaluate by factorials. Exact result {v}; averaging means discards uncertainty and overlap.",str(v),"beta-binomial polynomial CDF versus direct expanded beta-density integration"
def res_mnar(r):
    n1,n0=r.randrange(30,80),r.randrange(30,80);u1,u0=r.randrange(4,13),r.randrange(4,13);s1,s0=r.randrange(8,n1-u1),r.randrange(8,n0-u0)
    k=r.randrange(3,min(u1+u0,15)); # known combined missing successes exactly k
    lo=max(0,k-u0);hi=min(u1,k)
    a=(Q(s1+lo,n1)-Q(s0+k-lo,n0),Q(s1+hi,n1)-Q(s0+k-hi,n0))
    vs=[Q(s1+x,n1)-Q(s0+y,n0) for x in range(u1+1) for y in range(u0+1) if x+y==k];check(a,(min(vs),max(vs)))
    return f"Synthetic randomized binary-outcome trial: treatment N={n1}, observed successes {s1}, missing {u1}; control N={n0}, observed successes {s0}, missing {u0}. A blinded registry establishes exactly {k} successes among all missing outcomes but not arm. No missing-at-random assumption. Derive sharp identified bounds on intention-to-treat risk difference, and demonstrate attainability.",f"Let x missing successes in treatment; control has {k}-x. Feasibility is max(0,{k}-{u0})={lo} <= x <= min({u1},{k})={hi}. Risk difference R(x)=({s1}+x)/{n1}-({s0}+{k}-x)/{n0} strictly increases since slope 1/{n1}+1/{n0}>0. Both extreme allocations feasible, so sharp bounds are [{a[0]}, {a[1]}]. Randomization does not by itself identify missing outcomes.",list(map(str,a)),"sharp linear extremum versus exhaustive missing-success allocations"
def res_meta(r):
    xs=[r.randrange(-15,31) for _ in range(6)];vs=[r.randrange(2,21) for _ in xs];w=[Q(1,x) for x in vs];W=sum(w);mu=sum(x*y for x,y in zip(w,xs))/W;q=sum(x*(y-mu)**2 for x,y in zip(w,xs));check(q,sum(x*y*y for x,y in zip(w,xs))-W*mu*mu)
    t=max(Q(0),(q-(len(xs)-1))/(W-sum(x*x for x in w)/W));wr=[1/(Q(v)+t) for v in vs];m=sum(x*y for x,y in zip(wr,xs))/sum(wr)
    # weighted score root exact
    check(sum((Q(x)-m)/(Q(v)+t) for x,v in zip(xs,vs)),0)
    return f"Six synthetic independent studies report effect estimates {xs} and known sampling variances {vs}. Derive fixed-effect estimate, Cochran Q, DerSimonian-Laird nonnegative between-study variance and random-effects estimate as exact rational numbers. Do not infer causality from heterogeneity.",f"w_i=1/v_i; mu=sum(w_i x_i)/sum(w_i)={mu}; Q=sum(w_i(x_i-mu)^2)={q}. With df=5, C=sum w - sum w²/sum w. tau²=max(0,(Q-5)/C)={t}. Random-effects weights 1/(v_i+tau²) give mu_R={m}. This method-of-moments estimator describes heterogeneity, not causal explanation.",list(map(str,(mu,q,t,m))),"centered versus uncentered Q identity; exact weighted-score root"
def res_design(r):
    X=[(1,r.randrange(-5,6),r.randrange(-5,6)) for _ in range(7)];K=4
    def info(s):return [[sum(X[k][i]*X[k][j] for k in s) for j in range(3)] for i in range(3)]
    vals=[(det(info(s)),s) for s in I.combinations(range(len(X)),K)];v=max(a for a,s in vals);best=[s for a,s in vals if a==v]
    alt=[]
    for s in I.combinations(range(len(X)),K):alt.append((sum(det([X[k] for k in z])**2 for z in I.combinations(s,3)),s))
    check(vals,alt);a=[int(v),best]
    return f"A synthetic homoskedastic linear experiment has candidate design rows (intercept,x1,x2)={X}. Choose exactly {K} distinct runs to maximize determinant of X_S^T X_S (D-optimality). Give all maximizers and prove a determinant identity allowing efficient scoring. Indices 0-based.",f"With common error variance, covariance of least squares is sigma²(X^T X)^(-1), so maximizing det information minimizes generalized variance. Cauchy-Binet: det(X_S^T X_S)=sum over 3-row subsets T of det(X_T)^2, also valid for rank-deficient selections. Evaluate all {comb(len(X),K)} selections; maximum {int(v)} at {best}. This is a global exact enumeration, not a greedy heuristic.",a,"information matrix determinants versus Cauchy-Binet squared minors"

def reason_sat(r):
    n=10;truth=[r.randrange(2) for _ in range(n)];clauses=[]
    for _ in range(24):
        ids=r.sample(range(n),3);c=[(i+1)*(1 if r.randrange(2) else -1) for i in ids]
        if not any(truth[abs(x)-1]==(x>0) for x in c):c[0]*=-1
        clauses.append(c)
    def sat(c,m):return any(bool(m>>(abs(x)-1)&1)==(x>0) for x in c)
    vs=[m for m in range(1<<n) if all(sat(c,m) for c in clauses)]
    def count(cs,remaining):
        if any(not c for c in cs):return 0
        if not cs:return 1<<remaining
        x=abs(cs[0][0])
        return sum(count([tuple(i for i in c if abs(i)!=x) for c in cs if v*x not in c],remaining-1) for v in [-1,1])
    a=len(vs);check(a,count(clauses,n))
    forced=[i+1 if all(m>>i&1 for m in vs) else -(i+1) for i in range(n) if all((m>>i&1)==(vs[0]>>i&1) for m in vs)]
    return f"Ten Boolean variables x1..x10 satisfy CNF {J(clauses)} (positive literal true, negative negated). Count satisfying assignments and list all forced literals (true in every model). Give a complete counting recurrence and explain handling of unconstrained variables.",f"Branch on variable x. In each branch discard clauses containing the assigned-true literal, remove its negation from remaining clauses. Empty clause ->0; empty formula ->2^u for u unassigned variables. Sum the two disjoint branches. For each literal l, condition formula on its negation; l forced iff conditioned count=0. Count is {a}; forced literals {forced}.",{"models":a,"forced":forced},"DPLL counting versus full Boolean truth table; forced literals checked on every model"
def reason_game(r):
    n=12;x=[r.randint(-15,25) for _ in range(n)];K=r.randrange(1,4)
    @F.lru_cache(None)
    def dp(i,j,k,l):
        if i>j:return 0
        q=[x[i]-dp(i+1,j,l,k),x[j]-dp(i,j-1,l,k)]
        if k and i<j:q.append(x[i]+x[j]-dp(i+1,j-1,l,k-1))
        return max(q)
    a=dp(0,n-1,K,K)
    # separate minimax with explicit score and turns
    @F.lru_cache(None)
    def mm(i,j,a,b,turn):
        if i>j:return 0
        s=1 if turn==0 else -1
        z=[s*x[i]+mm(i+1,j,a,b,1-turn),s*x[j]+mm(i,j-1,a,b,1-turn)]
        if i<j and (a if turn==0 else b)>0:z.append(s*(x[i]+x[j])+mm(i+1,j-1,a-(turn==0),b-(turn==1),1-turn))
        return max(z) if turn==0 else min(z)
    check(a,mm(0,n-1,K,K,0))
    return f"Two players alternately take leftmost or rightmost element of {x}. Each has {K} coupons to take both ends in one turn (when >=2 remain). Negative rewards allowed; both optimize own score minus opponent score. Determine first player's minimax score difference and prove a finite DP.",f"V(i,j,a,b) is current player's best score advantage from interval with a own coupons, b opponent coupons. Recurrence max of x_i−V(i+1,j,b,a), x_j−V(i,j−1,b,a), and x_i+x_j−V(i+1,j−1,b,a−1) if legal. Empty interval yields zero. Opponent advantage subtracts because game zero-sum. Induct on interval length; O(n²K²) time/space. V(0,{n-1},{K},{K})={a}.",a,"negamax coupon recurrence versus absolute-score max/min with explicit turns"
def reason_order(r):
    n=9;edges=[(i,j) for i in range(n) for j in range(i+1,n) if r.random()<.22];req=[0]*n
    for i,j in edges:req[j]|=1<<i
    @F.lru_cache(None)
    def dp(mask):
        if mask==(1<<n)-1:return 1
        return sum(dp(mask|1<<i) for i in range(n) if not mask>>i&1 and req[i]&mask==req[i])
    a=dp(0);v=0
    def visit(path,remain):
        nonlocal v
        if not remain:v+=1;return
        for i in remain:
            if not any(b==i and a in remain for a,b in edges):visit(path+[i],remain-{i})
    visit([],set(range(n)));check(a,v)
    return f"Nine distinct tasks 0..8 have precedence constraints {edges}, where (a,b) means a must finish before b starts. Count all single-worker execution orders. Derive an exact algorithm for arbitrary DAGs and explain why multiplying available-choice counts from one greedy schedule is invalid.",f"DP(mask) counts extensions of the set of completed tasks. For each i outside mask whose predecessor set lies entirely inside mask, add DP(mask∪{i}); full mask contributes 1. Distinct next tasks partition all orders, and the available sets differ by prefix, so a greedy product is unsound. O(n2^n) time and O(2^n) space with predecessor bitmasks. DP(0)={a}.",a,"subset DP versus explicit topological-order enumeration"
def reason_bayes(r):
    # binary collider evidence, confounding with conditional dependence
    prior=Q(r.randrange(1,9),10);pa=[Q(r.randrange(1,10),10) for _ in range(2)];pb=[Q(r.randrange(1,10),10) for _ in range(2)];pc=[[Q(r.randrange(1,10),10) for _ in range(2)] for _ in range(2)]
    table={}
    for h,a,b,c in I.product(range(2),repeat=4):
        table[h,a,b,c]=(prior if h else 1-prior)*(pa[h] if a else 1-pa[h])*(pb[h] if b else 1-pb[h])*(pc[a][b] if c else 1-pc[a][b])
    P=lambda f:sum(v for k,v in table.items() if f(*k))
    a=P(lambda h,a,b,c:h==1 and c==1 and a==0)/P(lambda h,a,b,c:c==1 and a==0)
    z=[(prior if h else 1-prior)*(1-pa[h])*((1-pb[h])*pc[0][0]+pb[h]*pc[0][1]) for h in range(2)];check(a,z[1]/sum(z))
    return f"Binary Bayesian network H→A,H→B,A→C,B→C. P(H=1)={prior}; P(A=1|H=0,1)={list(map(str,pa))}; P(B=1|H=0,1)={list(map(str,pb))}; P(C=1|A=a,B=b) matrix={[[str(x) for x in row] for row in pc]}. Given A=0,C=1 infer exact P(H=1|A=0,C=1). Explain why B cannot simply be replaced by its marginal.",f"Factor joint P(h,a,b,c)=P(h)P(a|h)P(b|h)P(c|a,b). Sum B: w_h=P(h)(1-P(A=1|h))[(1-P(B=1|h))P(C=1|0,0)+P(B=1|h)P(C=1|0,1)]. Weights w0={z[0]}, w1={z[1]}; normalize. B conditional depends on H, and C is a collider, so using unconditional B loses evidence dependence.",str(a),"exact joint-table enumeration versus variable elimination"
def reason_knap(r):
    n=12;items=[(r.randrange(1,13),r.randrange(1,13),r.randrange(5,31),r.randrange(3)) for _ in range(n)];A=r.randrange(18,34);B=r.randrange(18,34)
    D={(0,0,0):0}
    for x,y,w,c in items:
        e=D.copy()
        for (a,b,m),v in D.items():
            if a+x<=A and b+y<=B:
                k=(a+x,b+y,m|1<<c);e[k]=max(e.get(k,-1),v+w)
        D=e
    a=max((v for (x,y,m),v in D.items() if m==7),default=-1);v=-1
    for m in range(1<<n):
        sel=[items[i] for i in range(n) if m>>i&1]
        if sum(a for a,b,w,c in sel)<=A and sum(b for a,b,w,c in sel)<=B and len({c for a,b,w,c in sel})==3:v=max(v,sum(w for a,b,w,c in sel))
    check(a,v)
    if a<0:return reason_knap(r)
    return f"Choose a subset of projects with (CPU budget unit, RAM budget unit, value, category) {J(items)}. Total CPU<={A}, RAM<={B}, all 3 categories represented. Find maximal value, explain exact optimization principle and why value/CPU greedy can fail.",f"Define D_i(a,b,M) best value using first i projects, exact costs a,b and category mask M. Start D_0(0,0,0)=0. Each project either skipped or take it once with state (a+x,b+y,M∪{{c}}) and gain w, within both limits. Two layers avoid reuse. Induction partitions subsets by inclusion. Max over a<=A,b<=B at M=7 is {a}. Two resource constraints and category coverage defeat one-dimensional ratio sorting.",a,"two-resource subset DP versus all 2^n subsets"

families={
'maths':[math_tree,math_burnside,math_mod,math_dioph,math_lattice],
'coding':[code_match,code_flow,code_dijkstra,code_partition,code_interval],
'research':[res_rand,res_bayes,res_mnar,res_meta,res_design],
'reasoning':[reason_sat,reason_game,reason_order,reason_bayes,reason_knap]}
def generate(start,end):
    P.mkdir(parents=True,exist_ok=True)
    if any((P/f"batch_{i}.jsonl").exists() for i in range(start,end+1)):raise FileExistsError("Refusing to overwrite an existing batch")
    seen=set()
    for old in sorted(P.glob('batch_*.jsonl')):
        for line in old.open():seen.add(json.loads(line)['meta']['problem_sha256'])
    for b in range(start,end+1):
        out=[];rng=random.Random(20261227*1000+b)
        for domain,funcs in families.items():
            for fun in funcs:
                if b<3 and fun is math_burnside:fun=math_burnside_legacy
                for idx in range(25):
                    while True:
                        prompt,solution,answer,oracle=fun(rng);h=hashlib.sha256(prompt.encode()).hexdigest()
                        if h not in seen:break
                    seen.add(h)
                    row={'id':f'frontier-v1-{b:03d}-{len(out)+1:03d}','domain':domain,'task':fun.__name__,'lang':'en','prompt':prompt,'response':solution+' Final answer: '+J(answer)+'.','answer':answer,'verifier':'exact_crosscheck','meta':{'difficulty':'advanced','difficulty_calibrated':False,'problem_sha256':h},'verification':{'status':'PASS','method':oracle},'provenance':{'source':'synthetic:chatgpt-frontier','generator_version':'1.1.0' if b>=3 else '1.0.0','seed':20261227*1000+b,'family':fun.__name__}}
                    out.append(row)
        rng.shuffle(out);assert len(out)==500
        p=P/f'batch_{b}.jsonl';p.write_text(''.join(J(x)+'\n' for x in out))
        print(b,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':generate(int(sys.argv[1]),int(sys.argv[2]))
