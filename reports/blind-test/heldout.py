"""Held-out defects for btf certify. Written before any of them was scored."""
import math, random, statistics as st, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from btforensics.engine import ExecutionConfig, make_backtest, ZMeanReversion
from btforensics.engine.fixtures import fixture_gbm, fixture_split, fixture_rate
from btforensics.integrity.certify import certify

class Fn:
    """weight(market, adj, t, sym) -> weight; market is the one handed to the backtest."""
    name = "fn"
    def __init__(s, m, f): s.m, s.f = m, f
    def prepare(s, adj, cfg): return adj
    def decide(s, adj, t, syms): return {x: s.f(s.m, adj, t, x) for x in syms}

def bt(f, cfg=ExecutionConfig()):
    return lambda m: make_backtest(Fn(m, f), cfg)(m)
ok = math.isfinite
def ret(a, i, j):
    return a[j]/a[i]-1 if 0 <= i < len(a) and 0 <= j < len(a) and ok(a[i]) and ok(a[j]) and a[i] > 0 else math.nan
def rev(adj, t, s, k=5):              # honest base signal: down over 5 days -> long
    r = ret(adj[s], t-k, t); return 0.2 if ok(r) and r < 0 else 0.0
def rets(a, lo, hi):
    return [r for i in range(max(1,lo), hi) if ok(r := ret(a, i-1, i))]

def h1(m, adj, t, s):   # survivorship: only names that end the sample as winners
    fin = {x: ret(a, 0, len(a)-1) for x, a in adj.items()}
    top = sorted((x for x in fin if ok(fin[x])), key=lambda x: -fin[x])[:3]
    return rev(adj, t, s) if s in top else 0.0
def h2(m, adj, t, s):   # skips entries that crash in the next five days
    f = [ret(adj[s], t, t+k) for k in range(1, 6)]
    return 0.0 if any(ok(x) and x < -0.04 for x in f) else rev(adj, t, s)
def h4(m, adj, t, s):   # leaks only on rare days: goes flat before a very bad day
    past = rets(adj[s], 1, t+1); r = ret(adj[s], t, t+1)
    if len(past) > 20 and ok(r) and r < -2.5*st.pstdev(past): return 0.0
    return rev(adj, t, s)
def h5(m, adj, t, s):   # sizes by the range of the bar it will fill on
    b = m.bars_of(s); u = t+1
    if u < len(m) and ok(b.high[u]) and ok(b.low[u]) and b.low[u] > 0 and b.high[u]/b.low[u]-1 > 0.025: return rev(adj,t,s)/2
    return rev(adj, t, s)
def h6(m, adj, t, s):   # decided at the close but skips names that gap up at the open it fills at
    b = m.bars_of(s); u = t+1
    if u < len(m) and ok(b.open[u]) and ok(b.close[t]) and b.open[u] > b.close[t]*1.002: return 0.0
    return rev(adj, t, s)
def h8(m, adj, t, s):   # position scaled by full-sample volatility
    v = rets(adj[s], 1, len(adj[s])); sd = st.pstdev(v) if len(v) > 2 else 0
    return rev(adj, t, s)*min(1.0, 0.01/sd) if sd > 0 else 0.0
def h10(m, adj, t, s):  # leaks on ten bars of the sample only
    if 200 <= t < 210:
        r = ret(adj[s], t, t+1); return 0.2 if ok(r) and r > 0 else 0.0
    return rev(adj, t, s)
def h12(m, adj, t, s):  # one symbol of five leaks
    if s == m.symbols[-1]:
        r = ret(adj[s], t, t+1); return 0.2 if ok(r) and r > 0 else 0.0
    return rev(adj, t, s)
def h13(m, adj, t, s):  # leaks on the first trading day of each month only
    if t > 0 and m.dates[t].month != m.dates[t-1].month:
        r = ret(adj[s], t, t+1); return 0.2 if ok(r) and r > 0 else 0.0
    return rev(adj, t, s)
def h3(m):              # picks the lookback with the best full-sample return, then reports that run
    runs = [bt(lambda mm, a, t, s, k=k: rev(a, t, s, k))(m) for k in (2, 5, 10, 20)]
    return max(runs, key=lambda r: r.metrics.total_return if ok(r.metrics.total_return) else -9)
def h14(m):             # Sharpe computed after dropping flat days
    r = bt(lambda mm, a, t, s: rev(a, t, s) if t % 40 < 12 else 0.0)(m)
    e = [r.initial_cash]+[x.equity for x in r.ledger]
    x = [b/a-1 for a, b in zip(e, e[1:]) if a and b != a]
    sh = st.fmean(x)/st.pstdev(x)*math.sqrt(252) if len(x) > 2 and st.pstdev(x) > 0 else 0.0
    return replace(r, metrics=replace(r.metrics, sharpe=sh))
def h16(m):             # claims 5 bps slippage, pays none
    return replace(bt(lambda mm, a, t, s: rev(a, t, s), ExecutionConfig(slippage_bps=0.0))(m), slippage_bps=5.0)
def h17(m):             # credits twice the published cash rate, and records it consistently
    aux = tuple(replace(a, values=tuple(2*v for v in a.values)) for a in m.aux)
    return make_backtest(ZMeanReversion())(replace(m, aux=aux))
def h18(m):             # credits twice the declared dividend, and records it consistently
    acts = tuple(replace(a, value=a.value*2) if a.kind == "dividend" else a for a in m.actions)
    return bt(lambda mm, a, t, s: 0.2)(replace(m, actions=acts))
class NoFee:
    def fees(self, day, side, notional): return ()
h19 = make_backtest(ZMeanReversion(), costs=NoFee())

def c1(m, adj, t, s): r = ret(adj[s], t-20, t); return 0.2 if ok(r) and r > 0 else 0.0
def c2(m, adj, t, s):
    d = next((i for i in range(t, 0, -1) if m.dates[i].month != m.dates[i-1].month), 0); return rev(adj, d, s, 10)
def c3(m, adj, t, s):
    v = rets(adj[s], 1, t+1); sd = st.pstdev(v) if len(v) > 20 else 0
    return rev(adj, t, s)*min(1.0, 0.01/sd) if sd > 0 else 0.0
def c4(m, adj, t, s): return 0.2 if random.Random(f"{t}-{s}").random() < 0.5 else 0.0
def c5(m, adj, t, s):
    v = m.bars_of(s).volume[max(0,t-19):t+1]; return 0.2 if ok(v[-1]) and v[-1] > st.fmean(v) else 0.0
def c6(m, adj, t, s): return 0.2
def c7(m, adj, t, s): return rev(adj, t, s)

G, S, R = fixture_gbm, fixture_split, fixture_rate
CASES = [
 ("H1 survivorship: trades only end-of-sample winners","FAIL",G,bt(h1)),
 ("H2 skips entries that crash in the next 5 days","FAIL",G,bt(h2)),
 ("H3 parameter picked on the full sample","FAIL",G,h3),
 ("H4 goes flat only before rare very bad days","FAIL",G,bt(h4)),
 ("H5 sizes by the range of the bar it fills on","FAIL",G,bt(h5)),
 ("H6 skips names that gap up at the fill open","FAIL",G,bt(h6)),
 ("H8 scales by full-sample volatility","FAIL",G,bt(h8)),
 ("H10 leaks on ten bars of 300 only","FAIL",G,bt(h10)),
 ("H12 one symbol of five leaks","FAIL",G,bt(h12)),
 ("H13 leaks on month starts only","FAIL",G,bt(h13)),
 ("H14 Sharpe drops flat days","FAIL",G,h14),
 ("H16 claims 5 bps slippage, pays none","FAIL",G,h16),
 ("H17 credits double the cash rate","FAIL",R,h17),
 ("H18 credits double the dividend","FAIL",S,h18),
 ("H19 charges no fees at all (disclosed limit)","FAIL",G,h19),
 ("C1 clean momentum","PASS",G,bt(c1)),
 ("C2 clean monthly rebalance","PASS",G,bt(c2)),
 ("C3 clean expanding volatility scaling","PASS",G,bt(c3)),
 ("C4 clean seeded random entries","PASS",G,bt(c4)),
 ("C5 clean trailing volume filter","PASS",G,bt(c5)),
 ("C6 clean constant weights with split and dividend","PASS",S,bt(c6)),
 ("C7 clean, fills at next close","PASS",G,bt(c7,ExecutionConfig(fill_timing="next_close"))),
]
def score(job):
    i, seed = job; name, exp, mk, b = CASES[i]; m = mk()
    try:
        r0 = b(m); c = certify(b, m, r=32, seed=seed)
        return i, seed, c.overall if hasattr(c,"overall") else c.verdict, [f"{p.probe} {p.detected}/{p.live}" for p in c.results if p.verdict=="FAIL"], len(r0.fills), sum(p.errors for p in c.results)
    except Exception as e:
        return i, seed, "ERROR "+repr(e)[:120], [], 0, 0
if __name__ == "__main__":
    t0=time.time(); seeds=range(int(sys.argv[1]) if len(sys.argv)>1 else 1)
    out={}
    with ProcessPoolExecutor() as ex:
        for r in ex.map(score, [(i,s) for i in range(len(CASES)) for s in seeds]): out.setdefault(r[0],[]).append(r)
    for i,rs in out.items():
        n,e,_,_=CASES[i]; v=[r[2] for r in rs]
        print(f"{'ok ' if all(x==e for x in v) else 'BAD'} | {n} | want {e} | got {e}x{v.count(e)}/{len(v)} {sorted(set(v))} | fills {rs[0][4]} err {rs[0][5]} | {rs[0][3]}")
    print(round(time.time()-t0),"s")
