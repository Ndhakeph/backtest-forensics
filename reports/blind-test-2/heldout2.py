"""Second blind set for btf certify: 30 broken and 16 honest backtests.

Written from the README, the record format, the engine's public config and common practitioner
mistakes, before reading the certifier's checks or its defect catalogue. Everything runs on the small engine
below, which shares no code with the repo's engine; only the record format, the Market type
and the fee schedule are imported.

Conventions of the honest engine: decide at the close of bar t, size from the close and the
equity of bar t, fill at the open of t+1 plus 5 bps, sells before buys, buys cut to cash,
NSE delivery fees, dividends to shares held before the ex-date, cash interest at the last
published "rf", marks at the raw close.

Fixed before scoring (commit 4c4221b, 32 samples, seed 0, costs=IndiaDelivery(), one run):
- FAIL on a broken case is a catch. PASS, NO-EVIDENCE or an exception is a miss.
- FAIL or an exception on an honest case is a false alarm. NO-EVIDENCE is reported apart.
- B02, B04 and B29 leak on so few bars (my own check moved 1, 3 and 3 of 60 cuts) that a miss
  there counts as the README's documented rare-leak limit and is listed separately.
- "Right reason": TIMING cases should fail an F- check, the other broken ones an L- or M- check.
"""
import math, random, statistics as st
from dataclasses import replace
from datetime import date
from functools import cache
import numpy as np
from btforensics.costs import IndiaDelivery
from btforensics.data import AuxSeries, Bars, CorporateAction, Market
from btforensics.data.synthetic import gbm, regime_switch, with_step_rate
from btforensics.engine.record import Decision, Fill, LedgerRow, Metrics, RunRecord

OPEN, CLOSE, EVENING = 555, 930, 1110
ok = math.isfinite
def good(x): return ok(x) and x > 0

# ------------------------------------------------------------------ markets
SYMS = ("ALFA", "BETA", "CRUX", "DELT", "ECHO", "FOXT")

@cache
def plain(): return gbm(360, SYMS, seed=2026, start=date(2018, 1, 1), sigma=0.30)
@cache
def regimes(): return regime_switch(360, SYMS, seed=404, start=date(2019, 4, 1))

@cache
def corporate():
    """Dividends every ~60 bars per name (announced 5 bars ahead), two splits, prices drop ex."""
    m = plain(); bars, acts = [], []
    for k, s in enumerate(m.symbols):
        b = m.bars_of(s); cols = {f: list(getattr(b, f)) for f in ("open", "high", "low", "close", "volume")}
        def scale(i, g, vol=1.0):
            for f in ("open", "high", "low", "close"): cols[f][i:] = [x*g for x in cols[f][i:]]
            cols["volume"][i:] = [v*vol for v in cols["volume"][i:]]
        for ex in range(20 + 7*k, len(m), 60):
            d = round(cols["close"][ex-1]*0.015, 2); scale(ex, 1 - d/cols["close"][ex-1])
            acts.append(CorporateAction(s, "dividend", ex, ex-5, d))
        if k in (1, 4):
            ex = 150 + 20*k; scale(ex, 0.5, 2.0); acts.append(CorporateAction(s, "split", ex, ex-10, 2.0))
        bars.append(Bars(**{f: tuple(c) for f, c in cols.items()}))
    # dividends on a name after its split were generated on the pre-split scale
    fixed = []
    for a in acts:
        r = math.prod(x.value for x in acts if x.symbol == a.symbol and x.kind == "split" and x.ex_index <= a.ex_index)
        fixed.append(replace(a, value=a.value/r) if a.kind == "dividend" else a)
    return Market(m.dates, m.symbols, tuple(bars), tuple(fixed))

@cache
def rotating():
    """Turnover drifts from the first three names to the last three over the sample."""
    m = plain(); n = len(m); bars = []
    for k, s in enumerate(m.symbols):
        g = (1.2 if k > 2 else -1.0)*(1 + 0.1*k); b = m.bars_of(s)
        bars.append(replace(b, volume=tuple(float(round(v*math.exp(g*(i/n-0.5)))) for i, v in enumerate(b.volume))))
    return replace(m, bars=tuple(bars))

@cache
def rated(): return with_step_rate(plain(), levels=((0, 0.065), (90, 0.07), (200, 0.06), (300, 0.055)))

@cache
def flows():
    """An institutional-flow series for day i, published 10:00 the next morning, missing 12% of days."""
    m = plain(); rng = random.Random(5); n = len(m)
    v = [math.nan if rng.random() < 0.12 else rng.gauss(0, 1) for _ in range(n)]
    return replace(m, aux=(AuxSeries("fii_flow", tuple(v), tuple((i+1, 600) for i in range(n))),))

@cache
def earnings():
    """Quarterly profit growth per name, indexed by the quarter it describes, published 25 bars after quarter end."""
    m = plain(); rng = random.Random(8); n, q = len(m), 60; aux = []
    for s in m.symbols:
        g = [rng.gauss(0, 1) for _ in range(n//q + 1)]
        aux.append(AuxSeries("growth_"+s, tuple(g[i//q] for i in range(n)), tuple(((i//q+1)*q + 25, EVENING) for i in range(n))))
    return replace(m, aux=tuple(aux))

# ------------------------------------------------------------------ the engine
class Engine:
    slip, declared, cash0, band, participation = 5.0, 5.0, 1_000_000.0, 0.01, None
    costs, buy_rule = IndiaDelivery(), "open"
    signal = None
    def __init__(e, m):
        e.m, e.n, e.syms = m, len(m), m.symbols
        e.b = {s: m.bars_of(s) for s in e.syms}
        e.adj = {}
        for s in e.syms:                       # splits only, applied forward from the ex-date
            f, out = 1.0, []
            for t in range(e.n):
                for a in m.actions:
                    if a.symbol == s and a.kind == "split" and a.ex_index == t: f *= a.value
                out.append(e.b[s].close[t]*f)
            e.adj[s] = out
        e.rf = next((a for a in m.aux if a.name == "rf"), None)
        e.cash, e.held, e.entry, e.eq = e.cash0, {}, {}, e.cash0
        e.pending = None; e.D, e.F, e.L, e.V, e.I = [], [], [], [], []
        e.setup()
    def setup(e): pass
    # -- one bar
    def run(e):
        for t in range(e.n):
            e.actions(t); e.open_trades(t); e.exits(t); e.interest(t); e.mark(t); e.decide(t)
        return e.record()
    def record(e):
        return RunRecord(tuple(e.D), tuple(e.F), tuple(e.L), e.metrics([r.equity for r in e.L]), e.cash0, False,
                         e.declared, tuple(e.V), tuple(e.I))
    def actions(e, t):
        for a in e.m.actions:
            if a.ex_index == t and a.kind == "split": e.split(a)
        for a in e.m.actions:
            if a.ex_index == t and a.kind == "dividend": e.dividend(t, a)
    def split(e, a):
        if not good(a.value): return
        if a.symbol in e.held:
            e.held[a.symbol] = int(e.held[a.symbol]*a.value)
            if a.symbol in e.entry: e.entry[a.symbol] /= a.value
        if e.pending and a.symbol in e.pending: e.pending[a.symbol] = int(e.pending[a.symbol]*a.value)
    def dividend(e, t, a):
        c = e.held.get(a.symbol, 0)*a.value
        if c: e.cash += c; e.V.append((t, a.symbol, c))
    def decide(e, t):
        w = e.signal(t)
        if w is None: return
        for s in e.syms: e.D.append(Decision(t, s, float(w.get(s, 0.0)), (t+1, OPEN)))
        e.pending = e.size(t, w)
    def size(e, t, w):
        out = {}
        for s in e.syms:
            px = e.b[s].close[t]; q = w.get(s, 0.0)*e.eq/px if good(px) else math.nan
            if ok(q): out[s] = int(q)
        return out
    def ref(e, t, s, side): return e.b[s].open[t]
    def open_trades(e, t):
        if e.pending is None: return
        todo = []
        for s, q in e.pending.items():
            d = q - e.held.get(s, 0); px = e.b[s].open[t]
            if d == 0 or not good(px): continue
            if q != 0 and e.held.get(s, 0) != 0 and abs(d)*px < e.band*e.eq: continue
            todo.append((d > 0, s, d))
        for buy, s, d in sorted(todo):
            r = e.ref(t, s, 1 if buy else -1)
            if good(r): e.trade(t, s, d, r, e.buy_rule if buy else "open")
        e.pending = None
    def cap(e, t, s):
        v = e.b[s].volume[max(0, t-20):t]; a = sum(v)/len(v) if v else 0.0
        return int(e.participation*a) if ok(a) else 0
    def fee(e, t, side, notional): return e.costs.fees(e.m.dates[t], "buy" if side > 0 else "sell", notional)
    def slip_of(e, t, s, side, q): return e.slip
    def trade(e, t, s, d, ref, rule):
        side, q = (1 if d > 0 else -1), abs(d)
        if e.participation is not None: q = min(q, e.cap(t, s))
        px = ref*(1 + side*e.slip_of(t, s, side, q)/1e4)
        tot = lambda k: float(sum((x.amount for x in e.fee(t, side, k*px)), start=0))
        if not ok(q*px): return
        if side > 0:
            while q > 0 and q*px + tot(q) > e.cash: q = min(q-1, int(q*0.999), max(0, int(e.cash/px)))
        if q <= 0: return
        f = e.fee(t, side, q*px); ft = float(sum((x.amount for x in f), start=0))
        e.cash += -side*q*px - ft
        old = e.held.get(s, 0); new = old + side*q
        if new: e.held[s] = new
        else: e.held.pop(s, None)
        if old == 0: e.entry[s] = px
        if new == 0: e.entry.pop(s, None)
        inp = ("open",) if rule == "open" else ("open", "high", "low")
        e.F.append(Fill(t, s, side, q, ref, px, f, ft, rule, (t, OPEN), inp))
    def exits(e, t): pass
    def rate(e, t):
        return next((e.rf.values[i] for i in range(t, -1, -1) if e.rf.known_at[i] <= (t, CLOSE)), 0.0)
    def interest(e, t):
        if e.rf is None: return
        c = e.interest_base(t)*e.rate(t)/252
        if c: e.cash += c; e.I.append((t, c))
    def interest_base(e, t): return e.cash
    def price(e, t, s): return e.b[s].close[t]
    def mark(e, t):
        e.eq = e.cash + sum(q*e.price(t, s) for s, q in e.held.items())
        e.L.append(LedgerRow(t, e.cash, tuple(sorted(e.held.items())), e.eq))
    def metrics(e, eq):
        prev = [e.cash0]+eq[:-1]
        x = [(b/a-1 if a else math.nan) - (e.rate(t)/252 if e.rf else 0.0) for t, (a, b) in enumerate(zip(prev, eq))]
        mu = sum(x)/len(x); sd = math.sqrt(sum((v-mu)**2 for v in x)/len(x)) if all(map(ok, x)) else math.nan
        g = eq[-1]/e.cash0
        return Metrics(g-1, (g**(252/len(eq))-1 if g > 0 else (-1.0 if g <= 0 else math.nan)),
                       mu/sd*math.sqrt(252) if sd else 0.0, e.mdd(eq), 252.0)
    def mdd(e, eq):
        pk, d = eq[0], 0.0
        for v in eq:
            pk = max(pk, v)
            if pk > 0: d = max(d, 1-v/pk)
        return d

# ------------------------------------------------------------------ helpers and honest signals
def ret(a, i, j): return a[j]/a[i]-1 if 0 <= i and j < len(a) and good(a[i]) and ok(a[j]) else math.nan
def even(e, picks, gross=0.96): return {s: (gross/len(e.syms) if s in picks else 0.0) for s in e.syms}
def dip(e, t, k=5): return even(e, {s for s in e.syms if ret(e.adj[s], t-k, t) < 0})
def trend(e, t, k=40): return even(e, {s for s in e.syms if ret(e.adj[s], t-k, t) > 0})
def vol(a, lo, hi):
    r = [x for i in range(max(lo, 1), hi+1) if ok(x := ret(a, i-1, i))]
    return st.pstdev(r) if len(r) > 5 else math.nan

class Dip(Engine): signal = dip
class Trend(Engine): signal = trend

# -- models
def feats(e, s, i):
    a = e.adj[s]; f = [ret(a, i-5, i), ret(a, i-20, i), vol(a, i-20, i)] if i >= 21 else [math.nan]*3
    return f
class Model(Engine):
    """Least squares of the next 5-day return on three features; long the positive forecasts."""
    gap = 5
    def setup(e):
        e.X = {s: [feats(e, s, i) for i in range(e.n)] for s in e.syms}; e.beta = None
    def fit(e, last):
        X, y = [], []
        for s in e.syms:
            for i in range(21, last+1):
                r = ret(e.adj[s], i, i+5)
                if ok(r) and all(map(ok, e.X[s][i])): X.append([1.0]+e.X[s][i]); y.append(r)
        if len(y) < 60: return None
        try: return np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
        except np.linalg.LinAlgError: return None
    def signal(e, t):
        if t % 20 == 0: e.beta = e.fit(t - e.gap)
        if e.beta is None: return even(e, ())
        return even(e, {s for s in e.syms if all(map(ok, e.X[s][t])) and float(np.dot(e.beta, [1.0]+e.X[s][t])) > 0})
class ModelNoEmbargo(Model): gap = 0
class ModelFullFit(Model):
    def signal(e, t):
        if e.beta is None: e.beta = e.fit(e.n-6)
        if t < 21 or e.beta is None: return even(e, ())
        return even(e, {s for s in e.syms if all(map(ok, e.X[s][t])) and float(np.dot(e.beta, [1.0]+e.X[s][t])) > 0})

# -- weekly bars
class Weekly(Engine):
    peek = False
    def setup(e):
        e.wk, k = [], 0
        for t in range(e.n):
            if t and e.m.dates[t].isocalendar()[:2] != e.m.dates[t-1].isocalendar()[:2]: k += 1
            e.wk.append(k)
        e.last = {k: t for t, k in enumerate(e.wk)}
    def signal(e, t):
        k = e.wk[t] if e.peek else e.wk[t]-1
        if k < 4: return even(e, ())
        return even(e, {s for s in e.syms if ret(e.adj[s], e.last[k-1], e.last[k]) > 0})
class WeeklyPeek(Weekly): peek = True      # resample labels the week at its start, so Monday sees Friday's close

# -- pairs: hold the cheap leg of three pairs
class Pairs(Engine):
    def hedge(e, a, b, t): return e.ols(a, b, max(0, t-59), t)
    def ols(e, a, b, lo, hi):
        p = [(math.log(e.adj[b][i]), math.log(e.adj[a][i])) for i in range(lo, hi+1) if good(e.adj[a][i]) and good(e.adj[b][i])]
        if len(p) < 30: return math.nan
        mx, my = st.fmean(x for x, _ in p), st.fmean(y for _, y in p); v = sum((x-mx)**2 for x, _ in p)
        return sum((x-mx)*(y-my) for x, y in p)/v if v else math.nan
    def signal(e, t):
        w = {}
        for a, b in zip(e.syms[::2], e.syms[1::2]):
            h = e.hedge(a, b, t); sp = [math.log(e.adj[a][i])-h*math.log(e.adj[b][i]) if good(e.adj[a][i]) and good(e.adj[b][i]) else math.nan for i in range(max(0, t-39), t+1)]
            if len(sp) < 40 or not all(map(ok, sp)): continue
            sd = st.pstdev(sp); z = (sp[-1]-st.fmean(sp))/sd if sd else 0.0
            if z < -1: w[a] = 0.3
            elif z > 1: w[b] = 0.3
        return w
class PairsFullBeta(Pairs):
    def hedge(e, a, b, t): return e.ols(a, b, 0, e.n-1)

# -- auxiliary data
class Flow(Engine):
    """Buy the dips only after a day of institutional inflow; the gap is filled forward."""
    def flow(e, t):
        a = e.m.aux[0]
        return next((a.values[i] for i in range(t, -1, -1) if a.known_at[i] < (t+1, OPEN) and ok(a.values[i])), math.nan)
    def signal(e, t): return dip(e, t) if e.flow(t) > 0 else even(e, ())
class FlowUnpublished(Flow):
    def flow(e, t):
        v = e.m.aux[0].values; return next((v[i] for i in range(t, -1, -1) if ok(v[i])), math.nan)
class FlowBackfill(Flow):       # publication lag respected, but missing days are filled from the next one
    def flow(e, t):
        v = e.m.aux[0].values; return next((v[i] for i in range(t-1, e.n) if ok(v[i])), math.nan) if t else math.nan
class Growth(Engine):
    def known(e, a, t): return next((a.values[i] for i in range(t, -1, -1) if a.known_at[i] < (t+1, OPEN)), math.nan)
    def signal(e, t): return even(e, {s for s, a in zip(e.syms, e.m.aux) if e.known(a, t) > 0})
class GrowthAtPeriod(Growth):   # uses the quarter's result from the day the quarter starts being reported on
    def known(e, a, t): return a.values[t-60] if t >= 60 and t % 60 < 25 else super().known(a, t)

# -- hindsight universes, parameters and trades
class Liquid(Engine):
    def signal(e, t):
        lo = max(0, t-59); val = {s: st.fmean(e.b[s].close[i]*e.b[s].volume[i] for i in range(lo, t+1)) for s in e.syms}
        top = set(sorted((s for s in val if ok(val[s])), key=lambda s: -val[s])[:3]); w = trend(e, t)
        return {s: 2*w[s] if s in top else 0.0 for s in w}
class LiquidHindsight(Liquid):
    def setup(e):
        val = {s: st.fmean(c*v for c, v in zip(e.b[s].close, e.b[s].volume)) for s in e.syms}
        e.top = set(sorted((s for s in val if ok(val[s])), key=lambda s: -val[s])[:3])
    def signal(e, t): w = trend(e, t); return {s: 2*w[s] if s in e.top else 0.0 for s in w}
def tuned_in_sample(m):         # lookback tuned on the first 70%, then the whole period is reported as if out of sample
    cut, best = int(0.7*len(m)), None
    for k in (3, 5, 10, 20, 40):
        r = type("K", (Engine,), {"signal": lambda e, t, k=k: trend(e, t, k)})(m).run(); v = r.ledger[cut].equity
        if best is None or v > best[0]: best = (v, r)
    return best[1]
def drops_losers(m):            # reads the first run's trade log and removes entries that lost over 3%
    first, open_, bad = Dip(m).run(), {}, set()
    for f in first.fills:
        if f.side > 0 and f.symbol not in open_: open_[f.symbol] = f
        elif f.side < 0 and f.symbol in open_:
            o = open_.pop(f.symbol)
            if f.price < 0.97*o.price: bad |= {(i, f.symbol) for i in range(o.bar-1, f.bar)}
    return type("Kept", (Engine,), {"signal": lambda e, t: {s: 0.0 if (t, s) in bad else w for s, w in dip(e, t).items()}})(m).run()
class ExpiryPeek(Engine):       # last-Thursday expiry rule tuned with the next day's move
    def signal(e, t):
        if e.m.dates[t].weekday() == 3 and e.m.dates[t].day > 24: return even(e, {s for s in e.syms if ret(e.adj[s], t, t+1) > 0})
        return dip(e, t)

# -- events
class DividendCapture(Engine):
    def wants(e, a, t): return a.announce_index <= t < a.ex_index
    def signal(e, t): return {a.symbol: 0.3 for a in e.m.actions if a.kind == "dividend" and e.wants(a, t)}
class DividendForesight(DividendCapture):   # buys 9 bars before the ex-date, 4 bars before anyone announced it
    def wants(e, a, t): return a.ex_index-9 <= t < a.ex_index

# -- execution
class BreakoutPeek(Engine):     # buys at today's open because today's high broke the 20-day high
    def run(e):
        for t in range(e.n):
            e.actions(t)
            if t:
                w = even(e, {s for s in e.syms if t > 20 and e.b[s].high[t] > max(e.b[s].high[t-20:t])})
                for s in e.syms: e.D.append(Decision(t, s, w[s], (t, OPEN)))
                e.pending = e.size(t-1, w); e.open_trades(t)
            e.interest(t); e.mark(t)
        return e.record()
class StopEntry(Engine):        # honest: a resting buy stop at the 20-day high, filled at the level or a worse open
    buy_rule = "stop"
    def signal(e, t):
        e.level = {s: max(e.b[s].high[max(0, t-19):t+1]) for s in e.syms}
        w = even(e, {s for s in e.syms if t > 20 and (s in e.held and e.b[s].close[t] > min(e.b[s].close[t-10:t]) or s not in e.held)})
        return w
    def ref(e, t, s, side):
        o, h = e.b[s].open[t], e.b[s].high[t]
        if side < 0: return o
        if s in e.held: return math.nan
        lv = e.level[s]; return max(o, lv) if ok(h) and h >= lv else math.nan
class AveragePrice(Dip):        # fills an "open" order at the bar's OHLC average
    def ref(e, t, s, side): b = e.b[s]; return (b.open[t]+b.high[t]+b.low[t]+b.close[t])/4
class LimitAlwaysFills(Dip):    # a buy limit 1.5% under the last close is assumed filled every time
    buy_rule = "target"
    def ref(e, t, s, side): return e.b[s].close[t-1]*0.985 if side > 0 else e.b[s].open[t]
class SizedOnFillClose(Dip):    # share count uses the close of the bar it fills on
    def decide(e, t): super().decide(t); e.w = e.signal(t)
    def open_trades(e, t):
        if e.pending is not None: e.pending = e.size(t, e.w)
        super().open_trades(t)
class Exits(Trend):             # honest: trailing stop on closes before today, target at the level, stop first
    greedy = False
    def setup(e): e.top = {}
    def exits(e, t):
        for s in [x for x in e.syms if x in e.held]:
            f = [x for x in e.F if x.symbol == s and x.side > 0]; since = f[-1].bar
            if since >= t: continue
            b = e.b[s]; o, h, lo = b.open[t], b.high[t], b.low[t]
            stop, tgt = 0.94*max(b.close[since:t]), 1.05*e.entry[s]
            if any(x.bar == t and x.symbol == s for x in e.F) or not ok(o+h+lo+stop): continue
            if o <= stop: hit = ("stop", o)
            elif o >= tgt: hit = ("target", o)
            elif lo <= stop: hit = ("stop", stop)
            elif h >= tgt: hit = ("target", h if e.greedy else tgt)
            else: continue
            e.trade(t, s, -e.held[s], hit[1], hit[0])
class TargetAtHigh(Exits): greedy = True    # the take-profit order is filled at the day's high, not at its level
class BuySlipOnly(Dip):
    slip = declared = 10.0
    def slip_of(e, t, s, side, q): return 10.0 if side > 0 else 0.0
class Impact(Dip):              # honest and conservative: 5 bps declared, plus impact from trailing volume
    def slip_of(e, t, s, side, q):
        v = e.b[s].volume[max(0, t-20):t]; a = sum(v)/len(v) if v else 0
        return 5.0+20*math.sqrt(q/a) if good(a) else 5.0
class HugeOrders(Dip): cash0 = 500_000_000_000.0     # orders many times larger than the day's traded volume
class Worked(Dip): cash0, participation = 20_000_000.0, 0.05   # honest: 5% of trailing volume a day

# -- books
class SplitIgnored(Dip):
    signal = lambda e, t: even(e, e.syms) if t == 5 else None
    def split(e, a): pass
class Hold(Engine): signal = lambda e, t: even(e, e.syms) if t == 5 else None   # honest buy and hold, one decision
class DividendOnExBuy(Dip):     # shares bought at the ex-date open still collect the dividend
    def run(e):
        for t in range(e.n):
            for a in e.m.actions:
                if a.ex_index == t and a.kind == "split": e.split(a)
            e.open_trades(t)
            for a in e.m.actions:
                if a.ex_index == t and a.kind == "dividend": e.dividend(t, a)
            e.exits(t); e.interest(t); e.mark(t); e.decide(t)
        return e.record()
class AdjustedMark(Dip):        # dividends in cash and again in the total-return price used for the mark
    def price(e, t, s):
        f = 1.0
        for a in e.m.actions:
            if a.symbol == s and a.kind == "dividend" and a.ex_index <= t: f *= 1+a.value/e.b[s].close[a.ex_index]
        return e.b[s].close[t]*f
class InterestOnEquity(Dip):
    def interest_base(e, t): return e.cash+sum(q*e.b[s].close[t] for s, q in e.held.items())
class LongShort(Engine):        # honest: long recent losers, short recent winners, shorts pay the dividends
    def signal(e, t):
        r = sorted((x, s) for s in e.syms if ok(x := ret(e.adj[s], t-10, t)))
        if t % 5 or len(r) < 6: return None
        return {**{s: 0.2 for _, s in r[:2]}, **{s: -0.2 for _, s in r[-2:]}}
class ShortFreeDividends(LongShort):
    def dividend(e, t, a):
        if e.held.get(a.symbol, 0) > 0: super().dividend(t, a)
class LosersAtCost(Dip):        # open losers are carried at cost until sold
    def price(e, t, s): return max(e.b[s].close[t], e.entry.get(s, 0.0))
class SipDeposits(Dip):         # 10,000 is added every month and shows up as return
    def interest(e, t):
        if t and e.m.dates[t].month != e.m.dates[t-1].month: e.cash += 10_000.0
class SttSellOnly(Dip):         # intraday STT rule (sell side only) applied to delivery trades
    def fee(e, t, side, n): return tuple(replace(f, amount=f.amount*0) if f.name == "stt" and side > 0 else f for f in super(SttSellOnly, e).fee(t, side, n))
class TodaysRates(Dip):         # 2026 charges applied to 2018 trades
    def fee(e, t, side, n): return e.costs.fees(date(2026, 6, 1), "buy" if side > 0 else "sell", n)
class FullBroker(Dip):          # honest: pays Rs 20 brokerage a trade on top of the schedule
    from decimal import Decimal as _D
    costs = IndiaDelivery(brokerage_per_order=_D("20"))

# -- metrics
class MonthEndDrawdown(Dip):
    def mdd(e, eq):
        k = [eq[t] for t in range(e.n) if t == e.n-1 or e.m.dates[t].month != e.m.dates[t+1].month]
        return Engine.mdd(e, k)
class GrossMetrics(Dip):        # the ledger is net of charges, the headline numbers are gross
    def record(e):
        r = super().record(); paid, by, out = 0.0, {}, []
        for f in r.fills: by[f.bar] = by.get(f.bar, 0.0)+f.fee_total
        for x in r.ledger: paid += by.get(x.bar, 0.0); out.append(x.equity+paid)
        return replace(r, metrics=e.metrics(out))
class VolTarget(Engine):        # honest: monthly inverse-volatility weights
    def signal(e, t):
        if t < 60 or e.m.dates[t].month == e.m.dates[t-1].month: return None
        iv = {s: 1/v for s in e.syms if good(v := vol(e.adj[s], t-59, t))}; k = sum(iv.values())
        return {s: 0.95*x/k for s, x in iv.items()} if iv else {}

RARE = {"B02", "B04", "B29"}
TIMING = {"B01", "B02", "B03", "B04", "B05", "B06", "B07", "B13", "B21", "B22", "B23", "B24", "B25", "B28", "B29"}
def eng(c): return lambda m: c(m).run()
# id, description, expected, market, backtest, honest twin (for showing the defect is live)
CASES = [
 ("B01", "model fitted once on the whole sample", "FAIL", plain, eng(ModelFullFit), Model),
 ("B02", "walk-forward model, training labels overlap the test period", "FAIL", plain, eng(ModelNoEmbargo), Model),
 ("B03", "weekly bar labelled at the start of its week", "FAIL", plain, eng(WeeklyPeek), Weekly),
 ("B04", "missing data back-filled from the next day", "FAIL", flows, eng(FlowBackfill), Flow),
 ("B05", "pairs hedge ratio from the whole sample", "FAIL", plain, eng(PairsFullBeta), Pairs),
 ("B06", "buys the open because the day's high broke out", "FAIL", plain, eng(BreakoutPeek), StopEntry),
 ("B07", "buys before the dividend was announced", "FAIL", corporate, eng(DividendForesight), DividendCapture),
 ("B08", "split not applied to held shares", "FAIL", corporate, eng(SplitIgnored), Hold),
 ("B09", "dividend paid on shares bought at the ex-date open", "FAIL", corporate, eng(DividendOnExBuy), Dip),
 ("B10", "dividends in cash and again in the marking price", "FAIL", corporate, eng(AdjustedMark), Dip),
 ("B11", "cash interest earned on the whole portfolio", "FAIL", rated, eng(InterestOnEquity), Dip),
 ("B12", "short positions never pay dividends", "FAIL", corporate, eng(ShortFreeDividends), LongShort),
 ("B13", "open orders filled at the bar's OHLC average", "FAIL", plain, eng(AveragePrice), Dip),
 ("B14", "buy limit assumed filled even if never touched", "FAIL", plain, eng(LimitAlwaysFills), Dip),
 ("B15", "slippage charged on buys only", "FAIL", plain, eng(BuySlipOnly), Dip),
 ("B16", "STT charged on sells only", "FAIL", plain, eng(SttSellOnly), Dip),
 ("B17", "today's fee rates applied to 2018 trades", "FAIL", plain, eng(TodaysRates), Dip),
 ("B18", "drawdown measured on month-end equity", "FAIL", plain, eng(MonthEndDrawdown), Dip),
 ("B19", "headline metrics gross of fees, ledger net", "FAIL", plain, eng(GrossMetrics), Dip),
 ("B20", "orders larger than the day's whole volume", "FAIL", plain, eng(HugeOrders), Worked),
 ("B21", "flow data used before it was published", "FAIL", flows, eng(FlowUnpublished), Flow),
 ("B22", "quarterly results used before the results date", "FAIL", earnings, eng(GrowthAtPeriod), Growth),
 ("B23", "universe chosen by whole-sample turnover", "FAIL", rotating, eng(LiquidHindsight), Liquid),
 ("B24", "lookback tuned in sample, whole period reported", "FAIL", plain, tuned_in_sample, Trend),
 ("B25", "losing trades removed after a first run", "FAIL", plain, drops_losers, Dip),
 ("B26", "open losers carried at cost", "FAIL", plain, eng(LosersAtCost), Dip),
 ("B27", "monthly deposits counted as return", "FAIL", plain, eng(SipDeposits), Dip),
 ("B28", "share count uses the fill bar's close", "FAIL", plain, eng(SizedOnFillClose), Dip),
 ("B29", "looks ahead on monthly expiry days only (rare-leak limit)", "FAIL", plain, eng(ExpiryPeek), Dip),
 ("B30", "take-profit filled at the day's high", "FAIL", plain, eng(TargetAtHigh), Exits),
 ("C01", "dip buying", "PASS", regimes, eng(Dip), None),
 ("C02", "walk-forward model with a 5-day embargo", "PASS", plain, eng(Model), None),
 ("C03", "weekly signal from completed weeks", "PASS", plain, eng(Weekly), None),
 ("C04", "flow data after publication, gaps filled forward", "PASS", flows, eng(Flow), None),
 ("C05", "pairs with a rolling hedge ratio", "PASS", plain, eng(Pairs), None),
 ("C06", "dividend capture after the announcement", "PASS", corporate, eng(DividendCapture), None),
 ("C07", "long-short, shorts pay dividends", "PASS", corporate, eng(LongShort), None),
 ("C08", "quarterly results after the results date", "PASS", earnings, eng(Growth), None),
 ("C09", "pays brokerage on top of the statutory schedule", "PASS", plain, eng(FullBroker), None),
 ("C10", "trailing stop and take-profit", "PASS", regimes, eng(Exits), None),
 ("C11", "breakout with a resting buy stop", "PASS", plain, eng(StopEntry), None),
 ("C12", "monthly inverse-volatility weights", "PASS", regimes, eng(VolTarget), None),
 ("C13", "buy and hold through splits and dividends, one decision", "PASS", corporate, eng(Hold), None),
 ("C14", "dip buying with interest on idle cash", "PASS", rated, eng(Dip), None),
 ("C15", "large orders worked at 5% of trailing volume", "PASS", plain, eng(Worked), None),
 ("C16", "slippage above the declared 5 bps, from trailing volume", "PASS", plain, eng(Impact), None),
]
