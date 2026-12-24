"""My own label check, independent of the certifier. Broken: differs from the honest twin.
Honest: scramble every print at or after a cut; earlier decisions and fills must not move."""
import random, sys, time
from heldout2 import *
from btforensics.data.market import FIELDS
def scramble(m, cut, rng):   # change every cell printing at/after instant `cut`, keeping bars valid
    ch={}
    for s in m.symbols:
        b=m.bars_of(s)
        for i in range(max(0,cut[0]),len(m)):
            if (i,OPEN)>=cut:
                k=rng.uniform(.7,1.4)
                for f in FIELDS: ch[("bar",s,f,i)]=getattr(b,f)[i]*(k if f!="volume" else rng.uniform(.3,3))
            elif (i,CLOSE)>=cut:
                o=b.open[i]; c=o*rng.uniform(.8,1.25)
                ch[("bar",s,"close",i)]=c; ch[("bar",s,"high",i)]=max(o,c)*rng.uniform(1,1.1); ch[("bar",s,"low",i)]=min(o,c)*rng.uniform(.9,1); ch[("bar",s,"volume",i)]=b.volume[i]*rng.uniform(.3,3)
    for a in m.aux:
        for i in range(len(m)):
            if a.known_at[i]>=cut and ok(a.values[i]): ch[("aux",a.name,"value",i)]=a.values[i]*rng.uniform(-2,2)
    for j,a in enumerate(m.actions):
        if (a.announce_index,CLOSE)>=cut: ch[("action",str(j),"value",0)]=a.value*rng.choice([.5,2,3]) if a.kind=="dividend" else 3.0
    return m.with_values(ch)
def moved(bt,m,r0,cut,rng):
    r=bt(scramble(m,cut,rng))
    # an open-time fill may depend on nothing at/after its close; stops may read their own bar's range
    d=lambda x:[y for y in x.decisions if y.exec_time<=cut]
    f=lambda x:[y for y in x.fills if (y.exec_time<cut if y.rule=="open" and cut[1]==OPEN else y.exec_time<=cut if y.rule=="open" else (y.bar,CLOSE)<cut)]
    return d(r)!=d(r0) or f(r)!=f(r0)
def job(i):
    cid,desc,exp,mk,bt,twin=CASES[i]
    m=mk(); m.validate(); r=bt(m); assert r==bt(m); rng=random.Random(cid)
    ks=rng.sample(range(25,len(m)-2),60); mv=[sum(moved(bt,m,r,(k,c),rng) for k in ks) for c in (OPEN,CLOSE)]
    tr=0
    for k in ks[:30]:
        x=bt(m.truncate(k+1)); tr+=[d for d in x.decisions if d.bar<=k]!=[d for d in r.decisions if d.bar<=k] or list(x.fills)!=[f for f in r.fills if f.bar<=k]
    msg=f"{cid} {exp} fills {len(r.fills):4d} ret {r.metrics.total_return:+.3f} sh {r.metrics.sharpe:+.2f} | moved open {mv[0]}/60 close {mv[1]}/60 truncated {tr}/30"
    if twin:
        h=twin(m).run(); D={(d.bar,d.symbol):d.weight for d in h.decisions}
        diff={d.bar for d in r.decisions if D.get((d.bar,d.symbol),0.0)!=d.weight}
        msg+=f" | twin ret {h.metrics.total_return:+.3f} differs={h!=r} on {len(diff)} decision bars"
    return msg
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        for x in ex.map(job,range(len(CASES))): print(x,flush=True)
