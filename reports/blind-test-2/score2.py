"""Score the second blind set once. Usage: python score2.py [seed] [samples]"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from heldout2 import CASES, TIMING, IndiaDelivery
from btforensics.integrity import certify
def go(j):
    i, seed, r = j; cid, desc, exp, mk, bt, _ = CASES[i]; t = time.time()
    try:
        c = certify(bt, mk(), r=r, seed=seed, costs=IndiaDelivery())
        v = str(c.verdict); res = [(p.probe, str(p.verdict), p.detected, p.live, p.errors) for p in c.results]
    except Exception as e: v, res = "ERROR", [(repr(e)[:300], "", 0, 0, 0)]
    fails = [x for x in res if x[1] == "FAIL"]
    right = any(x[0].startswith("F-") == (cid in TIMING) for x in fails)
    return dict(id=cid, desc=desc, expected=exp, got=v, right_reason=right if exp == "FAIL" else None, fails=fails, results=res, s=round(time.time()-t, 1))
if __name__ == "__main__":
    seed, r = (int(x) for x in (sys.argv[1:]+["0", "32"][len(sys.argv)-1:]))
    with ProcessPoolExecutor(4) as ex: out = list(ex.map(go, [(i, seed, r) for i in range(len(CASES))]))
    json.dump(out, open(f"scores-seed{seed}-r{r}.json", "w"), indent=1)
    for o in out: print("ok  " if o["got"] == o["expected"] else "BAD ", o["id"], o["got"], o["right_reason"], [f"{x[0]} {x[2]}/{x[3]}" + (f" err{x[4]}" if x[4] else "") for x in o["fails"]] or [x[0] for x in o["results"] if x[1] in ("", "NO-EVIDENCE")], o["desc"], o["s"])
