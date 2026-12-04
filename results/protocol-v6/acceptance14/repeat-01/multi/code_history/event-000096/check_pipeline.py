"""Local sanity check for solution/pipeline.py (run from workspace root)."""
import json
import sys
import importlib.util

sys.path.insert(0, "solution")

spec = importlib.util.spec_from_file_location("pl", "solution/pipeline.py")
pl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pl)

with open("data/history.json") as f:
    history = json.load(f)

cut = "2007-12-31"
train = [r for r in history if r["date"] <= cut]
state = pl.fit(train, [1, 3, 5])
keys_ok = all(isinstance(k, str) for k in state)
print("top keys str:", keys_ok, sorted(state.get("models", {}).keys()))
for h, m in state["models"].items():
    assert isinstance(h, str)
    assert all(isinstance(k, str) for k in m)

state2 = json.loads(json.dumps(state))
last = max(r["date"] for r in train)
prefix = [r for r in train if r["date"] <= last]
rows = pl.predict(prefix, state2, [1, 3, 5])
print("rows:", len(rows))
sym = sorted({r["symbol"] for r in prefix})
print("expected rows:", len(sym) * 3)
import math
bad = 0
for r in rows:
    assert set(r) >= {"symbol", "horizon", "prediction", "risk", "abstain",
                      "fallback", "prob_up"}, r
    assert isinstance(r["symbol"], str)
    assert isinstance(r["horizon"], int)
    for k in ("prediction", "risk", "prob_up"):
        assert math.isfinite(r[k]), (k, r)
    assert r["risk"] >= 0.0
    assert 0.0 <= r["prob_up"] <= 1.0
    assert not (r["abstain"] and r["fallback"])
    if r["fallback"]:
        assert r["prediction"] == 0.0 and r["prob_up"] == 0.5
for h in (1, 3, 5):
    sel = [r for r in rows if r["horizon"] == h]
    preds = [r["prediction"] for r in sel]
    ps = [r["prob_up"] for r in sel]
    print(h, "n=", len(sel), "mean pred %.5f" % (sum(preds)/len(preds)),
          "sd pred %.5f" % (math.sqrt(sum((p-sum(preds)/len(preds))**2 for p in preds)/len(preds))),
          "mean p %.4f" % (sum(ps)/len(ps)),
          "abstain", sum(r["abstain"] for r in sel),
          "fallback", sum(r["fallback"] for r in sel))
print("OK")
