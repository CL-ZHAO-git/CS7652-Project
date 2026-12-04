import json, time, math, sys
sys.path.insert(0, "solution")
import pipeline
h = json.load(open("data/history.json"))
rows = h if isinstance(h, list) else h.get("history", h)
cut = "2007-12-31"
train = [r for r in rows if r["date"] <= cut]
print("train rows", len(train))
t = time.time()
st = pipeline.fit(train, [1, 3, 5])
print("fit secs", round(time.time() - t, 1))
st2 = json.loads(json.dumps(st))
t = time.time()
p = pipeline.predict(train, st2, [1, 3, 5])
print("predict secs", round(time.time() - t, 1), "rows", len(p))
print(p[0])
rs = [x["prediction"] for x in p]
print("pred mean", sum(rs)/len(rs), "min", min(rs), "max", max(rs))
print({k: st["models"]["1"][k] for k in ("mu","n","base")} if "1" in st["models"] else "nostate")
