import json, sys
h = json.load(open("data/history.json"))
print(type(h), len(h) if not isinstance(h, dict) else list(h)[:5])
rows = h if isinstance(h, list) else h.get("history", h)
print(type(rows), len(rows))
print(rows[0])
