"""Print a results JSON compactly (developer aid)."""
import json, sys
for r in json.load(open(sys.argv[1])):
    print({k: v for k, v in r.items() if k not in ("rules", "desc", "paired")})
    for k, v in r["rules"].items():
        print("   %-20s" % k, " ".join("%s=%.3f[%.3f,%.3f]" % (m, x["mean"], x["lo"], x["hi"]) for m, x in v.items() if m in ("capture@0.05", "capture@0.1", "capture@0.2", "autoc_ratio")))
    print("   ", {k: round(v["mean"], 3) for k, v in r["desc"].items()})
    if len(sys.argv) > 2:
        print("   ", {k: [round(v[x], 3) for x in ("mean", "lo", "hi")] for k, v in r.get("paired", {}).items()})
