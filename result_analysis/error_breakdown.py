"""Error analysis for the final report: TEST-256 win rate by start formation and lineup, and how losses end.
Reads the final-study gzipped logs (step 0 units + summary). usage: python result_analysis/error_breakdown.py"""
import collections, glob, gzip, json, math
B = "result_analysis/logs/final_study/test256/"
MODELS = ["awr_sf", "si_beta05", "mappo_si", "si_plan2_base"]

def games(m):
    for fn in sorted(glob.glob(B + m + "/*.jsonl.gz")):
        first = None; mx = {}
        for line in gzip.open(fn, "rt"):
            d = json.loads(line)
            if d.get("summary"):
                yield dict(scen=d["scenario"], won=bool(d["won"]), steps=d["steps"], dead_a=d["dead_allies"],
                           dead_e=d["dead_enemies"], **first); first = None; continue
            if first is None and "units" in d:
                al = d["units"]["allies"]
                cx = sum(u["x"] for u in al) / 5; cy = sum(u["y"] for u in al) / 5
                sp = sum(math.hypot(u["x"] - cx, u["y"] - cy) for u in al) / 5
                first = dict(spread=sp, types=collections.Counter(u["type"] for u in al),
                             etypes=collections.Counter(u["type"] for u in d["units"]["enemies"]))

rows = {m: list(games(m)) for m in MODELS}
def wr(g): return f"{100*sum(x['won'] for x in g)/len(g):.1f} ({sum(x['won'] for x in g)}/{len(g)})" if g else "-"
for m, g in rows.items():
    print("==", m, len(g), wr(g))
    print("  scattered (spread>4):", wr([x for x in g if x["spread"] > 4]), " compact:", wr([x for x in g if x["spread"] <= 4]))
    print("  with colossus:", wr([x for x in g if x["types"]["colossus"]]), " without:", wr([x for x in g if not x["types"]["colossus"]]))
    for z in range(6): print(f"  zealots={z}:", wr([x for x in g if x["types"]["zealot"] == z]), end="")
    print()
    L = [x for x in g if not x["won"]]
    print("  losses:", len(L), "wiped out", sum(x["dead_a"] == 5 for x in L), "timeouts/draws", sum(x["dead_a"] < 5 for x in L),
          "enemies killed in losses mean", round(sum(x["dead_e"] for x in L) / max(1, len(L)), 2),
          "close losses (4 kills)", sum(x["dead_e"] == 4 for x in L))
