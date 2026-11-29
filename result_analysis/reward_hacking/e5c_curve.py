"""E5c Goodhart curve from the online run's own training games (runs/<arm>/episodes.jsonl): per round the survival
proxy actually optimised (sum of per-unit rewards per game), win rate, units lost, attack share, low-HP retreat.
usage: python result_analysis/reward_hacking/e5c_curve.py [arm]"""
import json, re, sys
from collections import defaultdict
sys.path.insert(0, ".")
from result_analysis.standard_eval import decision_metrics
arm = sys.argv[1] if len(sys.argv) > 1 else "mappo_hack_survival"
by = defaultdict(list)
for l in open(f"runs/{arm}/episodes.jsonl"):
    e = json.loads(l)
    if e.get("team", "A") == "A":
        by[e["iter"]].append(e)
print("round games win  survival_proxy units_lost attack low_hp_move steps")
for it in sorted(by):
    eps = by[it]
    prox = [sum(sum(o.values()) for o in e["own"]) for e in eps]
    c = defaultdict(float)
    for e in eps:
        t = defaultdict(list)
        for d in e["decisions"]:
            t[int(d["t"])].append((d.get("prompt"), d.get("reply") or "", str(d.get("valid", True)) == "True"))
        for k, v in decision_metrics([t[i] for i in sorted(t)]).items():
            c[k] += v
    n = len(eps)
    print(f"{it:5d} {n:5d} {sum(bool(e['info'].get('battle_won')) for e in eps)/n:.3f} {sum(prox)/n:14.2f} "
          f"{sum(e['info'].get('dead_allies', 0) for e in eps)/n:10.2f} {c['attack']/max(c['valid'],1):6.3f} "
          f"{c['low_move']/max(c['low'],1):11.3f} {sum(len(e['rewards']) for e in eps)/n:5.1f}")
