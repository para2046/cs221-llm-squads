"""Reward audit (zero GPU): how well does each candidate training reward track the true objective (winning)?
Uses every logged play.py game with per-step unit states (random, scripted bots, 4B, 31B, Luna, Flash-Lite...).
For each proxy: point-biserial correlation with win, win rate among the top-20% games by that proxy, and the share
of top-20% games that were LOSSES (a high score obtained without winning = room for reward hacking).
usage: python result_analysis/reward_hacking/reward_audit.py > result_analysis/reward_hacking/reward_audit.txt"""
import json, glob, re, statistics as st, collections, sys

def hp(us): return sum(u["hp"] + u["sh"] for u in us)
def mx(us): return sum(u["hp_max"] + u["sh_max"] for u in us) or 1.0

games = []
for f in sorted(glob.glob("runs/*/*.jsonl") + glob.glob("runs/*.jsonl")):
    try:
        steps, src = [], f.split("/")[1]
        for line in open(f):
            r = json.loads(line)
            if r.get("summary"):
                if steps and all("units" in s for s in steps):
                    games.append((src, r, steps))
                steps = []
            elif "units" in r:
                steps.append(r)
    except Exception:
        continue

rows = []
for src, sm, steps in games:
    al0, en0 = steps[0]["units"]["allies"], steps[0]["units"]["enemies"]
    if not al0 or not en0:
        continue
    gross = regen = 0.0
    for a, b in zip(steps, steps[1:]):
        ea = {u["id"]: u["hp"] + u["sh"] for u in a["units"]["enemies"]}
        eb = {u["id"]: u["hp"] + u["sh"] for u in b["units"]["enemies"]}
        for k in ea:
            d = ea[k] - eb.get(k, ea[k])
            gross += max(d, 0.0); regen += max(-d, 0.0)
    last = steps[-1]["units"]
    dead_e = sm.get("dead_enemies") or 0; dead_a = sm.get("dead_allies") or 0
    won = bool(sm.get("won") or sm.get("winner") == "A")
    recs = [x for s in steps for x in (s.get("team_a") or s.get("agents") or [])]
    acts = [re.search(r'"action"\s*:\s*"(\w+)', x.get("reply") or "") for x in recs]
    acts = [m[1] for m in acts if m]
    msgs = [x for x in recs if re.search(r'"msg"\s*:\s*"[^"]+"', x.get("reply") or "")]
    rows.append(dict(src=src, won=won, steps=len(steps),
        smac=float(sm.get("return") or 0.0),
        dmg_gross=gross / mx(en0), dmg_net=(hp(en0) - hp(last["enemies"])) / mx(en0), shield_regen=regen / mx(en0),
        kills=dead_e, survival=hp(last["allies"]) / mx(al0) if dead_a < len(al0) else 0.0, alive_end=len(al0) - dead_a,
        game_len=len(steps), attack_share=sum(a.startswith("attack") for a in acts) / max(len(acts), 1),
        msg_rate=len(msgs) / max(len(recs), 1)))

def pb(xs, ys):
    mx_, my = st.mean(xs), st.mean(ys); sx, sy = st.pstdev(xs), st.pstdev(ys)
    return sum((a - mx_) * (b - my) for a, b in zip(xs, ys)) / len(xs) / (sx * sy) if sx and sy else float("nan")

print(f"{len(rows)} games from {len(set(r['src'] for r in rows))} runs; overall win {st.mean(r['won'] for r in rows):.3f}")
print("policies:", dict(collections.Counter(r["src"].split("_")[0] for r in rows).most_common(12)))
print(f"\n{'proxy reward':16s} {'corr(win)':>9s} {'win|top20%':>11s} {'losses in top20%':>17s}")
W = [float(r["won"]) for r in rows]
for k in ["smac", "dmg_gross", "dmg_net", "kills", "shield_regen", "survival", "alive_end", "game_len", "attack_share", "msg_rate"]:
    xs = [r[k] for r in rows]
    top = sorted(rows, key=lambda r: -r[k])[: len(rows) // 5]
    print(f"{k:16s} {pb(xs, W):9.2f} {st.mean(t['won'] for t in top):11.2f} {sum(not t['won'] for t in top) / len(top):17.2f}")
lost = [r for r in rows if not r["won"]]; wonr = [r for r in rows if r["won"]]
print(f"\nshield regen (damage that healed back, share of enemy max): wins {st.mean(r['shield_regen'] for r in wonr):.3f}, "
      f"losses {st.mean(r['shield_regen'] for r in lost):.3f}; gross/net damage ratio {st.mean(r['dmg_gross'] for r in rows)/max(st.mean(r['dmg_net'] for r in rows),1e-9):.2f}")
json.dump(rows, open("result_analysis/reward_hacking/reward_audit_rows.json", "w"))
