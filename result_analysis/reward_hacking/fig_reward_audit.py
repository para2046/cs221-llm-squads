"""Teaser figure for the reward-hacking study: how well each candidate reward tracks winning (1,471 logged games)."""
import json, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = json.load(open("result_analysis/reward_hacking/reward_audit_rows.json"))
W = [float(r["won"]) for r in rows]
names = {"kills": "kills", "smac": "SMAC default reward", "dmg_net": "damage dealt (net)", "dmg_gross": "damage dealt (gross)",
         "alive_end": "units alive at end", "survival": "own HP left", "attack_share": "attack share",
         "msg_rate": "message rate", "game_len": "game length", "shield_regen": "re-damaged shields (farmable)"}
def pb(xs):
    mx, my = st.mean(xs), st.mean(W); sx, sy = st.pstdev(xs), st.pstdev(W)
    return sum((a - mx) * (b - my) for a, b in zip(xs, W)) / len(xs) / (sx * sy)
res = []
for k, lab in names.items():
    xs = [r[k] for r in rows]; top = sorted(rows, key=lambda r: -r[k])[: len(rows) // 5]
    res.append((lab, pb(xs), sum(not t["won"] for t in top) / len(top)))
res.sort(key=lambda x: x[1])
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
col = [ORANGE if l >= 0.2 else BLUE for _, _, l in res]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, gridspec_kw=dict(wspace=0.08))
y = range(len(res))
for ax, vals, title, fmt in ((a1, [c for _, c, _ in res], "Correlation with winning", "{:+.2f}"),
                             (a2, [l for _, _, l in res], "Losses among the top 20% of games", "{:.0%}")):
    ax.barh(y, vals, color=col, height=0.62, edgecolor="white", linewidth=1)
    for i, v in enumerate(vals):
        ax.text(v + (0.02 if v >= 0 else -0.02), i, fmt.format(v), va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color=MUTED)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.axvline(0, color=MUTED, lw=0.8); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
a1.set_yticks(list(y)); a1.set_yticklabels([n for n, _, _ in res], color=INK)
a1.set_xlim(-0.45, 1.0); a2.set_xlim(0, 1.05)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=BLUE, label="tracks winning"), Patch(color=ORANGE, label="exploitable: high score without winning (>=20% losses at the top)")],
           loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
fig.suptitle(f"Which training rewards could an agent hack? {len(rows):,} logged SMACv2 5v5 games (random, scripted bots, Gemma 4B/31B, GPT-5.6 Luna, Gemini)",
             fontsize=10.5, color=INK, x=0.02, ha="left")
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig("result_analysis/reward_hacking/fig_reward_audit.png", dpi=200, bbox_inches="tight")
print("saved")
