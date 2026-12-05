"""Render a side-by-side replay video of several models on the same TEST scenario from play.py logs.

The logs store every unit's position / hp / shield at each env step, so no SC2 replay is needed: the video is drawn
from the logged states (positions interpolated between steps). Each panel shows one model; the right column shows
the plan the self-planning student wrote at step 0 and a live count of the tool actions.

Note: a scenario seed fixes the lineups and start type, not exact spawn positions, so panels start from different
positions with the same units.

usage: python scripts/render_compare_video.py SCENARIO OUT.mp4
"""
import glob
import json
import re
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

MODELS = [  # (run dir, title, subtitle)
    ("m4b_base_test", "Base Gemma 4 E4B", "no training · TEST 23.4% (original interface*)"),
    ("si_beta05_test", "Distilled from self-improving 31B", "si_beta05 · TEST-256 68.4%"),
    ("mappo_si_test", "Distilled + MAPPO", "mappo_si · TEST-256 71.1%"),
    ("si_plan2_base_test", "Self-planning student", "si_plan2 · writes its own plan · 69.1%"),
]
BG, PANEL, INK, MUTED = "#0b1018", "#121a26", "#dfe7f1", "#8796ab"
ALLY, ENEMY, HP, SH, BAD, TOOL = "#43d1c8", "#f2a23a", "#6fdc8c", "#7fb2ff", "#ff6b5e", "#c792ea"
RAD = {"colossus": 1.15, "stalker": 0.8, "zealot": 0.68}
SUB, FPS = 4, 8   # 4 frames per env step at 8 fps = 2 steps / s


def load(run, scen):
    for f in glob.glob(f"runs/{run}/*.jsonl"):
        cur = []
        for line in open(f):
            x = json.loads(line)
            if x.get("summary"):
                if x["scenario"] == scen:
                    return cur, x
                cur = []
            else:
                cur.append(x)
    raise SystemExit(f"{run}: scenario {scen} not found")


def act_of(reply):
    try:
        return json.loads(reply).get("action", "")
    except Exception:
        return ""


def draw_panel(ax, steps, summ, t_float, title, sub, tally):
    n = len(steps)
    i = min(int(t_float), n - 1)
    j = min(i + 1, n - 1)
    a = t_float - int(t_float) if i < n - 1 else 0.0
    S0, S1 = steps[i]["units"], steps[j]["units"]
    ax.clear(); ax.set_facecolor(PANEL); ax.set_xlim(0, 32); ax.set_ylim(0, 32); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#24324a")
    for g in range(0, 33, 4):
        ax.plot([g, g], [0, 32], color="#182233", lw=0.6, zorder=0); ax.plot([0, 32], [g, g], color="#182233", lw=0.6, zorder=0)
    pos = {}
    for side, col in (("allies", ALLY), ("enemies", ENEMY)):
        for u0 in S0[side]:
            u1 = next((v for v in S1[side] if v["id"] == u0["id"]), u0)
            x, y = u0["x"] + a * (u1["x"] - u0["x"]), u0["y"] + a * (u1["y"] - u0["y"])
            pos[(side, u0["id"])] = (x, y)
            hp = u0["hp"] + a * (u1["hp"] - u0["hp"]); sh = u0["sh"] + a * (u1["sh"] - u0["sh"])
            r = RAD.get(u0["type"], 0.8)
            if hp <= 0.5:
                ax.plot([x - .5, x + .5], [y - .5, y + .5], color=col, alpha=.35, lw=1.5)
                ax.plot([x - .5, x + .5], [y + .5, y - .5], color=col, alpha=.35, lw=1.5)
                continue
            ax.add_patch(Circle((x, y), r, color=col, alpha=.9, zorder=3))
            ax.text(x, y, u0["type"][0].upper(), ha="center", va="center", fontsize=8, color=BG, weight="bold", zorder=4)
            w = 2.0
            ax.add_patch(plt.Rectangle((x - w / 2, y + r + .25), w, .28, color="#24324a", zorder=4))
            ax.add_patch(plt.Rectangle((x - w / 2, y + r + .25), w * max(0, hp) / u0["hp_max"], .28, color=HP, zorder=5))
            if u0["sh_max"]:
                ax.add_patch(plt.Rectangle((x - w / 2, y + r + .58), w * max(0, sh) / u0["sh_max"], .2, color=SH, zorder=5))
    # actions taken at step i
    for d in steps[i]["team_a"]:
        p = pos.get(("allies", d["agent"]))
        u = next((v for v in S0["allies"] if v["id"] == d["agent"]), None)
        if p is None or u is None or u["hp"] <= 0:
            continue
        act = act_of(d["reply"])
        if act.startswith("attack_e"):
            try:
                q = pos.get(("enemies", int(act.split("_e")[1])))
            except ValueError:
                q = None
            if q:
                ax.plot([p[0], q[0]], [p[1], q[1]], color=ALLY, lw=1.0, alpha=.55, zorder=2)
        elif act in ("regroup", "retreat"):
            ax.add_patch(Circle(p, RAD.get(u["type"], .8) + .55, fill=False, ec=TOOL, lw=2, ls="--", zorder=6))
    alive_a = sum(u["hp"] > 0 for u in S0["allies"]); alive_e = sum(u["hp"] > 0 for u in S0["enemies"])
    al = [u for u in S0["allies"] if u["hp"] > 0]
    spread = float(np.mean([np.hypot(u["x"] - np.mean([v["x"] for v in al]), u["y"] - np.mean([v["y"] for v in al])) for u in al])) if al else 0
    if t_float >= n - 1:   # the killing blow is not in the last logged step: use the game summary
        alive_a, alive_e = 5 - int(summ["dead_allies"]), 5 - int(summ["dead_enemies"])
    ax.set_title(title, color=INK, fontsize=13, weight="bold", loc="left", pad=20)
    ax.text(0, 1.012, sub, transform=ax.transAxes, color=MUTED, fontsize=9, va="bottom")
    ax.text(.01, .985, f"step {i:>3}   ours {alive_a}  vs  enemy {alive_e}   spread {spread:4.1f}   regroup/retreat so far {tally[i]}",
            transform=ax.transAxes, color=INK, fontsize=8.5, va="top", family="monospace",
            bbox=dict(fc=BG, ec="none", alpha=.6, pad=2))
    if t_float >= n - 1:
        won = summ["won"]
        ax.text(16, 26.5, "VICTORY" if won else "DEFEAT", ha="center", va="center", fontsize=26, weight="bold",
                color=HP if won else BAD, alpha=.92, zorder=10,
                bbox=dict(fc=BG, ec=HP if won else BAD, lw=2, alpha=.75, boxstyle="round,pad=0.3"))


def main():
    scen, out = int(sys.argv[1]), sys.argv[2]
    games = [load(r, scen) for r, _, _ in MODELS]
    tallies = []
    for steps, _ in games:
        c, acc = 0, []
        for s in steps:
            c += sum(act_of(d["reply"]) in ("regroup", "retreat") for d in s["team_a"]); acc.append(c)
        tallies.append(acc)
    plan = games[3][1].get("plan_guide", "")
    T = max(len(s) for s, _ in games) - 1
    hold = FPS * 3
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    axes = [fig.add_axes([0.03 + 0.315 * (k % 2), 0.53 - 0.485 * (k // 2), 0.29, 0.40]) for k in range(4)]
    side = fig.add_axes([0.67, 0.04, 0.31, 0.92]); side.axis("off")
    lineup = ", ".join(sorted({u["type"] for u in games[1][0][0]["units"]["allies"]}))
    w = imageio.get_writer(out, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    pre = FPS * 2
    for f in range(pre + T * SUB + 1 + hold):
        t = min(max(0, f - pre) / SUB, T)
        for ax, (steps, summ), (_, title, sub), tl in zip(axes, games, MODELS, tallies):
            draw_panel(ax, steps, summ, min(t, len(steps) - 1), title, sub, tl)
        side.clear(); side.axis("off")
        side.text(0, 1, "Same lineup, four models", color=INK, fontsize=20, weight="bold", va="top")
        side.text(0, .955, f"TEST scenario {scen} · 5v5 protoss vs built-in AI (difficulty 7)\n"
                  f"scattered start · same unit types per side; spawn positions vary", color=MUTED, fontsize=10.5, va="top")
        side.add_patch(FancyBboxPatch((0, .58), 1, .28, boxstyle="round,pad=0.01", fc=PANEL, ec="#24324a", transform=side.transAxes))
        side.text(.03, .845, "Plan written by the 4B at step 0 (si_plan2)", color=TOOL, fontsize=12, weight="bold", va="top")
        side.text(.03, .80, "\n".join(textwrap.fill(r, 52) for r in re.split(r"\s(?=\d\.\s)", plan.strip())),
                  color=INK, fontsize=10.5, va="top", family="DejaVu Sans")
        y = .42
        side.text(0, y, "Legend", color=INK, fontsize=12, weight="bold", va="top")
        for k, (c, lab) in enumerate([(ALLY, "our LLM squad (5 agents, one LLM call each per step)"), (ENEMY, "built-in AI"),
                                      (TOOL, "dashed ring = regroup / retreat tool"), (HP, "bars: health (green), shield (blue)")]):
            side.add_patch(Circle((.025, y - .05 - .04 * k), .008, color=c, transform=side.transAxes))
            side.text(.05, y - .05 - .04 * k, lab, color=MUTED, fontsize=10.5, va="center")
        side.text(0, .17, "Z zealot · S stalker · C colossus    lines = attack orders\n"
                  "2 env steps per second of video\n"
                  "* base 4B has no regroup/retreat tools (original interface)", color=MUTED, fontsize=10, va="top")
        fig.canvas.draw()
        w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    w.close()
    print("wrote", out, "frames", T * SUB + 1 + hold, "lineup", lineup)


if __name__ == "__main__":
    main()
