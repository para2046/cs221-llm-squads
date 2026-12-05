"""Figure 3 of the final report: behavior of the four TEST-256 policies (from final_behavior_metrics.json).
(a) individual tactics, (b) coordination. usage: python result_analysis/plot_behavior_fig.py OUT.pdf"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

M = json.load(open("result_analysis/final_behavior_metrics.json"))["models"]
POL = [("awr_sf", "Initial AWR", "#2863A6"), ("si_beta05", "Guide-free E4B", "#247D6B"),
       ("mappo_si", "Guide-free E4B + MAPPO", "#C36A23"), ("si_plan2_base", "Self-planning E4B", "#7154A3")]
PANELS = [("(a) Individual tactics", [("weakest_in_range", "Weakest target\n(in-range attacks)"),
                                      ("out_of_range_approach", "Approach enemy\n(none in range)")]),
          ("(b) Coordination", [("focus_fire", "Team focus\n(2+ attackers)"),
                                ("regroup_when_spread_gt4", "Regroup when\nspread > 4"),
                                ("gather_before_attack_range", "Gather before\ncontact (scattered)")])]
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.35), gridspec_kw={"width_ratios": [2, 3]})
w = 0.2
for ax, (title, mets) in zip(axes, PANELS):
    x = np.arange(len(mets))
    for j, (k, name, c) in enumerate(POL):
        v = [100 * M[k][m] for m, _ in mets]
        b = ax.bar(x + (j - 1.5) * w, v, w * 0.92, color=c, label=name)
        for xi, vi in zip(x + (j - 1.5) * w, v):
            ax.text(xi, vi + 1.2, f"{vi:.0f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in mets], fontsize=7)
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("%")
    ax.set_title(title, fontsize=8.5, loc="left", fontweight="bold")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.04), frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "report_final/fig_behavior256.pdf", bbox_inches="tight")
