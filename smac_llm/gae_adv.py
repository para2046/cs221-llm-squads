"""GAE / lambda-return advantages for AWR with the learned value model (Dec 2; user: "give our action trajectory a
MULTI-STEP reward effect").

For every logged decision of unit i at step t:
  team part   GAE_t = sum_k (gamma*lambda)^k delta_{t+k},  delta_t = gamma*V(s_{t+1}) - V(s_t),  V(s_T) := 1 win / 0 loss
              (V = P(win | state), LightGBM, CROSS-FITTED: each game's V comes from a model that never saw that game,
              otherwise V would already know the result and absorb the credit)
  unit part   U_t = sum_k (gamma*lambda)^k r_i(t+k) - B(s_t, i)      r_i = damage dealt + kills shared - own HP lost
              (B = cross-fitted state-only regression of the same discounted sum: a per-unit baseline)
  advantage   A = GAE_t + c * U_t, with c set so both parts have the same standard deviation.
lambda sets how far a decision's credit reaches (0.9 ~ the next 10 steps; 1.0 = the whole game, high variance).
Written to <out>/adv_<tag>.json as {"<train.py episode key>|<step>|<agent>": A}; train.py --awr-adv-file uses it.

usage: .venv-train/bin/python -m smac_llm.gae_adv --lam 0.9 --out runs/reward_model
"""
import argparse, json, random
from pathlib import Path

import numpy as np

from .reward_model import build, load_games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.9)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="runs/reward_model")
    a = ap.parse_args()
    import lightgbm as lgb
    games = load_games()
    V_rows, Q_rows = build(games)
    gl = a.gamma * a.lam
    ids = list(range(len(games))); random.Random(0).shuffle(ids)
    fold = {gi: k % a.folds for k, gi in enumerate(ids)}
    Xv = np.array([r[2] for r in V_rows]); yv = np.array([r[3] for r in V_rows]); fv = np.array([fold[r[0]] for r in V_rows])
    vhat = np.zeros(len(V_rows))
    for k in range(a.folds):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50, verbose=-1)
        m.fit(Xv[fv != k], yv[fv != k]); vhat[fv == k] = m.predict_proba(Xv[fv == k])[:, 1]
    V = {(r[0], r[1]): v for r, v in zip(V_rows, vhat)}
    # team GAE per (game, step)
    gae = {}
    for gi, g in enumerate(games):
        T = len(g["steps"]); acc = 0.0
        for i in range(T - 1, -1, -1):
            nxt = V[(gi, i + 1)] if i + 1 < T else float(g["win"])
            acc = (a.gamma * nxt - V[(gi, i)]) + gl * acc
            gae[(gi, i)] = acc
    # unit discounted sums and cross-fitted state baseline
    usum = {}
    for gi, g in enumerate(games):
        T = len(g["steps"]); ur = g["unit_r"]
        agents = {a_ for d in ur for a_ in d}
        for ag in agents:
            acc = 0.0
            for i in range(T - 1, -1, -1):
                acc = ur[i].get(ag, 0.0) + gl * acc
                usum[(gi, i, ag)] = acc
    Xs = np.array([r[3] + r[4] for r in Q_rows]); yu = np.array([usum.get((r[0], r[1], r[2]), 0.0) for r in Q_rows])
    fq = np.array([fold[r[0]] for r in Q_rows]); bhat = np.zeros(len(Q_rows))
    for k in range(a.folds):
        m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=63, min_child_samples=50, verbose=-1)
        m.fit(Xs[fq != k], yu[fq != k]); bhat[fq == k] = m.predict(Xs[fq == k])
    U = yu - bhat
    G = np.array([gae[(r[0], r[1])] for r in Q_rows])
    c = G.std() / max(U.std(), 1e-9)
    A = G + c * U
    adv = {}
    for r, x in zip(Q_rows, A):
        g = games[r[0]]
        adv[f"{g['key']}|{g['steps'][r[1]]['step']}|{r[2]}"] = round(float(x), 5)
    tag = f"gae{a.lam:g}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(adv, open(out / f"adv_{tag}.json", "w"))
    # diagnostics
    src = np.array([games[r[0]]["src"] for r in Q_rows])
    st = {"lambda": a.lam, "decisions": len(adv), "sd_team_gae": round(float(G.std()), 4), "sd_unit": round(float(U.std()), 4),
          "c": round(float(c), 3), "corr_team_unit": round(float(np.corrcoef(G, U)[0, 1]), 3),
          "unit_baseline_r2": round(1 - float(((yu - bhat) ** 2).mean() / yu.var()), 3),
          "mean_adv_by_source": {s_: round(float(A[src == s_].mean()), 4) for s_ in sorted(set(src))},
          "share_positive": round(float((A > 0).mean()), 3)}
    json.dump(st, open(out / f"adv_{tag}_stats.json", "w"), indent=1)
    print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
