"""Learned value / reward model for credit assignment (Dec 2; user: "build the reward model").

It does NOT replace the game reward: winning stays the objective. It gives better ADVANTAGES (credit) than the
linear state baseline used by AWR so far (R^2 38.7%).

Data: logged games on TRAINING maps only (never dev 100000-100199 / old test 200000-200063 / TEST 400000-400255):
teacher 31B (runs/e1u_31b_struct, runs/d31b_c2), kite bot (runs/kite_train), awr_unit's own games (runs/awr_iter/data).
Each step has every unit's position / HP / shield (`units`) and each of our unit's reply.

Models (LightGBM, CPU), split by whole game (80/20):
  V(s)        state -> P(win)                                   (team value)
  Q5(s,u,a)   state + unit + its action -> unit's 5-step outcome (team value is the long-term part, see below)
  B5(s,u)     state + unit (no action)  -> same target           (baseline; advantage = Q5 - B5)
  5-step outcome of unit u at t = damage it dealt (enemy HP+shield lost on the target(s) it attacked, split among
  that step's attackers, / target max) + kills it shared - own HP+shield lost (/ own max), over steps t..t+4.

Checks (printed and saved to <out>/report.json):
  1. V: held-out AUC of predicting the winner from the state at steps 5/10/20/30, vs an HP-difference logistic baseline.
  2. Q5: held-out R^2 of the 5-step outcome: Q5 (with action) vs B5 (no action) vs a linear model on the state.
  3. Does the advantage capture skill? Per held-out game: does the mean advantage of the actions taken predict the
     win beyond the starting value V(s_0)?  (logistic: win ~ V(s0) + mean advantage)
  4. Reranking room: for held-out decisions, score every plausible action (attack each enemy in shoot range, 4 moves,
     stop) with Q5; how often the argmax differs from the action taken and by how much.

usage: .venv-train/bin/python -m smac_llm.reward_model --out runs/reward_model
"""
import argparse, glob, json, math, random, re
from pathlib import Path

import numpy as np

TYPES = ["zealot", "stalker", "colossus"]
RANGE = {"zealot": 1.0, "stalker": 6.0, "colossus": 7.0}
MOVES = {"move_north": (0, 1), "move_south": (0, -1), "move_east": (1, 0), "move_west": (-1, 0)}
EXCLUDE = [(100000, 100200), (200000, 200064), (400000, 400256)]
SOURCES = {"teacher": ["runs/e1u_31b_struct", "runs/d31b_c2"], "kite": ["runs/kite_train"], "own": ["runs/awr_iter/data"]}


def hs(u):
    return (u["hp"] + u["sh"]) if u["hp"] > 0 else 0.0


def hmax(u):
    return max(u["hp_max"] + u["sh_max"], 1.0)


def load_games():
    games = []
    for src, dirs in SOURCES.items():
        for d in dirs:
            for f in sorted(glob.glob(f"{d}/*.jsonl")):
                eps = {}
                for line in open(f):
                    r = json.loads(line)
                    e = eps.setdefault(r["episode"], {"steps": []})
                    if r.get("summary"):
                        e["summary"] = r
                    elif r.get("units"):
                        e["steps"].append(r)
                for k, e in eps.items():
                    sm = e.get("summary")
                    if not sm or len(e["steps"]) < 3:
                        continue
                    sc = sm.get("scenario")
                    if sc is not None and any(a <= sc < b for a, b in EXCLUDE):
                        continue
                    steps = sorted(e["steps"], key=lambda s: s["step"])
                    games.append({"id": f"{f}#{k}", "key": str((f, k)), "src": src, "win": int(bool(sm.get("won") or sm.get("winner") == "A")),
                                  "steps": steps})
    return games


def parse_action(reply):
    m = re.search(r'"action"\s*:\s*"([a-z_0-9]+)"', reply or "")
    return m[1] if m else None


def state_feats(units, t):
    al, en = units["allies"], units["enemies"]
    f = [t / 60.0]
    for side in (al, en):
        alive = [u for u in side if u["hp"] > 0]
        f += [len(alive) / 5.0, sum(hs(u) for u in side) / max(sum(hmax(u) for u in side), 1)]
        f += [sum(u["type"] == ty for u in alive) / 5.0 for ty in TYPES]
        f += [min((hs(u) / hmax(u) for u in alive), default=0.0)]
    ca = np.mean([[u["x"], u["y"]] for u in al if u["hp"] > 0] or [[0, 0]], 0)
    ce = np.mean([[u["x"], u["y"]] for u in en if u["hp"] > 0] or [[0, 0]], 0)
    f += [float(np.linalg.norm(ca - ce)) / 32.0]
    d = [math.dist((a["x"], a["y"]), (e["x"], e["y"])) for a in al if a["hp"] > 0 for e in en if e["hp"] > 0]
    f += [min(d, default=32.0) / 32.0]
    # in-range pressure: how many (ally, enemy) pairs are within the attacker's range, each way
    f += [sum(math.dist((a["x"], a["y"]), (e["x"], e["y"])) <= RANGE.get(a["type"], 6) + 0.5
              for a in al if a["hp"] > 0 for e in en if e["hp"] > 0) / 25.0,
          sum(math.dist((a["x"], a["y"]), (e["x"], e["y"])) <= RANGE.get(e["type"], 6) + 0.5
              for a in al if a["hp"] > 0 for e in en if e["hp"] > 0) / 25.0]
    return f


def unit_feats(units, u, cooldown):
    en = [e for e in units["enemies"] if e["hp"] > 0]
    d = sorted(math.dist((u["x"], u["y"]), (e["x"], e["y"])) for e in en)
    threat = sum(math.dist((u["x"], u["y"]), (e["x"], e["y"])) <= RANGE.get(e["type"], 6) + 0.5 for e in en)
    return ([float(u["type"] == ty) for ty in TYPES] + [u["hp"] / max(u["hp_max"], 1), u["sh"] / max(u["sh_max"], 1),
            hs(u) / hmax(u), min(cooldown, 30) / 30.0, (d[0] if d else 32.0) / 32.0, threat / 5.0,
            sum(x <= RANGE.get(u["type"], 6) + 0.5 for x in d) / 5.0])


def action_feats(units, u, act, n_same_target):
    en = {e["id"]: e for e in units["enemies"]}
    alive = [e for e in en.values() if e["hp"] > 0]
    f = [0.0] * 14
    if act and act.startswith("attack_e") and act[8:].isdigit() and int(act[8:]) in en:
        e = en[int(act[8:])]
        dist = math.dist((u["x"], u["y"]), (e["x"], e["y"]))
        weakest = min((hs(x) for x in alive), default=0)
        f[0] = 1.0
        f[1] = dist / 32.0
        f[2] = hs(e) / hmax(e)
        f[3:6] = [float(e["type"] == ty) for ty in TYPES]
        f[6] = n_same_target / 5.0
        f[7] = float(hs(e) <= weakest + 1e-6)
        f[8] = float(dist <= RANGE.get(u["type"], 6) + 0.5)
    elif act in MOVES:
        dx, dy = MOVES[act]
        ce = np.mean([[e["x"], e["y"]] for e in alive] or [[u["x"], u["y"]]], 0)
        to = ce - np.array([u["x"], u["y"]])
        n = np.linalg.norm(to) or 1.0
        f[9] = 1.0
        f[10] = float((dx * to[0] + dy * to[1]) / n)   # +1 = toward the enemy, -1 = away
    elif act == "stop":
        f[11] = 1.0
    else:
        f[12] = 1.0   # no-op / invalid / dead
    f[13] = 0.0
    return f


def build(games):
    """Rows: one per (game, step, unit-decision). Returns dicts of arrays plus per-step state rows for V."""
    V_rows, Q_rows = [], []
    for gi, g in enumerate(games):
        S = g["steps"]
        T = len(S)
        # per-step per-unit outcome
        out = []
        for i in range(T):
            u0 = {u["id"]: u for u in S[i]["units"]["allies"]}
            e0 = {e["id"]: e for e in S[i]["units"]["enemies"]}
            nxt = S[i + 1]["units"] if i + 1 < T else None
            acts = {}
            for d in S[i].get("team_a") or []:
                a = parse_action(d.get("reply"))
                if a is not None:
                    acts[int(d["agent"])] = a
            r = {}
            if nxt is not None:
                u1 = {u["id"]: u for u in nxt["allies"]}
                e1 = {e["id"]: e for e in nxt["enemies"]}
                att = {}
                for a, act in acts.items():
                    if act.startswith("attack_e") and act[8:].isdigit():
                        att.setdefault(int(act[8:]), []).append(a)
                for a in u0:
                    lost = (hs(u0[a]) - hs(u1.get(a, u0[a]))) / hmax(u0[a])
                    r[a] = -max(lost, 0.0)
                for k, who in att.items():
                    if k in e0 and k in e1:
                        dmg = max(hs(e0[k]) - hs(e1[k]), 0.0) / hmax(e0[k])
                        kill = float(e0[k]["hp"] > 0 and e1[k]["hp"] <= 0)
                        for a in who:
                            r[a] = r.get(a, 0.0) + (dmg + kill) / len(who)
            out.append((acts, r))
        g["unit_r"] = [o[1] for o in out]
        for i in range(T):
            units = S[i]["units"]
            sf = state_feats(units, S[i]["step"])
            V_rows.append((gi, i, sf, g["win"]))
            acts = out[i][0]
            tgt_count = {}
            for a, act in acts.items():
                tgt_count[act] = tgt_count.get(act, 0) + 1
            prom = {int(d["agent"]): d.get("prompt", "") for d in S[i].get("team_a") or []}
            for u in units["allies"]:
                a = u["id"]
                if u["hp"] <= 0 or a not in acts:
                    continue
                y = sum(out[j][1].get(a, 0.0) for j in range(i, min(i + 5, T)))
                m = re.search(r"weapon cooldown ([\d.]+)", prom.get(a, ""))
                cd = float(m[1]) if m else 0.0
                uf = unit_feats(units, u, cd)
                af = action_feats(units, u, acts[a], tgt_count.get(acts[a], 1) - 1)
                Q_rows.append((gi, i, a, sf, uf, af, y, acts[a]))
    return V_rows, Q_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/reward_model")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import lightgbm as lgb
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import r2_score, roc_auc_score
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    games = load_games()
    src_n = {s: sum(g["src"] == s for g in games) for s in SOURCES}
    print("games", len(games), src_n, "win rate", round(np.mean([g["win"] for g in games]), 3), flush=True)
    V_rows, Q_rows = build(games)
    print("states", len(V_rows), "unit decisions", len(Q_rows), flush=True)
    ids = list(range(len(games))); random.Random(a.seed).shuffle(ids)
    test_g = set(ids[: len(ids) // 5])
    rep = {"games": len(games), "by_source": src_n, "states": len(V_rows), "decisions": len(Q_rows)}

    # ---- V(s) -> P(win)
    Xv = np.array([r[2] for r in V_rows]); yv = np.array([r[3] for r in V_rows])
    tr = np.array([r[0] not in test_g for r in V_rows]); te = ~tr
    V = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50, verbose=-1)
    V.fit(Xv[tr], yv[tr])
    # baseline: logistic on HP-share difference (feature 2 = ally hp share, 9 = enemy hp share) and alive counts
    base_cols = [1, 2, 8, 9]
    Lb = LogisticRegression(max_iter=1000).fit(Xv[tr][:, base_cols], yv[tr])
    steps_i = np.array([r[1] for r in V_rows])
    rep["V_auc"] = {}
    for t in (0, 5, 10, 20, 30):
        m = te & (steps_i == t)
        if m.sum() > 20 and len(set(yv[m])) > 1:
            rep["V_auc"][t] = {"n": int(m.sum()), "model": round(roc_auc_score(yv[m], V.predict_proba(Xv[m])[:, 1]), 3),
                               "hp_logistic": round(roc_auc_score(yv[m], Lb.predict_proba(Xv[m][:, base_cols])[:, 1]), 3)}
    rep["V_auc"]["all"] = {"model": round(roc_auc_score(yv[te], V.predict_proba(Xv[te])[:, 1]), 3),
                           "hp_logistic": round(roc_auc_score(yv[te], Lb.predict_proba(Xv[te][:, base_cols])[:, 1]), 3)}
    print("V AUC", json.dumps(rep["V_auc"]), flush=True)

    # ---- Q5 / B5
    Xs = np.array([r[3] + r[4] for r in Q_rows]); Xa = np.array([r[5] for r in Q_rows])
    Xq = np.hstack([Xs, Xa]); y = np.array([r[6] for r in Q_rows])
    trq = np.array([r[0] not in test_g for r in Q_rows]); teq = ~trq
    kw = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=50, verbose=-1)
    Q = lgb.LGBMRegressor(**kw).fit(Xq[trq], y[trq])
    B = lgb.LGBMRegressor(**kw).fit(Xs[trq], y[trq])
    Lin = LinearRegression().fit(Xs[trq], y[trq])
    rep["Q5_r2"] = {"Q5_with_action": round(r2_score(y[teq], Q.predict(Xq[teq])), 3),
                    "B5_state_only": round(r2_score(y[teq], B.predict(Xs[teq])), 3),
                    "linear_state": round(r2_score(y[teq], Lin.predict(Xs[teq])), 3)}
    print("Q5 R2", json.dumps(rep["Q5_r2"]), flush=True)

    # ---- 2b. LONG-horizon variant: target = team win-probability change V(s_t+5) - V(s_t) (V fitted on train games;
    # the advantage only uses time-t inputs, so it cannot leak the outcome)
    vp = {(r[0], r[1]): p for r, p in zip(V_rows, V.predict_proba(Xv)[:, 1])}
    T_of = {gi: len(g["steps"]) for gi, g in enumerate(games)}
    def v_at(gi, j):
        if j >= T_of[gi]:
            return float(games[gi]["win"])   # past the end: the result
        return vp[(gi, j)]
    yl = np.array([v_at(r[0], r[1] + 5) - v_at(r[0], r[1]) for r in Q_rows])
    QL = lgb.LGBMRegressor(**kw).fit(Xq[trq], yl[trq])
    BL = lgb.LGBMRegressor(**kw).fit(Xs[trq], yl[trq])
    rep["QL_r2"] = {"QL_with_action": round(r2_score(yl[teq], QL.predict(Xq[teq])), 3),
                    "BL_state_only": round(r2_score(yl[teq], BL.predict(Xs[teq])), 3)}
    print("QL (dV) R2", json.dumps(rep["QL_r2"]), flush=True)
    advL = QL.predict(Xq) - BL.predict(Xs)
    gL = {}
    for r, ad in zip(Q_rows, advL):
        gL.setdefault(r[0], []).append(ad)

    # ---- 3. does the advantage of the actions taken predict winning beyond V(s0)?
    adv = Q.predict(Xq) - B.predict(Xs)
    g_adv = {}
    for r, ad in zip(Q_rows, adv):
        g_adv.setdefault(r[0], []).append(ad)
    v0 = {r[0]: p for r, p in zip(V_rows, V.predict_proba(Xv)[:, 1]) if r[1] == 0}
    gs = [gi for gi in test_g if gi in g_adv and gi in v0]
    Xg = np.array([[v0[gi], np.mean(g_adv[gi])] for gi in gs]); yg = np.array([games[gi]["win"] for gi in gs])
    lg0 = LogisticRegression().fit(Xg[:, :1], yg); lg1 = LogisticRegression().fit(Xg, yg)
    rep["skill"] = {"held_out_games": len(gs),
                    "auc_V0_only": round(roc_auc_score(yg, lg0.predict_proba(Xg[:, :1])[:, 1]), 3),
                    "auc_V0_plus_mean_adv": round(roc_auc_score(yg, lg1.predict_proba(Xg)[:, 1]), 3),
                    "auc_mean_adv_only": round(roc_auc_score(yg, Xg[:, 1]), 3),
                    "coef_mean_adv": round(float(lg1.coef_[0][1]), 3)}
    XgL = np.array([[v0[gi], np.mean(gL[gi])] for gi in gs])
    lgL = LogisticRegression().fit(XgL, yg)
    rep["skill"]["auc_V0_plus_mean_advL"] = round(roc_auc_score(yg, lgL.predict_proba(XgL)[:, 1]), 3)
    rep["skill"]["auc_mean_advL_only"] = round(roc_auc_score(yg, XgL[:, 1]), 3)
    by_src = {}
    for gi in gs:
        by_src.setdefault(games[gi]["src"], []).append(np.mean(g_adv[gi]))
    rep["skill"]["mean_adv_by_source"] = {s: round(float(np.mean(v)), 4) for s, v in by_src.items()}
    print("skill", json.dumps(rep["skill"]), flush=True)

    # ---- 4. reranking room on held-out decisions
    sw, gain, n = 0, [], 0
    for idx in np.where(teq)[0][:: max(1, int(teq.sum() // 20000))]:
        gi, i, aid, sf, uf, af, yy, act = Q_rows[idx]
        units = games[gi]["steps"][i]["units"]
        u = next(x for x in units["allies"] if x["id"] == aid)
        cands = ["stop"] + list(MOVES) + [f"attack_e{e['id']}" for e in units["enemies"] if e["hp"] > 0
                                           and math.dist((u["x"], u["y"]), (e["x"], e["y"])) <= RANGE.get(u["type"], 6) + 0.5]
        if act not in cands:
            cands.append(act)
        Xc = np.array([sf + uf + action_feats(units, u, c, 0) for c in cands])
        sc = Q.predict(Xc)
        best = cands[int(np.argmax(sc))]
        n += 1
        if best != act:
            sw += 1
            gain.append(float(sc.max() - sc[cands.index(act)]))
    rep["rerank"] = {"decisions": n, "switch_rate": round(sw / max(n, 1), 3),
                     "mean_predicted_gain_on_switch": round(float(np.mean(gain)), 4) if gain else 0.0,
                     "y5_sd": round(float(y.std()), 4)}
    print("rerank", json.dumps(rep["rerank"]), flush=True)
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    QL.booster_.save_model(str(out / "QL.txt")); BL.booster_.save_model(str(out / "BL.txt"))
    V.booster_.save_model(str(out / "V.txt")); Q.booster_.save_model(str(out / "Q5.txt")); B.booster_.save_model(str(out / "B5.txt"))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
