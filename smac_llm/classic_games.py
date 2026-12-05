"""CS221 'games' algorithms on SMACv2 (Dec 2): game evaluation, minimax, expectimax, alpha-beta pruning, simultaneous-
move Nash (minimax theorem, LP), with a hand-made evaluation function or one learned by TD learning (games.py,
td_learning.py, simultaneous_games.py; hw5 pacman).

SC2 cannot be rewound, so search needs a MODEL: a small combat simulator (units, HP+shield, range, damage per step
calibrated on logged games: zealot 5.9, stalker 4.3, colossus 7.0 HP per step; move 1.6 per step).
Each turn is a simultaneous-move game over TEAM macro actions:
  ours   focus enemy e_k (each living enemy), or retreat (every unit steps away from its nearest enemy)
  theirs focus our unit j (the built-in AI's choice is unknown)
A macro is played for H simulated steps (attack the focus if in range, else walk toward it), then the evaluation
function scores the state. Policies:
  minimax      max over ours of min over theirs (opponent moves second: pessimistic)
  expectimax   max over ours of the mean over theirs (opponent = uniform random, games.py expectimax)
  alphabeta    depth-2 minimax (ours, theirs, ours, theirs) with alpha-beta pruning (same value, fewer nodes)
  nash         mixed strategy from the payoff matrix by linear programming (simultaneous_games.py minimax theorem)
The chosen macro is executed in the real game for one step, then the search is repeated (receding horizon).
Evaluation function: 'hand' = HP-share difference + alive difference (hw5 better evaluation function), or 'td' =
linear weights learned with TD(0) from played games (td_learning.py).
"""
from __future__ import annotations

import math, random

import numpy as np

from .classic import Policy, abstract_to_raw, hs, hmax, move_dir

DMG = {"zealot": 5.9, "stalker": 4.3, "colossus": 7.0}
RNG = {"zealot": 1.0, "stalker": 6.0, "colossus": 7.0}
SPEED = 1.6


def snapshot(R):
    env = R.env
    us = [[u.pos.x, u.pos.y, hs(u), hmax(u), R.tx._own_type_name(u.unit_type), a] for a, u in env.agents.items() if u.health > 0]
    th = [[u.pos.x, u.pos.y, hs(u), hmax(u), R.tx._own_type_name(u.unit_type), k] for k, u in env.enemies.items() if u.health > 0]
    return us, th


def _act(side, foes, focus):
    """In place: every unit of `side` attacks foes[focus] if in range (returns damage dict) or walks toward it."""
    dmg = {}
    if focus is None or focus >= len(foes) or foes[focus][2] <= 0:
        return dmg
    fx, fy = foes[focus][0], foes[focus][1]
    for u in side:
        if u[2] <= 0:
            continue
        d = math.dist((u[0], u[1]), (fx, fy))
        r = RNG.get(u[4], 6) + 0.5
        alt = [k for k, f in enumerate(foes) if f[2] > 0 and math.dist((u[0], u[1]), (f[0], f[1])) <= r]
        if d <= r:
            dmg[focus] = dmg.get(focus, 0.0) + DMG.get(u[4], 4.5)
        elif alt:   # focus out of range: shoot the weakest enemy in range meanwhile
            k = min(alt, key=lambda k: foes[k][2])
            dmg[k] = dmg.get(k, 0.0) + DMG.get(u[4], 4.5)
        else:
            s = min(SPEED, d - RNG.get(u[4], 6)) / max(d, 1e-6)
            u[0] += (fx - u[0]) * s; u[1] += (fy - u[1]) * s
    return dmg


def _retreat(side, foes):
    for u in side:
        if u[2] <= 0:
            continue
        live = [f for f in foes if f[2] > 0]
        if not live:
            return
        n = min(live, key=lambda f: math.dist((u[0], u[1]), (f[0], f[1])))
        dx, dy = u[0] - n[0], u[1] - n[1]; d = math.hypot(dx, dy) or 1.0
        u[0] += dx / d * SPEED; u[1] += dy / d * SPEED


def simulate(state, ours, theirs, H):
    us = [list(u) for u in state[0]]; th = [list(u) for u in state[1]]
    for _ in range(H):
        if ours == "retreat":
            _retreat(us, th); d_th = {}
        else:
            d_th = _act(us, th, ours)
        d_us = _act(th, us, theirs)
        for k, x in d_th.items():
            th[k][2] = max(th[k][2] - x, 0.0)
        for k, x in d_us.items():
            us[k][2] = max(us[k][2] - x, 0.0)
    return us, th


def feats(state):
    us, th = state
    f = lambda side: (sum(u[2] for u in side) / max(sum(u[3] for u in side), 1), sum(u[2] > 0 for u in side) / 5)
    a, b = f(us), f(th)
    return np.array([1.0, a[0] - b[0], a[1] - b[1], a[0], b[0]])


HAND_W = np.array([0.0, 1.0, 0.5, 0.0, 0.0])


def macros(state):
    us, th = state
    ours = [k for k in range(len(th)) if th[k][2] > 0] + ["retreat"]
    theirs = [j for j in range(len(us)) if us[j][2] > 0] or [None]
    return ours, theirs


class SearchPolicy(Policy):
    def __init__(self, kind, w=None, H=3):
        self.kind, self.w, self.H, self.nodes = kind, (HAND_W if w is None else w), H, 0

    def ev(self, s):
        self.nodes += 1
        return float(feats(s) @ self.w)

    def matrix(self, s):
        ours, theirs = macros(s)
        M = np.array([[self.ev(simulate(s, a, b, self.H)) for b in theirs] for a in ours])
        return ours, theirs, M

    def alphabeta(self, s, depth, alpha, beta):
        """Our move then theirs (sequential approximation of the simultaneous step), depth = remaining rounds."""
        ours, theirs = macros(s)
        if depth == 0 or not theirs or theirs == [None] or len(ours) == 1:
            return self.ev(s), None
        best, best_a = -1e9, None
        for a in ours:
            v_a = 1e9
            for b in theirs:
                v, _ = self.alphabeta(simulate(s, a, b, self.H), depth - 1, max(alpha, best), min(beta, v_a))
                v_a = min(v_a, v)
                if v_a <= max(alpha, best):   # prune: opponent already holds us below our best option
                    break
            if v_a > best:
                best, best_a = v_a, a
            if best >= beta:
                break
        return best, best_a

    def choose_macro(self, s):
        if self.kind == "alphabeta":
            return self.alphabeta(s, 2, -1e9, 1e9)[1]
        ours, theirs, M = self.matrix(s)
        if self.kind == "minimax":
            return ours[int(np.argmax(M.min(1)))]
        if self.kind in ("expectimax", "td_expectimax"):
            return ours[int(np.argmax(M.mean(1)))]
        if self.kind == "nash":
            p = nash_row(M)
            return ours[int(np.random.choice(len(ours), p=p))]
        raise ValueError(self.kind)

    def act(self, views, explore):
        R = views[next(iter(views))].R
        s = snapshot(R)
        th_ids = [u[5] for u in s[1]]
        m = self.choose_macro(s) if s[1] else "retreat"
        out = {}
        for a, v in views.items():
            if m == "retreat":
                raw = move_dir(v, False)
            else:
                k = th_ids[m]
                if k in v.attacks:
                    raw = v.n_no + k
                elif v.attacks:   # focus out of range: shoot the weakest enemy in range meanwhile (same as the model)
                    raw = abstract_to_raw(v, 0)
                else:   # walk toward the focus target
                    tgt = v.foes.get(k)
                    raw = None
                    if tgt is not None:
                        best = None
                        for mv, (dx, dy) in {2: (0, 1), 3: (0, -1), 4: (1, 0), 5: (-1, 0)}.items():
                            if v.avail[mv]:
                                sc = dx * (tgt.pos.x - v.me.pos.x) + dy * (tgt.pos.y - v.me.pos.y)
                                if best is None or sc > best[0]:
                                    best = (sc, mv)
                        raw = best[1] if best else None
            out[a] = (raw if raw is not None else (abstract_to_raw(v, 0) or 1), None)
        return out


def nash_row(M):
    """Row player's maximin mixed strategy of the zero-sum matrix game M (minimax theorem), by LP."""
    from scipy.optimize import linprog
    n, m = M.shape
    if n == 1:
        return np.array([1.0])
    # variables p_1..p_n, v ; maximise v s.t. p^T M[:, j] >= v, sum p = 1, p >= 0
    c = np.zeros(n + 1); c[-1] = -1.0
    A = np.hstack([-M.T, np.ones((m, 1))]); b = np.zeros(m)
    Aeq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[1.0], bounds=[(0, 1)] * n + [(None, None)], method="highs")
    p = np.clip(res.x[:n], 0, 1) if res.success else np.ones(n) / n
    return p / p.sum()


def td_learn_weights(states_per_game, outcomes, lr=0.05, gamma=1.0, epochs=3):
    """TD(0) on the evaluation function's linear weights (td_learning.py): V(s_t) <- r + V(s_t+1); terminal = +1 / -1."""
    w = HAND_W.copy()
    for _ in range(epochs):
        for states, won in zip(states_per_game, outcomes):
            F = [feats(s) for s in states]
            for t in range(len(F)):
                target = (1.0 if won else -1.0) if t + 1 == len(F) else gamma * float(F[t + 1] @ w)
                w += lr * (target - float(F[t] @ w)) * F[t]
    return w
