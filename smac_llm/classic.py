"""CS221 classic algorithms on the same SMACv2 task as our LLM squad (Dec 2; user: "test every algorithm from the
CS221 RL and games lectures on CPU and compare traditional RL with the LLM agent"). CPU only, no language model.

Same game as the LLM: 10gen_protoss 5v5 vs the built-in AI (difficulty 7); evaluation on the SAME TEST maps
(scenario ids 400000-400255, lineups seeded the same way as smac_llm/game.py). Every unit is controlled by the same
(shared) policy, like the LLM squad. Algorithms follow the lecture code (github.com/stanford-cs221/lectures:
reinforcement_learning.py, td_learning.py, policy_gradient.py, games.py, simultaneous_games.py) and hw4 (mountaincar:
value iteration, tabular / function-approximation Q-learning, policy gradient) / hw5 (pacman: minimax, alpha-beta,
expectimax, evaluation functions).

Representations (stated plainly, they are hand-designed; the LLM instead reads a text observation):
  abstract state  psi(unit) = (type, HP bin, weapon ready, #enemies in my range 0/1/2+, #enemies that can hit me
                  0/1/2+, alive-count advantage -/0/+)                                  -> 486 states (tabular)
  abstract action 0 attack the weakest enemy in range, 1 attack the nearest enemy in range, 2 advance (toward the
                  enemy centre), 3 retreat (away from the nearest enemy), 4 stop            (tabular, VI, search)
  raw features    phi(unit, raw action) for linear Q / policy gradient / imitation over the raw SMAC actions.
Reward: SMAC's own reward (damage + kills + win bonus, scaled to <= 20 per game), shared by the team.

usage (one algorithm per process; workers = SC2 instances):
  python -m smac_llm.classic --algo qlearn --games 2000 --workers 24 --out runs/classic/qlearn
"""
from __future__ import annotations

import argparse, json, math, multiprocessing as mp, os, pickle, random, time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ABS_ACTIONS = ["attack_weakest", "attack_nearest", "advance", "retreat", "stop"]
TYPES = ["zealot", "stalker", "colossus"]
MOVES = {2: (0, 1), 3: (0, -1), 4: (1, 0), 5: (-1, 0)}   # SMAC: 2 north, 3 south, 4 east, 5 west


# ------------------------------------------------------------------------------------------- environment
class Runner:
    def __init__(self, seed: int):
        from .run import make_env
        from .text_env import TextSMAC
        ns = NS(map="10gen_protoss", n_units=5, n_enemies=None, difficulty="7", seed=seed, replay_dir=None)
        self.wrapper, self.env = make_env(ns)
        self.tx = TextSMAC(self.env)

    def reset(self, scenario: int | None):
        if scenario is not None:   # same seeding as smac_llm/game.py Game._seed_scenario
            random.seed(scenario)
            for k, d in enumerate(getattr(self.wrapper, "env_key_to_distribution_map", {}).values()):
                d.rng = np.random.default_rng(scenario * 1000 + k)
        self.wrapper.reset()

    def step(self, actions):
        r, done, info = self.wrapper.step(actions)
        return r, done, bool(info.get("battle_won", False))

    def close(self):
        try:
            self.wrapper.close()
        except Exception:
            pass


def hs(u):
    return (u.health + u.shield) if u.health > 0 else 0.0


def hmax(u):
    return max(u.health_max + u.shield_max, 1.0)


def utype(R, u):
    return R.tx._own_type_name(u.unit_type)


def dist(a, b):
    return math.dist((a.pos.x, a.pos.y), (b.pos.x, b.pos.y))


RANGE = {"zealot": 1.0, "stalker": 6.0, "colossus": 7.0}


def unit_view(R, a):
    """Everything the featurisers need about unit a (team-shared information, like the LLM's structured reports)."""
    env = R.env
    me = env.get_unit_by_id(a)
    foes = {k: u for k, u in env.enemies.items() if u.health > 0}
    mates = [u for i, u in env.agents.items() if u.health > 0]
    avail = env.get_avail_agent_actions(a)
    n_no = env.n_actions_no_attack
    attacks = [k for k in foes if n_no + k < len(avail) and avail[n_no + k]]
    t = utype(R, me)
    threat = sum(dist(me, u) <= RANGE.get(utype(R, u), 6) + 0.5 for u in foes.values())
    return NS(R=R, a=a, me=me, t=t, foes=foes, mates=mates, avail=avail, n_no=n_no, attacks=attacks, threat=threat,
              ready=me.weapon_cooldown <= 8, hpf=hs(me) / hmax(me))


def abstract_state(v):
    hb = 0 if v.hpf < 0.34 else (1 if v.hpf < 0.67 else 2)
    nr = min(len(v.attacks), 2)
    nt = min(v.threat, 2)
    adv = len(v.mates) - len(v.foes)
    ad = 0 if adv < 0 else (1 if adv == 0 else 2)
    return (TYPES.index(v.t) if v.t in TYPES else 0, hb, int(v.ready), nr, nt, ad)


def move_dir(v, toward: bool):
    """Raw move index that best approaches (toward=True) the enemy centre, or gets away from the nearest enemy."""
    if not v.foes:
        return None
    if toward:
        cx = np.mean([u.pos.x for u in v.foes.values()]); cy = np.mean([u.pos.y for u in v.foes.values()])
        tx, ty = cx - v.me.pos.x, cy - v.me.pos.y
    else:
        near = min(v.foes.values(), key=lambda u: dist(v.me, u))
        tx, ty = v.me.pos.x - near.pos.x, v.me.pos.y - near.pos.y
    best = None
    for m, (dx, dy) in MOVES.items():
        if v.avail[m]:
            sc = dx * tx + dy * ty
            if best is None or sc > best[0]:
                best = (sc, m)
    return best[1] if best else None


def abstract_to_raw(v, k):
    """Abstract action -> raw SMAC action index, or None if unavailable now."""
    if k == 0 and v.attacks:
        return v.n_no + min(v.attacks, key=lambda e: (hs(v.foes[e]), e))
    if k == 1 and v.attacks:
        return v.n_no + min(v.attacks, key=lambda e: (dist(v.me, v.foes[e]), e))
    if k == 2:
        return move_dir(v, True)
    if k == 3:
        return move_dir(v, False)
    if k == 4 and v.avail[1]:
        return 1
    return None


def raw_candidates(v):
    c = [m for m in MOVES if v.avail[m]] + [v.n_no + e for e in v.attacks]
    if v.avail[1]:
        c.append(1)
    return c


N_PHI = 22


def phi(v, raw):
    """Features of (unit, raw action) for linear Q / softmax policies (function approximation, policy_gradient.py)."""
    f = np.zeros(N_PHI)
    f[0] = 1.0
    f[1] = v.hpf; f[2] = float(v.ready); f[3] = min(v.threat, 5) / 5; f[4] = (len(v.mates) - len(v.foes)) / 5
    if raw >= v.n_no:
        e = v.foes[raw - v.n_no]
        weakest = min(hs(u) for u in v.foes.values())
        nm = sum(1 for u in v.mates if dist(u, e) <= 6.5)
        f[5] = 1.0; f[6] = hs(e) / hmax(e); f[7] = float(hs(e) <= weakest + 1e-6); f[8] = dist(v.me, e) / 10
        f[9] = nm / 5; f[10] = float(v.ready); f[11:14] = [float(_t(e) == ty) for ty in TYPES]
        f[14] = f[6] * (1 - v.hpf)
    elif raw in MOVES:
        dx, dy = MOVES[raw]
        cx = np.mean([u.pos.x for u in v.foes.values()]) if v.foes else v.me.pos.x
        cy = np.mean([u.pos.y for u in v.foes.values()]) if v.foes else v.me.pos.y
        to = np.array([cx - v.me.pos.x, cy - v.me.pos.y]); n = np.linalg.norm(to) or 1.0
        toward = (dx * to[0] + dy * to[1]) / n
        f[15] = 1.0; f[16] = toward; f[17] = toward * (1 - float(v.ready)); f[18] = toward * (1 - v.hpf)
        f[19] = toward * min(v.threat, 5) / 5; f[20] = toward * float(not v.attacks)
    else:
        f[21] = 1.0
    return f


_TYPE_OF = {}


def _t(u):
    return _TYPE_OF.get(u.unit_type, "stalker")


# ------------------------------------------------------------------------------------------- policies
class Policy:
    """act(views) -> {agent: (raw action, record)}; record goes into the trajectory for the learner."""
    tabular = False

    def act(self, views, explore: bool):
        raise NotImplementedError


class TabularPolicy(Policy):
    tabular = True

    def __init__(self, Q=None, eps=0.1):
        self.Q, self.eps = Q if Q is not None else {}, eps

    def choose(self, s, legal, explore):
        if explore and random.random() < self.eps:
            return random.choice(legal)
        q = [self.Q.get((s, k), 0.0) for k in legal]
        m = max(q)
        return random.choice([k for k, x in zip(legal, q) if x == m])

    def act(self, views, explore):
        out = {}
        for a, v in views.items():
            s = abstract_state(v)
            legal = [k for k in range(len(ABS_ACTIONS)) if abstract_to_raw(v, k) is not None] or [4]
            k = self.choose(s, legal, explore)
            raw = abstract_to_raw(v, k)
            out[a] = (raw if raw is not None else 0, (s, k, tuple(legal)))
        return out


class LinearPolicy(Policy):
    """softmax (policy gradient / imitation) or epsilon-greedy over linear Q (function approximation)."""

    def __init__(self, w=None, mode="softmax", eps=0.1, temp=1.0):
        self.w, self.mode, self.eps, self.temp = (w if w is not None else np.zeros(N_PHI)), mode, eps, temp

    def act(self, views, explore):
        out = {}
        for a, v in views.items():
            cand = raw_candidates(v) or [1]
            F = np.array([phi(v, c) for c in cand])
            sc = F @ self.w
            if self.mode == "softmax":
                if explore:
                    p = np.exp((sc - sc.max()) / self.temp); p /= p.sum()
                    i = int(np.random.choice(len(cand), p=p))
                else:
                    i = int(np.argmax(sc))
            else:
                i = random.randrange(len(cand)) if (explore and random.random() < self.eps) else int(np.argmax(sc))
            out[a] = (cand[i], (F, i))
        return out


class ScriptPolicy(Policy):
    """Static baselines from the lecture (StaticAgent): random legal action, always-attack-weakest."""

    def __init__(self, kind):
        self.kind = kind

    def act(self, views, explore):
        out = {}
        if self.kind in ("rule_focus", "rule_kite"):   # the SAME rule bots as the LLM evaluation (game.KitePolicy)
            import json as _j
            from .game import KitePolicy
            if not hasattr(self, "_kp"):
                self._kp = KitePolicy() if self.kind == "rule_kite" else KitePolicy(local=True, kite=False)
            R = views[next(iter(views))].R
            res = self._kp.act(R.tx, list(views), None)
            for a, (txt, _) in res.items():
                name = _j.loads(txt)["action"]
                out[a] = (R.tx.action_menu(a).get(name, 1), None)
            return out
        if self.kind.startswith("regroup"):   # game.RegroupPolicy (the recorded teacher), spec regroup:spread:far
            import json as _j
            from .game import make_opponent
            if not hasattr(self, "_kp"):
                self._kp = make_opponent(self.kind, "struct", None, None)
            R = views[next(iter(views))].R
            res = self._kp.act(R.tx, list(views), None)
            for a, (txt, _) in res.items():
                out[a] = (R.tx.action_menu(a).get(_j.loads(txt)["action"], 1), None)
            return out
        if self.kind.startswith("rule_regroup"):   # Dec 2 diagnosis: kite bot + concentrate the squad (see why/ analysis)
            import json as _j, math as _m
            from types import SimpleNamespace as NS
            from .game import KitePolicy
            if not hasattr(self, "_kp"):
                self._kp = KitePolicy()
            R = views[next(iter(views))].R; env = R.env
            res = self._kp.act(R.tx, list(views), None)
            me = {a: env.get_unit_by_id(a) for a in views}
            foes = [u for u in env.enemies.values() if u.health > 0]
            cx = sum(u.pos.x for u in me.values()) / len(me); cy = sum(u.pos.y for u in me.values()) / len(me)
            spread = sum(_m.dist((u.pos.x, u.pos.y), (cx, cy)) for u in me.values()) / len(me)
            R_GATHER = {"rule_regroup": 3.0, "rule_regroup2": 5.0, "rule_regroup_iso": 1e9}[self.kind]
            for a, (txt, _) in res.items():
                name = _j.loads(txt)["action"]
                u = me[a]
                mates = sum(_m.dist((u.pos.x, u.pos.y), (w.pos.x, w.pos.y)) < 5 for b, w in me.items() if b != a)
                d_near = min((_m.dist((u.pos.x, u.pos.y), (f.pos.x, f.pos.y)) for f in foes), default=99)
                far = _m.dist((u.pos.x, u.pos.y), (cx, cy)) > 3
                gather = spread > R_GATHER and far            # squad scattered: walk to the centroid first
                iso = mates == 0 and d_near < 9 and len(me) > 1 and far   # alone in contact: fall back to the team
                if gather or iso:
                    raw = R.tx.move_toward(a, NS(pos=NS(x=cx, y=cy)))
                else:
                    raw = R.tx.action_menu(a).get(name, 1)
                out[a] = (raw, None)
            return out
        for a, v in views.items():
            if self.kind == "random":
                c = raw_candidates(v) or [1]
                out[a] = (random.choice(c), None)
            else:   # focus: attack the weakest in range, else advance
                raw = abstract_to_raw(v, 0)
                if raw is None:
                    raw = abstract_to_raw(v, 2)
                out[a] = (raw if raw is not None else 1, None)
        return out


# ------------------------------------------------------------------------------------------- rollouts (workers)
def play(R, policy, scenario, explore):
    R.reset(scenario)
    for u in list(R.env.enemies.values()) + list(R.env.agents.values()):
        _TYPE_OF.setdefault(u.unit_type, R.tx._own_type_name(u.unit_type))
    traj, ret, won, steps = [], 0.0, False, 0
    while True:
        env = R.env
        alive = [a for a in range(env.n_agents) if env.get_unit_by_id(a).health > 0]
        views = {a: unit_view(R, a) for a in alive}
        choice = policy.act(views, explore)
        acts = []
        for a in range(env.n_agents):
            if a in choice:
                raw = choice[a][0]
                acts.append(raw if env.get_avail_agent_actions(a)[raw] else (1 if env.get_avail_agent_actions(a)[1] else 0))
            else:
                acts.append(0)
        r, done, won = R.step(acts)
        ret += r; steps += 1
        traj.append({"rec": {a: c[1] for a, c in choice.items()}, "r": r, "done": done})
        if getattr(policy, "record_states", False):
            from .classic_games import snapshot as _snap
            traj[-1]["state"] = _snap(R)
        if done:
            break
    return {"traj": traj, "ret": ret, "won": won, "steps": steps, "scenario": scenario}


def _worker(conn, seed):
    os.environ.setdefault("SC2PATH", str(Path(__file__).resolve().parent.parent / "external/sc2/StarCraftII"))
    R = Runner(seed)
    while True:
        msg = conn.recv()
        if msg is None:
            break
        policy, scenario, explore = pickle.loads(msg)
        try:
            out = play(R, policy, scenario, explore)
        except Exception as e:   # SC2 hiccup: restart the client and report a failed game
            out = {"error": repr(e)}
            R.close(); R = Runner(seed + 7)
        conn.send(pickle.dumps(out))
    R.close()


class Pool:
    def __init__(self, n, seed=4242):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, seed + 97 * i), daemon=True)
            p.start(); self.conns.append(a); self.procs.append(p)

    def run(self, policy, scenarios, explore):
        """Play one game per scenario (None = random training map), as many in parallel as workers."""
        res, todo, busy = [], list(scenarios), {}
        blob = lambda s: pickle.dumps((policy, s, explore))
        while todo or busy:
            for i, c in enumerate(self.conns):
                if i not in busy and todo:
                    s = todo.pop(0); c.send(blob(s)); busy[i] = s
            for i in list(busy):
                if self.conns[i].poll(0.01):
                    out = pickle.loads(self.conns[i].recv()); busy.pop(i)
                    if "error" not in out:
                        res.append(out)
        return res

    def close(self):
        for c in self.conns:
            try:
                c.send(None)
            except Exception:
                pass


# ------------------------------------------------------------------------------------------- learners
GAMMA = 0.99


def unit_seqs(game):
    """Per-unit transition sequences [(record, reward, done_at_end)] from one game (team reward shared)."""
    seqs = {}
    for st in game["traj"]:
        for a, rec in st["rec"].items():
            seqs.setdefault(a, []).append([rec, st["r"]])
    return seqs.values()


class Tabular:
    """MC (model-free Monte Carlo), SARSA, Q-learning -- reinforcement_learning.py; epsilon-greedy exploration."""

    def __init__(self, kind, lr=0.1, eps=0.2):
        self.kind, self.lr = kind, lr
        self.pol = TabularPolicy({}, eps)

    def update(self, games):
        Q = self.pol.Q
        for g in games:
            for seq in unit_seqs(g):
                if self.kind == "mc":
                    G = 0.0
                    for (s, k, legal), r in reversed(seq):
                        G = r + GAMMA * G
                        Q[(s, k)] = Q.get((s, k), 0.0) + self.lr * (G - Q.get((s, k), 0.0))
                    continue
                for i, ((s, k, legal), r) in enumerate(seq):
                    if i + 1 < len(seq):
                        s2, k2, legal2 = seq[i + 1][0]
                        nxt = Q.get((s2, k2), 0.0) if self.kind == "sarsa" else max(Q.get((s2, j), 0.0) for j in legal2)
                    else:
                        nxt = 0.0
                    Q[(s, k)] = Q.get((s, k), 0.0) + self.lr * (r + GAMMA * nxt - Q.get((s, k), 0.0))

    def policy(self, explore=True):
        return self.pol


class ModelBasedVI:
    """Model-based value iteration (reinforcement_learning.py ModelBasedValueIteration): estimate T(s'|s,a) and
    R(s,a) from counts, solve the estimated MDP with value iteration (mdp.py), act greedily (epsilon-greedy)."""

    def __init__(self, eps=0.2):
        self.N, self.Rs, self.pol = {}, {}, TabularPolicy({}, eps)

    def update(self, games):
        for g in games:
            for seq in unit_seqs(g):
                for i, ((s, k, legal), r) in enumerate(seq):
                    s2 = seq[i + 1][0][0] if i + 1 < len(seq) else "END"
                    self.N.setdefault((s, k), {}); self.N[(s, k)][s2] = self.N[(s, k)].get(s2, 0) + 1
                    self.Rs[(s, k)] = self.Rs.get((s, k), 0.0) + r
        V = {}
        for _ in range(200):   # value iteration on the estimated MDP
            Qn, delta = {}, 0.0
            for (s, k), nxt in self.N.items():
                n = sum(nxt.values())
                Qn[(s, k)] = self.Rs[(s, k)] / n + GAMMA * sum(c / n * V.get(s2, 0.0) for s2, c in nxt.items() if s2 != "END")
            V2 = {}
            for (s, k), q in Qn.items():
                V2[s] = max(V2.get(s, -1e9), q)
            delta = max((abs(V2[s] - V.get(s, 0.0)) for s in V2), default=0.0)
            V = V2
            if delta < 1e-5:
                break
        self.pol.Q = Qn

    def policy(self, explore=True):
        return self.pol


class LinearQ:
    """Q-learning with linear function approximation (policy_gradient.py ParameterizedQLearning; hw4)."""

    def __init__(self, lr=0.01, eps=0.2):
        self.lr, self.pol = lr, LinearPolicy(np.zeros(N_PHI), mode="q", eps=eps)

    def update(self, games):
        w = self.pol.w
        for g in games:
            for seq in unit_seqs(g):
                for i, ((F, j), r) in enumerate(seq):
                    nxt = float((seq[i + 1][0][0] @ w).max()) if i + 1 < len(seq) else 0.0
                    err = F[j] @ w - (r + GAMMA * nxt)
                    w -= self.lr * np.clip(err, -5, 5) * F[j]

    def policy(self, explore=True):
        return self.pol


class PolicyGradient:
    """REINFORCE (policy_gradient.py Reinforce) with a baseline (variance_reduction), or actor-critic (hw4
    pg_bootstrap): advantage r + gamma V(s') - V(s) with a linear critic on the unit-state features."""

    def __init__(self, kind, lr=0.01, lr_v=0.02):
        self.kind, self.lr, self.lr_v = kind, lr, lr_v
        self.pol = LinearPolicy(np.zeros(N_PHI), mode="softmax")
        self.v = np.zeros(5)
        self.base = {}

    def _grad(self, F, j, w):
        sc = F @ w; p = np.exp(sc - sc.max()); p /= p.sum()
        return F[j] - p @ F

    def update(self, games):
        w = self.pol.w; g_acc = np.zeros_like(w); n = 0
        for g in games:
            for seq in unit_seqs(g):
                if self.kind == "reinforce":
                    G, rets = 0.0, []
                    for _, r in reversed(seq):
                        G = r + GAMMA * G; rets.append(G)
                    rets.reverse()
                    for t, (((F, j), r), G) in enumerate(zip(seq, rets)):
                        b = self.base.get(t, 0.0)
                        g_acc += (G - b) * self._grad(F, j, w); n += 1
                        self.base[t] = b + 0.05 * (G - b)
                else:   # actor-critic
                    for i, ((F, j), r) in enumerate(seq):
                        s = F[j][:5]
                        s2 = seq[i + 1][0][0][seq[i + 1][0][1]][:5] if i + 1 < len(seq) else None
                        td = r + (GAMMA * float(s2 @ self.v) if s2 is not None else 0.0) - float(s @ self.v)
                        self.v += self.lr_v * np.clip(td, -5, 5) * s
                        g_acc += np.clip(td, -5, 5) * self._grad(F, j, w); n += 1
        if n:
            w += self.lr * g_acc / n * 50

    def policy(self, explore=True):
        return self.pol


class Search:
    """games.py / simultaneous_games.py search policies (smac_llm/classic_games.py). No learning, except td_*: the
    evaluation function's weights are learned by TD(0) on the games played during 'training'."""

    def __init__(self, kind):
        from .classic_games import SearchPolicy
        self.kind = kind
        self.pol = SearchPolicy(kind)
        self.pol.record_states = kind.startswith("td_")
        self.S, self.O = [], []

    def update(self, games):
        if not self.kind.startswith("td_"):
            return
        from .classic_games import td_learn_weights
        for g in games:
            self.S.append([st["state"] for st in g["traj"] if "state" in st]); self.O.append(g["won"])
        self.pol.w = td_learn_weights(self.S, self.O)

    def policy(self, explore=True):
        self.pol.record_states = explore and self.kind.startswith("td_")
        return self.pol


class ImitateKite:
    """Imitation learning (policy_gradient.py imitation_learning): fit the linear softmax policy to the expert's
    choices (expert = the kite rule bot, 60% on TEST); training games are played BY THE EXPERT (behaviour cloning)."""

    def __init__(self, lr=0.5):
        self.expert = ExpertRecorder()
        self.pol = LinearPolicy(np.zeros(N_PHI), mode="softmax")
        self.data, self.lr = [], lr

    def update(self, games):
        for g in games:
            for st in g["traj"]:
                self.data += [x for x in st["rec"].values() if x is not None]
        self.fitted = False

    def fit(self):
        """Gradient ascent on the log-likelihood of the expert's choices (padded, vectorised; <= 200k examples)."""
        data = self.data if len(self.data) <= 200000 else random.Random(0).sample(self.data, 200000)
        K = max(len(F) for F, _ in data)
        X = np.zeros((len(data), K, N_PHI)); mask = np.zeros((len(data), K), bool); y = np.zeros(len(data), int)
        for i, (F, j) in enumerate(data):
            X[i, :len(F)] = F; mask[i, :len(F)] = True; y[i] = j
        w = self.pol.w
        for _ in range(300):
            sc = np.where(mask, X @ w, -1e9); sc -= sc.max(1, keepdims=True)
            p = np.exp(sc) * mask; p /= p.sum(1, keepdims=True)
            g = (X[np.arange(len(y)), y] - (p[:, :, None] * X).sum(1)).mean(0)
            w += self.lr * g
        self.fitted = True

    def policy(self, explore=True):
        if explore:
            return self.expert
        if not getattr(self, "fitted", False):
            self.fit()
        return self.pol


class ExpertRecorder(Policy):
    def __init__(self):
        self.inner = ScriptPolicy("rule_kite")

    def act(self, views, explore):
        res = self.inner.act(views, False)
        out = {}
        for a, (raw, _) in res.items():
            cand = raw_candidates(views[a]) or [1]
            if raw not in cand:
                cand.append(raw)
            F = np.array([phi(views[a], c) for c in cand])
            out[a] = (raw, (F, cand.index(raw)))
        return out


class Static:
    def __init__(self, kind):
        self.pol = ScriptPolicy(kind)

    def update(self, games):
        pass

    def policy(self, explore=True):
        return self.pol


def make_algo(name):
    if name.startswith("regroup"):
        return Static(name)
    return {"random": lambda: Static("random"), "focus": lambda: Static("focus"),
            "rule_focus": lambda: Static("rule_focus"), "rule_kite": lambda: Static("rule_kite"),
            "rule_regroup": lambda: Static("rule_regroup"), "rule_regroup2": lambda: Static("rule_regroup2"), "rule_regroup_iso": lambda: Static("rule_regroup_iso"),
            "mc": lambda: Tabular("mc"), "sarsa": lambda: Tabular("sarsa"), "qlearn": lambda: Tabular("qlearn"),
            "mbvi": ModelBasedVI, "linq": LinearQ, "bc_kite": ImitateKite,
            "minimax": lambda: Search("minimax"), "expectimax": lambda: Search("expectimax"),
            "alphabeta": lambda: Search("alphabeta"), "nash": lambda: Search("nash"),
            "td_expectimax": lambda: Search("td_expectimax"),
            "reinforce": lambda: PolicyGradient("reinforce"), "actor_critic": lambda: PolicyGradient("ac")}[name]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True)
    ap.add_argument("--games", type=int, default=2000, help="training games (the LLM squad saw ~2,000)")
    ap.add_argument("--steps", type=int, default=0, help="if > 0: train until this many ENV steps (overrides --games)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--test", type=int, default=256, help="greedy evaluation games on TEST maps 400000+")
    ap.add_argument("--test-start", type=int, default=400000, help="first evaluation map (100000 = dev, for tuning)")
    ap.add_argument("--eval-every", type=int, default=500, help="also evaluate on 64 dev maps 100000+ every N games")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    algo = make_algo(a.algo)
    pool = Pool(a.workers)
    log = open(out / "train_log.jsonl", "a")
    t0, played, next_seed, wins, env_steps = time.time(), 0, 700000, [], 0
    if a.steps:
        a.games = 10 ** 9
    last_log = 0
    try:
        while played < a.games and (not a.steps or env_steps < a.steps):
            n = min(a.workers, a.games - played)
            games = pool.run(algo.policy(True), list(range(next_seed, next_seed + n)), True)
            next_seed += n; played += n
            algo.update(games)
            wins += [g["won"] for g in games]
            env_steps += sum(g["steps"] for g in games)
            if played - last_log >= max(a.workers * 5, 200) or played >= a.games:
                last_log = played
                rec = {"games": played, "env_steps": env_steps, "train_win_last200": round(float(np.mean(wins[-200:])), 3),
                       "mean_return": round(float(np.mean([g["ret"] for g in games])), 2), "min": round((time.time() - t0) / 60, 1)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if a.eval_every and played % a.eval_every < n and played < a.games:
                dev = pool.run(algo.policy(False), list(range(100000, 100064)), False)
                rec = {"games": played, "env_steps": env_steps, "dev64_win": round(float(np.mean([g["won"] for g in dev])), 3)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        pickle.dump(algo, open(out / "algo.pkl", "wb"))
        test = pool.run(algo.policy(False), list(range(a.test_start, a.test_start + a.test)), False)
        res = {"algo": a.algo, "train_games": played, "train_env_steps": env_steps, "test_games": len(test),
               "test_win": round(float(np.mean([g["won"] for g in test])), 4),
               "test_wins_by_map": {g["scenario"]: int(g["won"]) for g in test},
               "minutes": round((time.time() - t0) / 60, 1)}
        json.dump(res, open(out / "result.json", "w"), indent=1)
        print("RESULT", a.algo, res["test_win"], "on", len(test), "TEST maps", flush=True)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
