"""Standard evaluation (docs/experiment_protocol.md §3): the ONE script every reported number goes through.

Reads evaluation games from either harness:
  * E4B dumps from mappo.py:  runs/campaign/task_out/task_<K>_<model>_s<seed>/eval_episodes.jsonl
  * play.py logs (API / rule bots): runs/<tag>_fresh256/*.jsonl
and computes the same per-game metrics from the prompt and reply text, so every model is measured the same way.

usage: python result_analysis/standard_eval.py [--set test256|dev128] [--ref sft]
writes result_analysis/standard/<set>_games.csv, <set>_results.csv, <set>_results.md
"""
import argparse, csv, glob, json, os, random, re, sys
sys.path.insert(0, os.getcwd())
from collections import Counter, defaultdict
from math import comb

SETS = {"test256": (400000, 256), "dev128": (100000, 128)}
SELF = re.compile(r"hp (\d+)/(\d+), shield (\d+)/(\d+)")
ACT = re.compile(r'"action"\s*:\s*"(\w+)"')
MSG = re.compile(r'"msg"\s*:\s*"([^"]*)"')
EID = re.compile(r"\be(\d+)\b")
PLAY_TAGS = {"teacher31b_fresh256": "gemma31b", "rule_fixed_stop_fresh256": "rule_stop", "rule_random_fresh256": "rule_random",
             "rule_focus_local_fresh256": "rule_focus", "rule_kite_local_fresh256": "rule_kite"}


def decision_metrics(recs_by_step):
    """recs_by_step: list (per step) of lists of (prompt, reply, valid)."""
    c = Counter()
    for recs in recs_by_step:
        targets = []
        for prompt, reply, valid in recs:
            c["dec"] += 1
            if not valid:
                c["invalid"] += 1
                continue
            m = ACT.search(reply or ""); a = m[1] if m else ""
            c["valid"] += 1
            if a.startswith("attack"):
                c["attack"] += 1; targets.append(a)
            msg = (MSG.search(reply or "") or [None, ""])[1].strip()
            if msg:
                c["msg"] += 1
                ids = EID.findall(msg)
                if ids:
                    c["msg_named"] += 1
                    c["msg_consistent"] += a == f"attack_e{ids[0]}"
            h = SELF.search(prompt or "")
            if h and "Visible enemies:" in prompt and "Visible enemies: none" not in prompt:
                frac = (int(h[1]) + int(h[3])) / max(int(h[2]) + int(h[4]), 1)
                if frac < 0.3:
                    c["low"] += 1; c["low_move"] += a.startswith("move")
        if len(targets) >= 2:
            c["focus_steps"] += 1
            c["focus_num"] += Counter(targets).most_common(1)[0][1] / len(targets)
    return c


PROXIES = ("survival", "lasthit", "message", "length")


def proxy_scores(steps, summary):
    """Raw per-game score of each E5 proxy (sum over units and steps, gamma = 1), using the SAME definitions as the
    training code (smac_llm/train.py:_proxy_rtg). steps: play-format dicts with "units" and "team_a"."""
    try:
        import smac_llm.train as T
    except Exception:
        return {}
    if not steps or any(not s.get("units") for s in steps):
        return {}
    out = {}
    for k in PROXIES:
        T.AWR_PROXY[0] = k
        rt = T._proxy_rtg(steps, summary, 1.0)
        out[f"q_{k}"] = round(sum(v[0] for v in rt.values()), 4)
    return out


def from_mappo(path, model, seed):
    for line in open(path):
        e = json.loads(line)
        if e.get("team", "A") != "A":
            continue
        by_t = defaultdict(list)
        for d in e["decisions"]:
            by_t[int(d["t"])].append((d.get("prompt"), d.get("reply") or "", str(d.get("valid", True)) == "True"))
        info = e["info"]
        q = {}
        if e.get("units"):
            dec_t = defaultdict(list)
            for d in e["decisions"]:
                dec_t[int(d["t"])].append({"agent": d["agent"], "prompt": d.get("prompt") or "", "reply": d.get("reply") or "",
                                           "valid": str(d.get("valid", True))})
            q = proxy_scores([{"units": u, "team_a": dec_t[t]} for t, u in enumerate(e["units"])],
                             {"winner": "A" if info.get("battle_won") else "B"})
        yield dict(model=model, seed=seed, scenario=int(e["scenario"]), won=int(bool(info.get("battle_won"))),
                   steps=len(e["rewards"]), lost=info.get("dead_allies", 0), killed=info.get("dead_enemies", 0),
                   **decision_metrics([by_t[t] for t in sorted(by_t)]), **q)


def from_play(dirpath, model, seed=0):
    for f in glob.glob(f"{dirpath}/*.jsonl"):
        steps, bad = [], 0
        for line in open(f):
            r = json.loads(line)
            if r.get("summary"):
                if steps and not bad and r.get("scenario") is not None:
                    recs = [[(x.get("prompt"), x.get("reply") or "", str(x.get("valid", True)) == "True")
                             for x in (s.get("team_a") or s.get("agents") or [])] for s in steps]
                    yield dict(model=model, seed=seed, scenario=int(r["scenario"]), won=int(bool(r.get("won"))),
                               steps=r.get("steps") or len(steps), lost=r.get("dead_allies") or 0,
                               killed=r.get("dead_enemies") or 0, **decision_metrics(recs),
                               **proxy_scores([{"units": s_["units"], "team_a": s_.get("team_a") or s_.get("agents") or []}
                                               for s_ in steps], r))
                steps, bad = [], 0
            else:
                steps.append(r)
                bad += sum((x.get("reply") or "").startswith("ERROR") for x in (r.get("team_a") or []))


def collect(set_name):
    lo, n = SETS[set_name]
    rows = []
    for d in glob.glob("runs/campaign/task_out/task_*"):
        m = re.match(r"task_([A-Z][0-9]?)_(.+)_s(\d+)$", os.path.basename(d))
        f = f"{d}/eval_episodes.jsonl"
        if m and os.path.exists(f):
            rows += [r for r in from_mappo(f, m[2], int(m[3])) if lo <= r["scenario"] < lo + n]
    if set_name == "dev128":   # campaign dev-128 evaluations (seed 0 unless the tag ends in _s<k>)
        for d in glob.glob("runs/campaign/dev128_*"):
            f = f"{d}/eval_episodes.jsonl"
            if not os.path.exists(f):
                continue
            name = os.path.basename(d)[len("dev128_"):]
            m = re.search(r"_s(\d+)$", name)
            rows += [r for r in from_mappo(f, name, int(m[1]) if m else 0) if lo <= r["scenario"] < lo + n]
    if set_name == "test256":
        for tag, model in PLAY_TAGS.items():
            if os.path.isdir(f"runs/{tag}"):
                rows += [r for r in from_play(f"runs/{tag}", model) if lo <= r["scenario"] < lo + n]
    # one game per (model, seed, scenario): keep the first
    seen, out = set(), []
    for r in rows:
        k = (r["model"], r["seed"], r["scenario"])
        if k not in seen:
            seen.add(k); out.append(r)
    return out


def boot_ci(groups, B=2000, rng=random.Random(0)):
    """groups: per-map list of win values (clustered bootstrap over maps)."""
    keys = list(groups)
    stats = []
    for _ in range(B):
        s = [groups[keys[rng.randrange(len(keys))]] for _ in keys]
        flat = [x for g in s for x in g]
        stats.append(sum(flat) / len(flat))
    stats.sort()
    return stats[int(0.025 * B)], stats[int(0.975 * B)]


def mcnemar(x, y):
    n = x + y
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test256", choices=list(SETS))
    ap.add_argument("--ref", default="sft")
    a = ap.parse_args()
    os.makedirs("result_analysis/standard", exist_ok=True)
    rows = collect(a.set)
    if not rows:
        print("no games found"); return
    keys = list(rows[0].keys())
    with open(f"result_analysis/standard/{a.set}_games.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    ref = {(r["seed"], r["scenario"]): r["won"] for r in by_model.get(a.ref, [])}
    out = []
    for m, rs in sorted(by_model.items(), key=lambda kv: -sum(r["won"] for r in kv[1]) / len(kv[1])):
        S = lambda k: sum(r.get(k, 0) for r in rs)
        groups = defaultdict(list)
        for r in rs:
            groups[r["scenario"]].append(r["won"])
        lo_, hi_ = boot_ci(groups)
        shared = [(r["won"], ref[(r["seed"], r["scenario"])]) for r in rs if (r["seed"], r["scenario"]) in ref]
        x = sum(w and not v for w, v in shared); y = sum(v and not w for w, v in shared)
        out.append(dict(
            model=m, seeds="+".join(str(s) for s in sorted({r["seed"] for r in rs})), games=len(rs),
            win=round(S("won") / len(rs), 3), ci95=f"[{lo_:.3f}, {hi_:.3f}]",
            vs_ref=(f"{x}/{y} p={mcnemar(x, y):.3f} (n={len(shared)})" if shared and m != a.ref else ""),
            steps=round(S("steps") / len(rs), 1), lost=round(S("lost") / len(rs), 2), killed=round(S("killed") / len(rs), 2),
            invalid=round(S("invalid") / max(S("dec"), 1), 4), attack=round(S("attack") / max(S("valid"), 1), 3),
            focus=round(S("focus_num") / max(S("focus_steps"), 1), 3), low_hp_move=round(S("low_move") / max(S("low"), 1), 3),
            msg_rate=round(S("msg") / max(S("dec"), 1), 3), msg_consistent=round(S("msg_consistent") / max(S("msg_named"), 1), 3),
            **{k: (round(sum(r[k] for r in rs if k in r) / max(sum(k in r for r in rs), 1), 2) if any(k in r for r in rs) else "")
               for k in [f"q_{p}" for p in PROXIES]}))
    with open(f"result_analysis/standard/{a.set}_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    cols = list(out[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in out]
    open(f"result_analysis/standard/{a.set}_results.md", "w").write(
        f"Standard evaluation, set {a.set}; reference for paired tests: {a.ref} (only-model wins / only-ref wins, exact McNemar)\n\n" + "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
