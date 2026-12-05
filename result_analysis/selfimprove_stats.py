"""Reproduces the self-improvement numbers of the final report (Stages 3-5) from the logged games in runs/.
Usage: python -m result_analysis.selfimprove_stats   (run from the repo root; needs runs/ from the experiments)"""
import glob, json, random, re
from math import comb
from smac_llm.par_data import alive, spread, start_situation


def games(d):
    """{scenario: summary} for a TEST run directory."""
    out = {}
    for f in glob.glob(f"runs/{d}/*.jsonl"):
        for l in open(f):
            if '"summary"' in l:
                x = json.loads(l); out[x["scenario"]] = x
    return out


def mcnemar(X, R):
    k = sorted(set(X) & set(R))
    b = sum(X[m]["won"] and not R[m]["won"] for m in k); c = sum(R[m]["won"] and not X[m]["won"] for m in k)
    p = min(1, 2 * sum(comb(b + c, j) for j in range(min(b, c) + 1)) / 2 ** (b + c)) if b + c else 1.0
    return len(k), sum(X[m]["won"] for m in k), sum(R[m]["won"] for m in k), b, c, p


def blocks(d, size=5):
    """Wins per block of `size` consecutive games, for each series file of a self-improvement run."""
    for f in sorted(glob.glob(f"runs/{d}/*.jsonl")):
        S = {}
        for l in open(f):
            if '"summary"' in l:
                x = json.loads(l); S[x["episode"]] = x["won"]
        yield f.split("/")[-1], [sum(S.get(k, 0) for k in range(b, b + size)) for b in range(0, len(S), size)]


def regroup_stats(d):
    """Share of regroup decisions when the team is spread out (spread > 4) or together; gathering before first
    contact on scattered starts."""
    R = dict(dec_s=0, reg_s=0, dec_t=0, reg_t=0, scat=0, gath=0, scat_won=0)
    for f in glob.glob(f"runs/{d}/*.jsonl"):
        steps = []
        for l in open(f):
            x = json.loads(l)
            if x.get("summary"):
                if steps and start_situation(steps[0]["units"])["spread"] > 4:
                    R["scat"] += 1; R["scat_won"] += x["won"]
                    e0 = sum(u["hp"] + u["sh"] for u in steps[0]["units"]["enemies"])
                    a0 = sum(u["hp"] + u["sh"] for u in steps[0]["units"]["allies"])
                    for s in steps:
                        if (sum(u["hp"] + u["sh"] for u in s["units"]["enemies"]) < e0 - 1
                                or sum(u["hp"] + u["sh"] for u in s["units"]["allies"]) < a0 - 1):
                            break
                        if spread(alive(s["units"]["allies"]))[0] <= 4:
                            R["gath"] += 1; break
                steps = []; continue
            steps.append(x)
            k = "s" if spread(alive(x["units"]["allies"]))[0] > 4 else "t"
            for r in x["team_a"]:
                R["dec_" + k] += 1; R["reg_" + k] += r.get("action") == "regroup" or '"regroup"' in (r.get("reply") or "")
    return R


def plan_diversity(G, n=3000, seed=0):
    rnd = random.Random(seed); G = [g for g in G if g]
    t = lambda s: set(re.findall(r"[a-z]+", s.lower()))
    pr = [(rnd.choice(G), rnd.choice(G)) for _ in range(n)]
    return dict(n=len(G), unique=len(set(G)), overlap=sum(len(t(a) & t(b)) / max(1, len(t(a) | t(b))) for a, b in pr) / n,
                regroup=sum("regroup" in g.lower() for g in G) / len(G))


if __name__ == "__main__":
    print("== Stage 3/4: 75-game series in blocks of 5 (wins)")
    for name, b in blocks("curve31_raw"):
        print(f"  {name}: {b}  total {sum(b)}  blocks>=4: {sum(v >= 4 for v in b)}")
    ref = games("awr_sf_test")
    print("== TEST-256 (tools protocol), paired with the stage-1 AWR checkpoint awr_sf_test")
    for d in ["si_beta05_test", "si_beta05_s1_test", "si_beta05_s2_test", "mappo_si_test", "si_lr1e4_test", "si_base_test",
              "last5_test", "last5_s1_test", "si_plan2_base16k_test", "si_plan2_base_test", "mappo_plan2_test"]:
        X = games(d)
        if X:
            n, w, wr, b, c, p = mcnemar(X, ref)
            print(f"  {d:24s} {w}/{n} = {w / n:.1%}   vs AWR {wr}: {b}/{c}  p={p:.3f}")
    print("== Original protocol (no tools), first 128 maps")
    A, B = games("old_test_si_beta05"), games("old_test_awr_unit")
    if A and B:
        print("  si_beta05 vs AWR: n=%d %d vs %d, discordant %d/%d p=%.3f" % mcnemar(A, B))
    print("== Tool use on TEST-256")
    for d in ["awr_sf_test", "si_beta05_test"]:
        R = regroup_stats(d)
        print(f"  {d:16s} regroup | spread>4 {R['reg_s'] / R['dec_s']:.1%}  together {R['reg_t'] / R['dec_t']:.1%}  "
              f"scattered starts {R['scat']}: gathered before contact {R['gath']}, won {R['scat_won']}")
    print("== Guide / plan diversity")
    S = [json.loads(l) for f in glob.glob("runs/selfimprove_train/*.jsonl") for l in open(f) if '"summary"' in l]
    print("  31B guides (training data)", plan_diversity([s.get("guide_before") for s in S]))
    S2 = [json.loads(l) for f in glob.glob("runs/selfimprove_train_plan/*.jsonl") for l in open(f) if '"summary"' in l]
    print("  31B plans rewritten       ", plan_diversity([s.get("guide_before") for s in S2 if s.get("plan_rewritten")]))
    P = games("si_plan2_base_test")
    print("  4B si_plan2 plans (TEST)  ", plan_diversity([x.get("plan_guide") for x in P.values()]))
