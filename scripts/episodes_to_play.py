"""Convert mappo.py episode dumps (one JSON line per game, team A) into the play.py log format that
train.py --mode bc reads (one line per step with team_a records and the step's team reward, plus a summary
line per game). Used for expert iteration: keep only the games the policy WON.

usage: python scripts/episodes_to_play.py IN.jsonl OUT.jsonl [--wins-only] [--max-decisions N] [--seed S]
"""
import collections, json, random, sys


def main():
    src, dst = sys.argv[1], sys.argv[2]
    wins_only = "--wins-only" in sys.argv
    cap = int(sys.argv[sys.argv.index("--max-decisions") + 1]) if "--max-decisions" in sys.argv else 0
    rnd = random.Random(int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0)
    games = []
    for line in open(src):
        e = json.loads(line)
        if e.get("team", "A") != "A":
            continue
        won = bool(e["info"].get("battle_won"))
        if wins_only and not won:
            continue
        games.append((e, won))
    rnd.shuffle(games)
    n_dec, n_games = 0, 0
    with open(dst, "w") as f:
        for k, (e, won) in enumerate(games):
            nd = len(e["decisions"])
            if cap and n_dec + nd > cap:
                break
            by_t = collections.defaultdict(list)
            for d in e["decisions"]:
                by_t[int(d["t"])].append({"agent": d.get("agent"), "prompt": d["prompt"],
                                          "reply": d.get("reply") or "", "valid": d.get("valid", True)})
            rew = e.get("rewards") or []
            for t in sorted(by_t):
                f.write(json.dumps({"episode": k, "step": t, "reward": rew[t] if t < len(rew) else 0.0,
                                    "team_a": by_t[t]}) + "\n")
            f.write(json.dumps({"episode": k, "summary": True, "scenario": e.get("scenario"),
                                "return": float(sum(rew)), "won": won}) + "\n")
            n_dec += nd
            n_games += 1
    print(f"{src}: wrote {n_games} games, {n_dec} decisions -> {dst}")


if __name__ == "__main__":
    main()
