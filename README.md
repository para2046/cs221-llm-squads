# Small language models as a StarCraft II squad

Each of the 5 units in a SMACv2 squad is controlled by its own call to a small language model (Gemma 4 E4B + LoRA).
At every step a unit reads a text observation and replies `{"action": <legal action>, "msg": <=8 words}`.
The squad plays the StarCraft II built-in AI (difficulty 7) on `10gen_protoss` 5v5.

We post-train the E4B in two ways:
- imitation of an open-weight teacher (Gemma 4 31B);
- reinforcement learning.

We also study:
- **early (per-unit) rewards**;
- **reward hacking** with deliberately misspecified rewards;
- **model-written memory** of past games;
- **manipulation** by a compromised teammate.

CS221 final project. This repository holds the code; the report and presentation are not included.
Earlier demo (31B squad, C0 vs C2 communication): https://claude.ai/artifact/KBMsSf2gCHgWGRyRqchZzW

## Setting: two squads, three roles

![Zealot, stalker and colossus (unit art from the report's Figure 2; ours teal, enemy orange), with health, shield, range and speed](docs/roles.png)

Each side gets five units drawn from zealot, stalker and colossus (45 / 45 / 10%), the same types on both sides. Each of our units is controlled by its own Gemma 4 E4B agent; the enemy is the StarCraft II built-in AI (difficulty 7).

## Demo: one map, four squads

[![Four Gemma 4 E4B squads on the same StarCraft II map](docs/demo_thumb.jpg)](https://youtu.be/0CRpOWosIw4)

Four versions of the same 4B model play map 900001 from identical spawns (real StarCraft II rendering of each replay):
Base E4B (loss), Guide-free E4B (win), Guide-free E4B + MAPPO (win), Self-planning E4B (win).
Under each game: every unit's order and team message; at the bottom: the plan the Self-planning E4B wrote at step 0.

- **Watch on YouTube:** https://youtu.be/0CRpOWosIw4 (click the thumbnail above)
- **Demo page** (video, team messages, the plan): https://claude.ai/artifact/3BDNTPfmy9JwLSasvFFkaB
- **Per-unit replay viewer** (each unit's observation, order and messages, step by step, over the SC2 video; replays downloadable): https://claude.ai/artifact/Qc71rwCyvtzE62EqV5KR3x

## Main results (TEST-256)

TEST-256 is 256 fresh maps, seeds 400000–400255, checked to be disjoint from all training data
(`result_analysis/check_test_overlap.py`). Every model plays the same maps with the same sampling seeds.
"vs SFT" counts the maps that only this model won / only SFT won, with an exact McNemar test.
Table produced by `result_analysis/standard_eval.py`.

| Model | Games | Win [95% CI] | vs SFT |
|---|---|---|---|
| Rule bot "kite" (hand-written) | 256 | 60.2% [53.9, 66.0] | 67/37, p = 0.004 |
| **Offline RL (AWR) with per-unit damage credit** | 512 | **56.2%** [52.0, 60.4] | 122/83, **p = 0.008** |
| Gemma 4 31B teacher | 256 | 56.2% [50.0, 62.1] | 74/54, p = 0.09 |
| Online RL: MAPPO | 512 | 50.8% [46.3, 55.5] | 111/100, p = 0.49 |
| SFT on teacher games (reference) | 512 | 48.6% [44.1, 53.3] | — |
| Untrained E4B / without history | 512 | 23.4% / 13.3% | |
| Always-stop, random | 256 | 0% | |

- Offline AWR with a *last-hit* credit reached 61.7% in its first training run, but only 52.0% in a replicate with a new training seed.
- Training-seed variance is large, so single-run gains should not be trusted.
- The progress-report gain of MAPPO over SFT (60.9% vs 53.1% on 64 maps) did not hold on TEST-256.
  The same checkpoint scored 57.8% and 43.8% on the same 64 maps with two sampling seeds.

## Scripts behind the final report

`scripts/` keeps only the scripts that produced the final results (Slurm cluster, one GPU per job):

| Step | Script |
|---|---|
| 31B teacher self-improvement series (writes and revises its own guide after every game) | `evolve31_long_games.sh`, `curve75.sh`, `series31_more.sh` |
| Select teacher games and build the distillation data | `selfimprove_build.py` |
| Initial AWR (4B) and its TEST-256 evaluation | `campaign_dispatch.sh`, `campaign_chunk.sh`, `awr_sf_test.sh`, `awr_last5.sh`, `awr_last5_s1.sh` |
| Guide-free E4B (action imitation) and MAPPO refinement, TEST-256 | `selfimprove_pipeline.sh`, `final_round.sh`, `complement_tests.sh` |
| Self-planning E4B: teacher guides rewritten as per-game plans, training, TEST-256 | `rewrite_plans.py`, `si_plan2_base.sh` |
| Demo video (four squads, same map) and roles figure | `demo4_play.sh`, `render_demo4.sh`, `compose_demo4_yt.py`, `build_roles_figure.py`, `render_replay*.py`, `dump_replay_units.py` |
| Cluster helpers (game server, training, MAPPO jobs, storage) | `cluster_*.sh`, `to_scratch.sh`, `episodes_to_play.py`, `campaign_final.sh` |

All TEST-256 runs use maps 400000-400255, which never appear in training data (`result_analysis/check_test_overlap.py`).
Report statistics: `result_analysis/selfimprove_stats.py`, `result_analysis/standard_eval.py`.

## Layout

```
smac_llm/text_env.py       per-unit text observation, legal-action menu, reply parsing (illegal -> stop)
smac_llm/game.py           game wrapper: team channel, 5-step history, shaped / proxy rewards,
                           message injection (--inject-p), memory block (--memory-file)
smac_llm/env_server.py     HTTP server running N SC2 games on CPUs (text in, text out)
smac_llm/train.py          --mode bc: SFT / offline RL (AWR) on teacher games
                           (--awr-baseline, --awr-credit, --awr-proxy); --mode eval
smac_llm/mappo.py          online MAPPO / GRPO with a shared LoRA actor and a KL anchor to SFT;
                           --iters 0 --eval-first = evaluation only
smac_llm/memory_build.py   memory experience phase: game records + model-written team / role notes
smac_llm/play.py           play logged games with an API model or a rule bot (team A)
result_analysis/standard_eval.py      the one evaluation script (win CI, paired tests, behaviour, proxy scores)
result_analysis/check_test_overlap.py test maps vs training data
result_analysis/reward_hacking/       reward audit and online Goodhart curve
scripts/campaign_dispatch.sh, campaign_chunk.sh   GPU scheduler used for all final experiments (Slurm)
docs/experiment_protocol.md, docs/study_design.md design, metrics and experiment registry
```

## Setup

```bash
# StarCraft II 4.10 (Linux, headless) + SMAC maps in external/sc2/StarCraftII
export SC2PATH=$PWD/external/sc2/StarCraftII
uv venv .venv-smac --python 3.10 && uv pip install --python .venv-smac/bin/python -e external/smacv2 openai requests numpy
uv venv .venv-train --python 3.12 && uv pip install --python .venv-train/bin/python torch transformers peft accelerate requests
echo "OPENROUTER_API_KEY=..." > .env && chmod 600 .env   # only needed for teacher / API models
openssl rand -hex 16 > data/env_token                    # shared secret between env server and trainer
```

## Run

All commands are run from the repository root. The GPU commands need one GPU (we used an L40S, 48 GB).

**1. Game server (CPU).** It runs 8 games in parallel; the trainer and evaluator talk to it over HTTP.

```bash
SC2PATH=$PWD/external/sc2/StarCraftII .venv-smac/bin/python -m smac_llm.env_server \
  --n-envs 8 --port 9390 --token-file data/env_token \
  --opponent builtin --brief unified --channel struct --reward shaped2 --global-state
```

**2. Teacher games (API, CPU).** Gemma 4 31B plays as team A, 8 games:

```bash
.venv-smac/bin/python -m smac_llm.play --episodes 8 --scenario-start 400000 --out runs/teacher/s0.jsonl \
  --a "llm:https://openrouter.ai/api/v1:google/gemma-4-31b-it" --opponent builtin \
  --brief unified --channel struct --api-key-env OPENROUTER_API_KEY --temperature 0.7
```

**3. SFT and offline RL (GPU), on the teacher games.**

```bash
COMMON="--mode bc --data runs/e1u_31b_struct runs/d31b_c2 --weighting awr --awr-beta 1.0 --min-weight 0.3 \
  --teacher-reward v2 --epochs 1 --batch 1 --grad-accum 8 --lr 1e-4 --lora-r 16 --max-new-tokens 24 \
  --env-url http://<cpu-node>:9390 --env-token-file data/env_token"
.venv-train/bin/python -m smac_llm.train $COMMON --out runs/sft                                   # SFT
.venv-train/bin/python -m smac_llm.train $COMMON --out runs/awr_unit \
  --awr-baseline state --awr-credit unit --awr-dmg-coef 3                                          # main approach
.venv-train/bin/python -m smac_llm.train $COMMON --out runs/awr_hack_survival \
  --awr-baseline state --awr-proxy survival                    # reward hacking: survival | lasthit | message | length
```

**4. Online RL (GPU), MAPPO from SFT.**

```bash
.venv-train/bin/python -m smac_llm.mappo --algo mappo --adapter runs/sft/adapter --out runs/mappo \
  --env-url http://<cpu-node>:9390 --env-token-file data/env_token \
  --iters 16 --episodes-per-iter 16 --max-decisions 1024 --ppo-epochs 1 --lr 1e-5 --kl 0.02 --save-every 4
```

**5. Standard evaluation (GPU).** 256 TEST maps, sampling seed 0:

```bash
.venv-train/bin/python -m smac_llm.mappo --algo mappo --adapter runs/awr_unit/adapter \
  --out runs/campaign/task_out/task_T_awr_unit_s0 --iters 0 --eval-first \
  --eval-episodes 256 --eval-scenarios 400000 --seed 0 --save-episodes \
  --env-url http://<cpu-node>:9390 --env-token-file data/env_token
```

Variants of step 5:
- Omit `--adapter` to evaluate the untrained model.
- Start the game server with `--inject-p 0.5` for the manipulation test.
- Start it with `--memory-file runs/mem_awr/memory_frozen.json --memory-level team_role` for memory.

**6. Memory experience phase (GPU).** 64 games; the model writes its own team and role notes:

```bash
.venv-train/bin/python -m smac_llm.memory_build --adapter runs/awr_unit/adapter --out runs/mem_awr \
  --games 64 --start 100128 --env-url http://<cpu-node>:9390 --env-token-file data/env_token
# game server for this step: add --memory-file runs/mem_awr/memory.json --memory-level team_role
```

**7. Results tables (CPU).**

```bash
.venv-train/bin/python result_analysis/standard_eval.py --set test256 --ref sft   # -> result_analysis/standard/
python3 result_analysis/check_test_overlap.py
python3 result_analysis/reward_hacking/reward_audit.py
```

**On a Slurm cluster.** `scripts/campaign_dispatch.sh` assigns queued work to held GPU jobs:
- the work queue is `runs/campaign/arms.conf`;
- the work types are defined in `scripts/campaign_chunk.sh`;
- each chunk starts its own game server on the GPU node.

Closed models (GPT-5.6 Luna, Gemini 3.5 Flash-Lite) were used only as evaluated players, never as training data.
