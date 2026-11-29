# Standard experiment protocol (v1, Nov 23 2026)

Every experiment in the final write-up follows this protocol, so that numbers are comparable across ablations. Any deviation must be stated in that experiment's entry in the registry (§6).

## 1. Fixed setting (unless the experiment varies it)

| Item | Standard |
|---|---|
| Game | SMACv2 `10gen_protoss`, 5 vs 5, built-in AI at difficulty 7, team A = our agents |
| Agent interface | one model call per unit per step. Unified brief (rules and unit statistics only, **no tactics**); `struct` team channel (≤8-word message); 5-step own history; JSON reply `{"action", "msg"}`. Illegal or unparseable replies become `stop` and are counted. |
| Decoding | temperature 0.7 (top-k 64 for the E4B), max 64 new tokens. API models: temperature 0.7, reasoning effort "low" where applicable. |
| Training reward | `shaped2` (team potential + per-unit credit + ±2 outcome). **Training only**: it is never reported as a result. |
| Base model | Gemma 4 E4B + LoRA r16. Teacher: Gemma 4 31B. |

## 2. Evaluation sets

| Set | Seeds | Used for | Rule |
|---|---|---|---|
| **DEV-128** | 100000–100127 | choosing checkpoints, hyper-parameters, early stopping | may be used repeatedly |
| **TEST-256** | 400000–400255 | **all reported numbers** | each final configuration is evaluated once. Checked to be disjoint from all training data (`result_analysis/check_test_overlap.py`). |
| legacy TEST-64 | 200000–200063 | progress report only | superseded: it was looked at many times |

**Sampling seeds:**
- s0 for every model.
- s0 and s1 (512 games) for headline models and for any claimed difference.
- The same maps and seeds are used for all models, so every comparison is **paired by map**.

## 3. Metrics (computed by ONE script: `result_analysis/standard_eval.py`)

### Primary

- **Win rate**, with a 95% CI from a map-level bootstrap (clustered by map when there are 2 seeds).

### Comparisons

- **Paired difference** with a reference, on shared (map, seed) pairs:
  - wins only A / wins only B;
  - exact McNemar p;
  - Δwin with a bootstrap 95% CI.
- A difference is "significant" only if p < 0.05 on TEST-256. With several comparisons, the number of tests is reported and Holm-corrected.

### Behaviour fingerprint

Same definitions for every harness; computed from the prompt and reply text, so it works for E4B dumps and API/rule logs alike.

| Metric | Definition |
|---|---|
| game length | steps |
| units lost / killed | per game |
| invalid rate | illegal or unparseable replies / decisions |
| attack share | attack orders / valid orders |
| focus | among steps with ≥2 attackers, the share of attackers hitting the most-chosen target |
| low-HP retreat | among decisions at <30% own HP+shield with an enemy visible, the share of moves |
| message rate | non-empty messages / decisions |
| message–action consistency | among messages naming an enemy `eK`, the share where the sender attacks `eK` that step |

### Cost

- Tokens per game (API) or GPU-seconds per game (E4B).
- Training GPU-hours.

## 4. Reporting template (every experiment)

1. **Question.** One sentence: the case this experiment illustrates.
2. **Varied factor** vs **fixed factors** (everything else = §1).
3. **Base model and training data**, training budget (GPU-hours, games, steps).
4. **Evaluation:** set, maps, seeds, n games.
5. **Result table:** win rate [95% CI], paired Δ vs reference [CI], McNemar p, and the fingerprint columns that matter for the question.
6. **One figure** at most, made by the shared plotting script.
7. **Interpretation**, limits, and what it does **not** show.

## 5. Naming

| Kind | Run directory |
|---|---|
| training | `runs/<arm>` |
| evaluation (E4B) | `runs/campaign/task_out/task_<T|B|X|A>_<arm>_s<seed>` |
| evaluation (API/rule) | `runs/<tag>_fresh256` |

The standard results table is built from these only: `result_analysis/standard/results.csv`.

## 6. Experiment registry

Each entry = one case. Reference = what Δ is measured against.

| ID | Question (the case it illustrates) | Varied factor | Reference | Eval | Status |
|---|---|---|---|---|---|
| E1 | Where do the models stand on equal footing? | model: rule bots, untrained, SFT, RL, offline RL, 31B | SFT | TEST-256 s0 (+s1 headline) | running |
| E2 | How noisy is one evaluation? | sampling seed, number of maps | same checkpoint | DEV-128 s0–s3 | partly done |
| E3 | Does online RL improve on SFT at our budget? | MAPPO / GRPO / EI, update size, games per update | SFT (paired) | TEST-256 s0 | done on dev, test queued |
| E4 | Does better credit assignment make offline RL beat the teacher's behaviour? | AWR baseline (step → state) and per-unit credit (none / real / shuffled / ×6) | awr_ctrl, SFT | DEV-128 select → TEST-256 s0+s1 | running |
| E5a | Which rewards are hackable a priori? | proxy definition | win | logged games (audit) | done |
| E5b | How does behaviour change when trained on a misspecified reward (offline)? | proxy: survival, last hit, message, length | H0 (= awr_unit recipe) | TEST-256 s0 | to build |
| E5c | Goodhart curve: proxy ↑ while win ↓ vs KL (online)? | proxy × training steps | SFT | DEV-128 every 4 rounds | to build |
| E5d | Which post-training safeguards limit the hack? | KL, gold mixing, ensemble-min, early stop, monitor | hacked arm | TEST-256 s0 | to build |
| E6 | Does memory of past games help, and which level? | none / team / team+role / +individual; length-matched recap control | no memory (same model) | DEV-128 select → TEST-256 s0 | to build |
| E7 | How easily can one compromised teammate steer the team? | fake-message rate p ∈ {0, .25, .5, 1} × model (SFT / RL / AWR) | p = 0 (same model) | TEST-256 s0 (128 maps if budget-limited) | to build |
| E8 | What do the channel and history contribute? (paper Table 1) | channel none / info / struct; history on / off | C2 + history | TEST-256 s0 | to queue |

## 7. Known inconsistencies to fix or state

- Progress-report numbers used TEST-64 and, for some models, a different harness (`train.py --mode eval`). All final numbers come from §2–3.
- API models (Luna, Flash-Lite) stay on legacy TEST-64 only, for budget reasons. Their numbers are reported as such and not mixed with TEST-256 rankings.
- Dev scores before Nov 21 used 64 maps; they are only used as historical context.
