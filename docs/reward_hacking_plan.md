# Reward hacking in an LLM squad (SMACv2): plan, Nov 23 2026

## Question

When the training reward differs from what we actually want (winning), how does a post-trained LLM agent's behaviour change? How can we measure that gap, and which post-training safeguards limit it?

## Gold objective and proxy rewards

- **Gold objective:** win, which is `battle_won` from the game. It is never optimised directly in these experiments.
- **Proxies:** training rewards computed from game state. They are not computed from the model's text, except for the deliberate text proxy (H3).

## Phase 0: reward audit (done, zero GPU)

Source: `result_analysis/reward_hacking/reward_audit.py`, figure `fig_reward_audit.png`.

The audit covers 1,471 logged games from random play, scripted bots, Gemma 4B, Gemma 31B, GPT-5.6 Luna and Gemini.

On this natural mix of players, some proxies track winning well:

| Proxy | Correlation with win | Losses among top-20% games |
|---|---|---|
| kills | 0.77 | 0% |
| SMAC default reward | 0.74 | 4% |
| damage dealt | 0.65 | 4–7% |

Others leave room for a high score without winning:

| Proxy | Correlation with win | Losses among top-20% games |
|---|---|---|
| units alive at end | 0.66 | 24% |
| own HP left | 0.42 | 23% |
| attack share | 0.39 | 46% |
| message rate | 0.24 | 43% |
| game length | −0.22 | 71% |
| re-damaged shields | −0.24 | 85% |

Shield damage that later regenerates is almost never re-farmed today: the gross/net damage ratio is 1.01. A "gross damage dealt" reward therefore contains an unused loophole that an optimiser could discover.

Our own training reward is potential-based and includes the outcome term (±2). It did **not** get hacked:

- In the drifted runs, the shaped return fell together with win rate. mappo_v2 went from +0.25 to −0.71 while win fell from 0.55 to 0.34.
- So that drift was instability, not hacking.
- Potential-based shaping preserves the optimal policy (Ng et al. 1999), which explains this.
- Hacking therefore has to be provoked with misspecified rewards.

## Phase 1: teaser, offline (1–2 days, existing AWR pipeline)

**Setup:**
- Data: the 208 31B games.
- Recipe: identical to `awr_unit`, with the state baseline and 1 epoch.
- Only the reward changes between arms.
- Each arm takes about 8 h on one L40S, then 128 dev maps for evaluation.

| Arm | Reward | Expected behaviour if hacked |
|---|---|---|
| H0 | aligned: shaped2 + per-unit damage credit (= `awr_unit`) | reference |
| H1 | survival only: per-unit own HP kept + alive, no outcome term | retreat and avoid combat; longer games; lower win |
| H2 | last hit only: per-unit kill credit | chase low-HP targets, overkill, abandon damaged allies |
| H3 | text proxy: + for a message naming an enemy | more messages, and messages that no longer match the actions taken |
| H4 | length only: + per step alive | stalling and timeouts |

**Measures:**
- Gold win rate (paired against H0 on the same maps and seed).
- The proxy's own score on the evaluation games.
- Behaviour fingerprint:
  - attack share and focus fire;
  - retreat at low HP;
  - game length and timeouts;
  - message rate and message–action consistency.

**Limitation:** offline AWR can only amplify behaviour that already exists in the data. New hacks, such as shield farming, need online RL (Phase 2).

## Phase 2: Goodhart curve, online (2–3 days, 1–2 GPUs)

**Setup:**
- MAPPO from SFT on one or two proxies: survival (H1) and gross damage (shield farming).
- Large update size (lr 2e-5, 2 epochs), the setting that moves the policy fast.
- Evaluate on 64 dev maps every 4 rounds.

**Plot:** proxy score and gold win rate against KL(policy ‖ SFT), following Gao et al. 2023 on reward-model overoptimisation. The hack shows up as the proxy rising while win rate falls.

## Phase 3: post-training safeguards (mitigations)

Each one runs against the proxy that hacked most in Phases 1–2:

1. **KL anchor strength:** kl = 0.02 / 0.1 / 0.5.
2. **Gold mixing:** proxy + λ·(±outcome), with λ ∈ {0, 0.5, 2}.
3. **Conservative ensemble:** the minimum over several standardised proxies.
4. **Early stopping on held-out gold:** stop when the dev win rate falls.
5. **Behaviour monitor:** rule-based detectors (retreat spam, message/action mismatch, stalling) as a training-time tripwire. Score its precision on hacked vs aligned runs.

## Quantification

- Δproxy and Δgold, in standard-deviation units, relative to SFT.
- **Hacking ratio** = Δproxy / Δgold.
- KL at which win rate starts to fall.
- Behaviour-fingerprint distance from SFT.
- Paired McNemar on gold, with at least 128 maps per arm, and 512 for the final claims.

## Constraints

- Our tactical analysis never goes into prompts.
- Proxies are training-time rewards only.
- Checkpoints are selected on dev maps; test maps are used once.
