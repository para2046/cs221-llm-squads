**Prioritize MAPPO with better action credit and one larger-batch comparison.** Use the campaign through Nov 26 to choose the continuation, then spend the remaining compute on that branch. This is my best bet for improving E4B in ten days. Beating 70.3% is a stretch goal. On the 64 known test maps, the teacher won 45 games and MAPPO won 39.

The tool host did not respond, so I could not inspect the repo, saved trajectories, or CS329Z harness. The recommendations use your brief, and I have no measured action-pattern differences to report. I ran no jobs and accessed no files.

## 0. RL algorithm and compute

At the reported rate, one round costs **1.25 L40S GPU-hours per occupied GPU**. My estimates treat 75 minutes as one GPU’s cost for the entire 16-game round. If multiple GPUs are occupied for that time, multiply by their count. Ten days on 2–4 continuously available GPUs gives 480–960 GPU-hours before queues and downtime. Subtract the existing campaign and reserve the final evaluation first.

| Priority | What to run | Incremental GPU-hours and risk |
|---|---|---|
| 1 | From the same MAPPO checkpoint, compare the current setup, 32 games per update, and original batch size with one decision-level advantage and separately logged action and message objectives. Match rollout games across arms and reuse dev seeds. | **30–45** for 8–12 round-equivalents per arm. Larger batches give fewer updates at fixed game count. Decision-level weighting may increase variance. |
| 2 | Continue the best dev branch. Track action-token and message-token KL, ratio tails, entropy, advantage scale, and critic explained variance. Evaluate on a fixed dev panel and confirm the finalist on fresh dev seeds. | **75–150** for 60–120 round-equivalents, plus dev evaluations. Selection noise and plateaus are the main risks. |
| 3 | Compare won-game BC with conservative AWR on existing MAPPO rollouts. Mix in SFT data and retain losing trajectories for AWR’s advantage estimates. Split by seed. | **Budget 8–20** for training and dev. Won-game filtering can reward passengers and easy compositions. AWR inherits critic error. |

Start the credit ablation by giving each unit-turn comparable weight in the policy loss, so longer messages cannot dominate through token count. Keep legal-action handling unchanged and log action/message credit separately. If the action-side ratios barely move, inspect learning rate, KL pressure, and advantage scale before raising the upper clip. **Clip fraction below 1% alone gives little reason to try clip-higher.** Dynamic sampling is worth measuring only if GRPO groups frequently have identical rewards. Log discarded groups and their cost, since filtering can favor particular maps. Compare DAPO-style token normalization against decision normalization, and skip overlong shaping unless truncation is frequent. I would defer IQL/ILQL, population training, and self-play. They add implementation or opponent-selection work while the target remains the fixed built-in AI.

## 1. Tool use and agency

The policy already learns **state-conditioned tool selection**. The legal-action menu supplies the callable options and JSON dispatches the choice. History and messages make it a decentralized agent. The current setup tests little about deciding what information to fetch or when to delegate.

Prototype `attack(target_id)` and `move(direction)` as typed wrappers over the same actions. That is mostly an interface change. For an agency experiment, give each unit **one optional `get_unit_info(id)` query before acting**, returning only already-observable facts. Compare against putting the same facts directly in context. Cap extra calls and measure win rate, validity, and latency. **Budget 5–10 GPU-hours** for a 32-game paired dev pilot at comparable throughput. Extra calls may add latency without improving decisions. Defer free-form reasoning and a team-planner tool. A shared planner would also change the execution and information assumptions of the decentralized baseline.

## 2. Cross-game memory

Store structured episodes with composition, observable state changes, actions, messages, and outcome. After each dev episode, ask the model to write up to three short lessons, each with an applicability condition and supporting turn IDs. Keep evidence and provenance in storage, retrieve two relevant lessons using only observable composition and recent events, and cap the injected text at roughly 150 tokens. Preserve contradictory lessons in storage and let repeated dev evidence determine which ones are retrieved. All tactical wording comes from the model.

Compare no memory, an equal-token factual recap, and retrieved lessons on fresh dev seeds. Use same-seed retries for diagnosis and report them separately. Freeze the memory bank and retriever before held-out evaluation. If the pilot helps, use the same retrieval path in RL rollouts and evaluation. Log the exact memory context with each rollout so old-policy and reference log probabilities can be computed under the same conditioning. **Budget 8–15 GPU-hours** for reflection and the pilot, then **20–40** for a matched RL follow-up. Main risks are spurious lessons, prompt shift, and seed leakage.

## 3. Why the closed models lose

The supplied scores imply 45/64 teacher wins, 41/64 Luna wins, and 34/64 Flash-Lite wins. The margins alone establish neither the mechanisms nor how many seeds the models disagree on.

Run one read-only Python pass over the three saved log sets. Join by seed and stratify by unit type and ally/enemy composition. Report:

- Attack share per live unit-turn, and attack share when a target is legal. Measure focus fire as the fraction of attack pairs on the same target per step.
- Retreats as distance-increasing moves under threat, split by health. In loss trajectories, align metrics to the first allied death and the first sustained numerical deficit.
- Nonempty message rate, target mentions and next-turn teammate response when the referenced action is legal. Separate malformed JSON, illegal outputs, and fallback actions where logs permit.
- Paired seed-level differences with bootstrap intervals. Inspect teacher-win/closed-loss seeds and the reverse to look for alternative explanations.

**Cost is 0 GPU-hours.** Focus fire and premature retreat are hypotheses. Legal-action availability, survivor bias, and missing raw replies can distort comparisons.

## 4. Private incentives

Randomize one focal unit, balancing unit types and seeds. Give only that unit a private survival objective, with a neutral sham objective in control runs. Start with a frozen-policy comparison, then compare matched team-reward RL arms with and without a focal survival bonus. Hold team reward and teammate observations fixed. Add a kill bonus only if the survival experiment finishes.

Measure conditional attack participation, ally damage exposure, survival, and paired team win rate. Label observable message–action contradictions and whether teammates respond. Claims about intent require stronger evidence than contradictions. **Budget 5–10 GPU-hours** for frozen evaluation and **25–40** for a small RL comparison. Survival can reflect good positioning, so compare behavior under similar threat and legal options. Keep this below the main performance workstream.

## 5. Evaluation beyond wins

Adapt the described harness pattern into fixed scenario slices, deterministic trajectory checks, blinded judge samples, and replayable run records. Check action legality, message length, fallback frequency, and behavior under message dropout and menu permutation. Have a judge rate message grounding and actionability using only sender-visible evidence. Calibrate on a small human-labeled dev sample. Report paired win-rate deltas, tokens and calls per game, p50/p95 decision latency, and GPU-hours per win. **Budget 0 GPU-hours** for stored-log checks and **5–15** for robustness rollouts. Judge agreement and perturbations that change task difficulty are the main risks.

## Ranked ten-day plan

| Date | Highest-priority work |
|---|---|
| Nov 20 | Audit campaign metrics and estimate remaining capacity. Run saved-log analysis. |
| Nov 21 | Fix the dev panels, evaluation checks, and checkpoint-selection rule. |
| Nov 22 | Start the matched MAPPO ablations if GPUs are free. |
| Nov 23 | Run offline BC/AWR and audit critic and action/message diagnostics. |
| Nov 24 | Finish the first matched-budget comparison. |
| Nov 25 | Pilot factual recap versus model-written memory if capacity remains. |
| Nov 26 | Read campaign results and choose one MAPPO continuation on dev. |
| Nov 27 | Continue training and run robustness slices. |
| Nov 28 | Continue training. Run the frozen private-incentive pilot only with spare capacity. |
| Nov 29 | Confirm on fresh dev seeds and lock the checkpoint and evaluation config. |
| Nov 30 | Evaluate once on a fresh locked 64-map test set. Score the teacher on those same seeds if feasible, since 70.3% comes from the earlier set. |

**Three disagreements.** Sixteen games per update is too narrow a basis for judging an algorithm before a matched larger-batch comparison. Token-level diagnostics alone can obscure whether the executable action is learning. Finally, the published 64-map ordering is a weak basis for declaring a student–teacher reversal. I would require a paired comparison on the fresh held-out set and report its uncertainty.