## 1. What transfers from the paper

| Paper idea | SMACv2 analogue |
|---|---|
| Partial credit | Your team HP and alive-count potential already rewards progress before the terminal outcome. Per-unit damage credit adds the more relevant ingredient for AWR: it distinguishes two units acting at the same time that otherwise inherit the same team return. The paper helps motivate denser feedback, but your experiment is primarily about **who gets credit**. |
| Frozen instrumenter | Use a fixed, versioned extractor over simulator state and actions. Prefer simulator-recorded damage attribution if available. Splitting HP and shield loss among units that ordered attacks is a proxy for contribution, even when every input is trustworthy. |
| Duration-aware gradients | Skip the paper’s execution-time correction. Your environment steps have equal duration. Variable numbers of decisions per game create a separate question about how you weight the training data. Wall-clock latency is irrelevant to that choice unless the collection pipeline selects games based on when they finish. |
| Improve-previous-solution prompts | The paper revises an editable script after observing its score. A new battle has a new state and requires coordinated decisions from five separate calls. The closest analogue is a matched retry with a compact record of the policy’s own prior actions and observed outcomes. That changes the policy input and evaluation protocol, and your existing five-step history already covers short-horizon feedback. I would defer it. |

## 2. What to reward early

Simulator-derived signals prevent fabricated milestone reports. They can still reward behavior that improves the proxy while hurting win rate. The paper’s milestones establish whether a script is becoming runnable. In a battle, the value of reaching a milestone often depends on how you got there.

- **Enemy HP and shield loss** is the strongest candidate. It measures progress toward eliminating the opponent and is already part of the team potential. Local attribution can improve the AWR weights. If the simulator exposes damage events, use them to check the current proxy for shots that were ordered but never landed, delayed hits, and shield regeneration masking damage. Keep the current split as a reproducible baseline.
- **Kills** are objective progress, but the team alive-count term already covers them. A last-hit bonus adds a tactical preference and can misassign credit. I would log kills and skip a separate bonus.
- **Survival and allied HP** are measurable and already represented at team level. Paying each unit for staying alive adds a preference that can penalize a sacrifice that wins the fight. Skip a per-step survival bonus.
- **Being targeted, absorbing damage, and first contact** are useful diagnostics. Rewarding them would encode preferences about who should tank or when to engage. Their value is too context-dependent to pay for directly.

Keep the team return, including the terminal ±2, and vary only the local term. Compare coefficients 0, 3, and 6 with the same baseline, epochs, and training data. Inspect how much the local term changes **effective AWR weights**, especially across wins and losses. A coefficient of 3 tells you little without the damage units, return-to-go accumulation, and AWR weight scaling. If the term dominates, test subtracting the live-team mean local credit before increasing its coefficient. That tests relative allocation while retaining the team return.

## 3. Who gets more weight in the dataset?

With a loss averaged over decision rows, a game with twice as many rows has twice the aggregate weight before AWR weighting. Long games often contribute more rows, and surviving units contribute more than units that die early. That is a real skew relative to giving each game or unit equal weight. It does not establish a bias in the policy gradient. A trajectory gradient can legitimately sum over all decisions, and a dead unit has no later action to train on.

For offline AWR, first tabulate **row counts and effective weight mass** by game length, outcome, and unit lifetime. Keep decision weighting as the baseline. If a small set of long games dominates, test giving each game equal aggregate base weight by weighting its rows by inverse row count, then applying the same AWR weights. I would avoid inverse-lifetime weighting as the default. It can give a few early actions from a quickly killed unit disproportionate influence.

## 4. Five days on three L40S

1. **(d) Replicate and isolate the current gain.** Highest expected information, low implementation risk. Evaluate the existing checkpoints against SFT and the no-credit AWR control on identical map–seed pairs. Run a matched coefficient-0 versus coefficient-3 training comparison, with a second training seed if feasible. Finish the teacher rescore and compare teacher and student on identical pairs only where the evaluation split permits it.
2. **(a) Refine offline credit.** Best prospect for a near-term win-rate gain, with modest implementation risk. Read out the coefficient-6 and two-epoch runs on dev, treating coefficient and epoch count as separate factors. If coefficient 3 replicates, spend the remaining training budget on one targeted change, preferably better damage attribution if the simulator exposes it.
3. **(b) Port the credit to MAPPO.** Lower expected gain and higher compute risk. Better credit could help, but it leaves the observed drift and rollout variance unresolved. Consider a small matched run only after the offline effect replicates.
4. **(c) Add previous-game memory.** Lowest expected gain within five days and highest evaluation complexity. It introduces a new input protocol before you have isolated the benefit of the existing training signal.

Select on dev and lock one recipe before the one-time test.

## 5. Cheap checks on 58.6%

The reported 75 versus 60 wins compares the damage-credit checkpoint with **SFT**. The credit-specific comparison is against otherwise identical AWR. The brief gives 68 wins for old AWR and 65 for the state-baseline variant, but the margins alone cannot establish which is the matched control or how many maps flipped in each direction.

- **Sampling variance.** Repeat evaluation with several shared sampling seeds. Report paired win-rate differences and intervals that account for repeated seeds on the same map. The observed 14-point swing across seeds makes this the first check.
- **Selection and recipe confounds.** Report which checkpoints and variants were inspected on dev. Match the baseline, data, epochs, and training seed for the coefficient-0 versus coefficient-3 comparison. A nominal paired \(p=0.036\) against SFT does not account for dev selection.
- **Attribution or alignment errors.** Audit a few logged transitions for action timing, target identity, shields, and dead-unit masking. As a cheap negative control, shuffle local credit among live teammates within each step. If shuffled credit performs similarly, the gain is weak evidence for correct unit-level attribution.