# Handoff: per-agent behavior analysis for the final study

This continues the progress-report behavior analysis: action-by-situation, message taxonomy, say–do and JSD, done then on 64 maps in `result_analysis/logs/new_*`. **Do not reuse those old trajectories.** Use only the final-study logs in `result_analysis/logs/final_study/`; their layout and format are in its README. The paper is `report_final/main.tex`.

## Setting
- SMACv2 protoss 5v5 against the built-in AI at difficulty 7.
- Each of the 5 units is a separate LLM call (an "agent", a0–a4). Each sees its own observation, the team reports, a formation line, and teammates' messages.
- The tools protocol adds the `regroup` and `retreat` actions and the formation line.

## Models to compare (TEST-256, the same 256 maps and sampling seeds)
1. `awr_sf`: stage-1 AWR (54.7%).
2. `si_beta05`: distilled from the self-improving 31B with the guide removed (68.4%).
3. `mappo_si`: `si_beta05` plus 2 MAPPO rounds (71.1%).
4. `si_plan2_base`: from the base 4B; writes its own plan at step 0 (`plan_guide` in the summary) and plays with it (69.1%).
5. Teacher reference: `teacher31b/curve31_raw` etc. These use different maps, so they are not paired.

## Metrics from the progress report (Table "attribution"), to recompute on the new logs
**Individual action**
- Out of range: approach % and invalid %.
- Target switch as % of attacks.
- Low HP: attack weakest %.
- Situation-conditioned action JSD (bits) between models.

**Coordination-related**
- Focus: all attackers on the same target %.
- Messages naming a target as % of decisions.
- Finish-off calls %.
- Say–do as % of named-target messages.
- Message JSD.

The progress report found that SFT changed individual actions a lot, while MAPPO mainly changed messaging (action JSD 0.002). Check whether the same holds for the comparisons `awr_sf` → `si_beta05` and `si_beta05` → `mappo_si`.

## Suggested questions
1. **Action-by-situation per model, as before, plus the tool actions.**
   - Where `regroup` and `retreat` are used: by spread (the formation line gives `spread X`), by distance to the centre, by unit type, before and after first contact.
   - The report already states: regroup in 18.9% of decisions when spread > 4 (`si_beta05`) vs 2.6% (`awr_sf`); a scattered team gathers before contact in 49 of 121 games vs 24 of 120. Please re-derive these independently.
2. **Per-agent and per-unit-type differences.**
   - Zealot vs stalker vs colossus action distributions.
   - Does one unit type drive the gain? Look for example at focus-fire consistency and the first-attack step.
3. **Messages.** Re-run the old taxonomy: silence, named target, finish-off, regroup, retreat, kiting, backup. Also measure say–do across the 4 models.
4. **Plan vs behavior (`si_plan2_base`).**
   - Classify each `plan_guide`: mentions regroup, focus fire, priority target, conditions such as "if spread > X".
   - Then test whether the units' actions in that game follow the plan, and whether following it predicts winning.
   - Pair by map with `si_beta05`, which has no plan.
5. **Where the gains come from.** Use the paired maps with discordant outcomes. Compare `si_beta05` won while `awr_sf` lost against the reverse, by start spread, lineup and game length.

## Caveats (same as last time)
- Resample whole maps, not decisions.
- Report per-game averages next to pooled decision rates.
- Keyword message labels are heuristic; audit a sample by hand.
- Correlation between plan or message and outcome is not causal. A causal claim needs an intervention, such as removing or shuffling the plan or dropping messages.
- **Our analysis is for the report only. It must never be written into the models' prompts or training data.**
