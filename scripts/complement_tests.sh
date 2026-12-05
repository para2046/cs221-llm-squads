#!/usr/bin/env bash
# Dec 3 19:10: CPU job 2056710 expired, so TEST-256 workers 4-7 (maps 400128-400255) never ran for tests launched after it.
# Run them on the model's own GPU job with the IDENTICAL arguments and seeds (seed 1000i+7, maps 400000+32i).
cd ~/cs221/project; KEY=$(cat /home/users/para2046/projects/202610/multiagent/data/llm_api_key); export VLLM_KEY=$KEY
run4() {  # tag lora host port job extra_env
  local T=$1 P=""
  for i in 4 5 6 7; do
    srun --jobid=$5 --overlap --ntasks=1 --cpus-per-task=1 env SMAC_SKILLS=1 SMAC_FORMATION=1 $6 SC2PATH=$PWD/external/sc2/StarCraftII \
      .venv-smac/bin/python -m smac_llm.play --episodes 32 --seed $((1000*i+7)) --scenario-start $((400000+32*i)) \
      --out runs/$T/s$((400000+32*i)).jsonl --a "llm:http://$3:$4/v1:$2" --api-key-env VLLM_KEY \
      --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$((400000+32*i)).log 2>&1 & P="$P $!"
  done; wait $P; echo "$(date +%H:%M) $T complement done"
}
waitlive() {  # tag : wait until the test's worker 0 has started writing games
  until [ -s runs/$1/s400000.jsonl ]; do sleep 60; done
}
run4 mappo_si_test mappo_si oat-01 8231 2039270 "" &
( waitlive si_plan_test; run4 si_plan_test si_plan oat-06 8234 2042777 SMAC_PLAN_START=1 ) &
( waitlive si_beta05_s1_test; run4 si_beta05_s1_test si_beta05_s1 oat-03 8232 2042488 "" ) &
( waitlive si_beta05_s2_test; run4 si_beta05_s2_test si_beta05_s2 oat-06 8233 2042576 "" ) &
wait; echo "$(date +%H:%M) all complements done"
