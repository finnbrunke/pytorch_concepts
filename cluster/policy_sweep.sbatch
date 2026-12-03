#!/usr/bin/env bash
# Sweep of example 15 (rules of any structure, learned with REINFORCE):
#
#     sbatch cluster/policy_sweep.sbatch                 # all 36 configurations
#     sbatch --array=0-17 cluster/policy_sweep.sbatch    # predator-prey only
#     WANDB=1 sbatch cluster/policy_sweep.sbatch         # also log to W&B
#
# Grid: dataset x pretraining targets {canonical, raw}
#       x rule size penalty {0, 0.01, 0.03} x 3 seeds.
# Each task writes $CMR_LOGS/<run>_<dataset>_policy_cmr/.../policy_report.json;
# summarize with: python cluster/collect.py "$CMR_LOGS"
#SBATCH --job-name=cmr-policy
#SBATCH --array=0-35
#SBATCH --time=08:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --output=cluster/logs/%x-%A_%a.out
set -euo pipefail
source cluster/env.sh

DATASETS=(predator_prey mit_bih)
TARGETS=(canonical raw)
SIZE_WEIGHTS=(0 0.01 0.03)
SEEDS=(0 1 2)

i=${SLURM_ARRAY_TASK_ID:-0}
seed=${SEEDS[i % 3]};               i=$((i / 3))
size_weight=${SIZE_WEIGHTS[i % 3]}; i=$((i / 3))
targets=${TARGETS[i % 2]};          i=$((i / 2))
dataset=${DATASETS[i % 2]}

args=(--dataset "$dataset" --size-weight "$size_weight" --seed "$seed"
      --log-dir "$CMR_LOGS" --data-root "$CMR_DATA" --no-download)
[[ $targets == raw ]] && args+=(--raw-targets)
if [[ $dataset == mit_bih ]]; then
    args+=(--epochs "${MIT_EPOCHS:-30}" --pos-weight)
else
    args+=(--epochs "${PP_EPOCHS:-60}")
fi
[[ ${WANDB:-0} == 1 ]] && args+=(--wandb --wandb-project "${WANDB_PROJECT:-cmr-ts}")

run="policy_${dataset}_${targets}_size${size_weight}_s${seed}"
echo "task ${SLURM_ARRAY_TASK_ID:-0}: $run"
python -m examples.high_level.15_cmr_ts_policy_rules --run-name "$run" "${args[@]}"
