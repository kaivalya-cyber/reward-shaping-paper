#!/usr/bin/env bash
#
# run_all_rk4.sh
# Runs ALL experiments for the Reward Shaping paper with RK4 integrator,
# serially (one at a time), wrapped in caffeinate so your Mac stays awake.
# Exits as soon as the final experiment finishes.
#
# Usage:
#   chmod +x run_all_rk4.sh
#   ./run_all_rk4.sh
#
# Skip sections by passing flags:
#   ./run_all_rk4.sh --skip-ppo
#   ./run_all_rk4.sh --skip-sac --skip-lqr
#

set -euo pipefail

cd "$(dirname "$0")"

REWARD_TYPES=(distance energy sparse shaped_sparse)
SEEDS=(0 1 2 3 4)
TOTAL_STEPS=500000
INTEGRATOR=rk4

SKIP_PPO=false
SKIP_INTEGRATOR=false
SKIP_LQR=false
SKIP_SAC=false
SKIP_PUSH=false

for arg in "$@"; do
    case "$arg" in
        --skip-ppo)         SKIP_PPO=true ;;
        --skip-integrator)  SKIP_INTEGRATOR=true ;;
        --skip-lqr)         SKIP_LQR=true ;;
        --skip-sac)         SKIP_SAC=true ;;
        --skip-push)        SKIP_PUSH=true ;;
        *) echo "Unknown flag: $arg"; exit 1 ;;
    esac
done

mkdir -p results checkpoints figures results/integrator_comparison

# ── Counters ──────────────────────────────────────────────────────────────
N_PPO=0;   [ "$SKIP_PPO" = true ]   || N_PPO=$((4 * 5))
N_COMP=0;  [ "$SKIP_INTEGRATOR" = true ] || N_COMP=10
N_LQR=0;   [ "$SKIP_LQR" = true ]   || N_LQR=5
N_SAC=0;   [ "$SKIP_SAC" = true ]   || N_SAC=$((4 * 5))
N_PUSH=0;  [ "$SKIP_PUSH" = true ]  || N_PUSH=$((4 * 5))
TOTAL=$(( N_PPO + N_COMP + N_LQR + N_SAC + N_PUSH ))

echo "============================================================"
echo "  Reward Shaping Paper — Full Experiment Suite (RK4)"
echo "  Total experiments: $TOTAL  |  Integrator: $INTEGRATOR"
echo "============================================================"
echo ""

RUN=0
run_cmd() {
    RUN=$((RUN + 1))
    echo "[$RUN/$TOTAL] $1"
    eval "$2"
}

# ═══════════════════════════════════════════════════════════════════════════
#  PHASE 1 — PPO Training (4 reward types × 5 seeds = 20 runs)
# ═══════════════════════════════════════════════════════════════════════════
if [ "$SKIP_PPO" = false ]; then
    echo "── Phase 1: PPO Training ($INTEGRATOR) ──────────────────"
    for rt in "${REWARD_TYPES[@]}"; do
        for s in "${SEEDS[@]}"; do
            run_cmd "PPO $rt seed=$s" \
                "python train.py --reward_type $rt --seed $s --integrator $INTEGRATOR --total_steps $TOTAL_STEPS"
        done
    done
    echo "PPO training complete."
    echo ""
fi

# ═══════════════════════════════════════════════════════════════════════════
#  PHASE 2 — Integrator Comparison (Euler vs RK4 on energy × 5 seeds = 10)
# ═══════════════════════════════════════════════════════════════════════════
if [ "$SKIP_INTEGRATOR" = false ]; then
    echo "── Phase 2: Integrator Comparison (Euler vs RK4) ─────────"
    for integrator in euler rk4; do
        for s in "${SEEDS[@]}"; do
            run_cmd "energy integrator=$integrator seed=$s" \
                "python train.py --reward_type energy --seed $s --integrator $integrator --total_steps $TOTAL_STEPS"
            # Move results so they don't clobber the main PPO results
            src_csv="results/energy_seed${s}.csv"
            dst_csv="results/integrator_comparison/energy_${integrator}_seed${s}.csv"
            [ -f "$src_csv" ] && mv "$src_csv" "$dst_csv"
            src_pt="checkpoints/energy_seed${s}.pt"
            dst_pt="checkpoints/energy_${integrator}_seed${s}.pt"
            [ -f "$src_pt" ] && mv "$src_pt" "$dst_pt"
        done
    done
    echo "Integrator comparison complete."
    echo ""
fi

# ═══════════════════════════════════════════════════════════════════════════
#  PHASE 3 — LQR Baseline (5 seeds)
# ═══════════════════════════════════════════════════════════════════════════
if [ "$SKIP_LQR" = false ]; then
    echo "── Phase 3: LQR Baseline ─────────────────────────────────"
    for s in "${SEEDS[@]}"; do
        run_cmd "LQR seed=$s" \
            "python -m baselines.lqr --seed $s"
    done
    echo "LQR baseline complete."
    echo ""
fi

# ═══════════════════════════════════════════════════════════════════════════
#  PHASE 4 — SAC Baseline (4 reward types × 5 seeds = 20 runs)
# ═══════════════════════════════════════════════════════════════════════════
if [ "$SKIP_SAC" = false ]; then
    echo "── Phase 4: SAC Baseline ─────────────────────────────────"
    for rt in "${REWARD_TYPES[@]}"; do
        for s in "${SEEDS[@]}"; do
            run_cmd "SAC $rt seed=$s" \
                "python -m baselines.sac --reward_type $rt --seed $s"
        done
    done
    echo "SAC baseline complete."
    echo ""
fi

# ═══════════════════════════════════════════════════════════════════════════
#  PHASE 5 — Push Tests (4 reward types × 5 seeds = 20 runs)
# ═══════════════════════════════════════════════════════════════════════════
if [ "$SKIP_PUSH" = false ]; then
    echo "── Phase 5: Push Robustness Tests ────────────────────────"
    for rt in "${REWARD_TYPES[@]}"; do
        for s in "${SEEDS[@]}"; do
            ckpt="checkpoints/${rt}_seed${s}.pt"
            if [ ! -f "$ckpt" ]; then
                echo "  WARNING: No checkpoint $ckpt — skipping push test for $rt seed=$s"
                continue
            fi
            run_cmd "Push $rt seed=$s" \
                "python -m metrics.stability --reward_type $rt --seed $s --checkpoint $ckpt"
        done
    done
    echo "Push tests complete."
    echo ""
fi

echo "============================================================"
echo "  ALL DONE — $TOTAL experiments completed successfully!"
echo "============================================================"
