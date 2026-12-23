#!/usr/bin/env bash
# Run from the Edmond HHC project. Cache creation uses CPU only.
set -euo pipefail
cd "$(dirname "$0")/.."
arm=${1:?original, random, or repaired}
phase=${2:?cache or train}
cache="output/revision_20261223/cache_$arm"
contract=hybrid_historical_original_plus_deterministic_augmented_v1
case "$arm" in
  original) contract=historical_mmm_exact ;;
  random) overlay=output/revision_20261223/ssp62_random ;;
  repaired) overlay=dataset/interx_shape_ssp62_physical_full6238_reviewfiltered_20260930 ;;
  *) exit 2 ;;
esac
extra=()
if [[ "$arm" != original ]]; then
  extra+=(--train-asset-root "$overlay" --augmentation-manifest "$overlay/materialization_manifest.json"
          --train-split-file "$overlay/splits/train.txt" --all-split-file "$overlay/splits/all.txt"
          --train-motion-file "$overlay/motions/train.h5" --all-motion-file "$overlay/motions/all.h5"
          --stats-dir "$overlay" --stats-prefix Interx)
fi
case "$phase" in
  cache) export CUDA_VISIBLE_DEVICES=""
         extra+=(--cache-only --device cpu --wandb-mode disabled) ;;
  train) : "${CUDA_VISIBLE_DEVICES:?select the authorized Edmond GPU}"
         extra+=(--device cuda:0 --wandb-mode online --diagnostic-stop-iter 50000 --save-all-validation-checkpoints) ;;
  *) exit 2 ;;
esac
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec /home/wenning/miniconda3/envs/New_MMM/bin/python -u train/train_t2i_trans.py \
  --exp-name "ssp62_${arm}_${phase}_seed114514_20261223" \
  --vq-checkpoint checkpoints/vq_precleanup_raw12288/net_175000.pth \
  --cache-root "$cache" --codebook-dir "$cache/codebook" --token-cache-contract "$contract" \
  --historical-codebook-source /home/wenning/projects/MMM/checkpoints/vq/codebook \
  --historical-contact-source /home/wenning/projects/MMM/checkpoints/vq/contact_token_label \
  --nb-code 12288 --code-dim 256 --shape-condition-dim 8 --width 512 \
  --embed-dim-gpt 1024 --n-head-gpt 16 --num-layers 9 --num-local-layer 2 \
  --val-split-file dataset/interx/splits/val.txt --val-motion-file dataset/interx/motions/val.h5 \
  --batch-size 64 --total-iter 300000 --warm-up-iter 1000 --lr 0.0002 --weight-decay 0.000001 \
  --lr-scheduler 150000 --gamma 0.05 --no-contact --no-contact-conditioning --no-shape --no-paper-architecture \
  --training-mask-contract historical_pipeline_paper_kinematic_ratio --training-loss-contract historical_all_valid \
  --optimizer-contract historical_multistep --conditioning-contract historical_mmm_shape_dropout \
  --training-token-length-contract historical_38 --training-validation-contract paper_isolated_common \
  --pkeep 0.5 --sampler sample_intra_cas --temperature 0.5 --sampling-steps 50 --cfg-scale 3.5 \
  --contact-guidance-scale 1.0 --mm-num-samples 100 --validation-mm-repeats 11 --mm-num-repeats 30 \
  --seed 114514 "${extra[@]}"
