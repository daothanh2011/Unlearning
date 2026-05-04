#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./run_gmoe_configs.sh [GPU_ID] [DATA_DIR] [OUTPUT_ROOT]
#
# Example:
#   ./run_gmoe_configs.sh 1 ./domainbed/data ./runs_gmoe

GPU_ID="${1:-0}"
DATA_DIR="${2:-/home/pnu_r/AMC/MoE/Generalizable-Mixture-of-Experts/domainbed/data}"
OUTPUT_ROOT="${3:-./runs_gmoe}"

PYTHON_BIN="${PYTHON_BIN:-python3.9}"
BATCH_SIZE="${BATCH_SIZE:-32}"
USE_WANDB="${USE_WANDB:-1}"         # set USE_WANDB=1 to enable W&B args
WANDB_PROJECT="${WANDB_PROJECT:-gmoe-officehome}"
WANDB_ENTITY="${WANDB_ENTITY:-daothanh1-wandb}"
RUN_FILTER="${RUN_FILTER:-}"     # optional substring filter for run names

mkdir -p "${OUTPUT_ROOT}"


run_train() {
  local run_name="$1"
  local hparams_json="$2"
  local steps="${3:-30000}"
  local out_dir="${OUTPUT_ROOT}/${run_name}"

  if [[ -n "${RUN_FILTER}" && "${run_name}" != *"${RUN_FILTER}"* ]]; then
    echo "Skipping: ${run_name} (RUN_FILTER=${RUN_FILTER})"
    return
  fi

  echo "=============================================="
  echo "Running: ${run_name}"
  echo "Output : ${out_dir}"
  echo "GPU    : ${GPU_ID}"
  echo "=============================================="

  local wandb_args=()
  if [[ "${USE_WANDB}" == "1" ]]; then
    wandb_args=(
      --wandb
      --wandb_project "${WANDB_PROJECT}"
      --wandb_entity "${WANDB_ENTITY}"
      --wandb_run_name "${run_name}"
    )
  fi

  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -m domainbed.scripts.train \
    --steps "${steps}" \
    --data_dir="${DATA_DIR}" \
    --algorithm GMOE \
    --dataset OfficeHome \
    --batch_size "${BATCH_SIZE}" \
    --test_envs 2 \
    --output_dir "${out_dir}" \
    "${wandb_args[@]}" \
    --hparams "${hparams_json}"
}

# # 1) Tiny student + KD from DeiT-small init, top-k=1 (stable baseline)
# run_train "tiny12_kd_topk1" '{
#   "student_arch":"deit_tiny_patch16_224",
#   "student_num_experts":12,
#   "student_moe_mlp_ratio":2.5,
#   "student_structured_prune_ratio":0.0,
#   "router":"cosine_top",
#   "router_top_k":1,
#   "use_kd":true,
#   "kd_alpha":0.5,
#   "kd_temperature":3.0,
#   "teacher_arch":"deit_small_patch16_224",
#   "teacher_num_experts":12,
#   "teacher_moe_mlp_ratio":4.0,
#   "teacher_ckpt_path":""
# }'

# # 2) Tiny student, no KD, top-k=1
# run_train "tiny12_nokd_topk1" '{
#   "student_arch":"deit_tiny_patch16_224",
#   "student_num_experts":12,
#   "student_moe_mlp_ratio":2.5,
#   "student_structured_prune_ratio":0.0,
#   "router":"cosine_top",
#   "router_top_k":1,
#   "use_kd":false
# }'

# # 3) Small student + expert-width structured pruning (true param reduction)
# run_train "small12_prune40_expertwidth_topk1" '{
#   "student_arch":"deit_small_patch16_224",
#   "student_num_experts":12,
#   "student_moe_mlp_ratio":4.0,
#   "student_structured_prune_ratio":0.4,
#   "student_structured_prune_target":"expert_width",
#   "student_structured_shrink_backbone":false,
#   "router":"cosine_top",
#   "router_top_k":1,
#   "use_kd":true,
#   "kd_alpha":0.7,
#   "kd_temperature":3.0,
#   "teacher_arch":"deit_small_patch16_224",
#   "teacher_num_experts":12,
#   "teacher_moe_mlp_ratio":4.0,
#   "teacher_ckpt_path":""
# }'

# # 4) Tiny student, more experts, top-k=2 (ablation)
# run_train "tiny24_topk2_nokd" '{
#   "student_arch":"deit_tiny_patch16_224",
#   "student_num_experts":24,
#   "student_moe_mlp_ratio":2.0,
#   "student_structured_prune_ratio":0.1,
#   "student_structured_prune_target":"expert_width",
#   "router":"cosine_top",
#   "router_top_k":2,
#   "use_kd":false
# }'

# # 5) Deep experts (3 hidden layers), 6 experts, top-k=2, no KD
# #    student_mlp_ratio MUST stay at 4.0 to match pretrained DeiT-tiny FFN weights.
# #    Only expert-specific params (moe_mlp_ratio, expert_num_hidden_layers) differ.
# run_train "tiny6e_moe4_mlp4_hl3_nokd_topk2" '{
#   "student_arch":"deit_tiny_patch16_224",
#   "student_num_experts":6,
#   "student_mlp_ratio":4.0,
#   "student_moe_mlp_ratio":4.0,
#   "student_expert_num_hidden_layers":3,
#   "student_structured_prune_ratio":0.0,
#   "router":"cosine_top",
#   "router_top_k":2,
#   "use_kd":false
# }'

# # 6) DeiT-small backbone pruned 20%, 6 experts, 3 hidden layers, top-k=2
# #    CRITICAL: student_mlp_ratio MUST be 4.0 (matches pretrained DeiT-small).
# #    Only moe_mlp_ratio / expert_num_hidden_layers differ from pretrained.
# run_train "small6e_moe4_mlp4_hl3_nokd_topk2_prune20" '{
#   "student_arch":"deit_small_patch16_224",
#   "student_num_experts":6,
#   "student_mlp_ratio":4.0,
#   "student_moe_mlp_ratio":4.0,
#   "student_expert_num_hidden_layers":3,
#   "student_backbone_prune_ratio":0.2,
#   "router":"cosine_top",
#   "router_top_k":2,
#   "use_kd":false
# }'

# # 7) Depth pruning only: drop 2 middle blocks (12 → 10), keep MoE blocks protected
# #    Blocks kept: 0,1,2,3,4,5,8,9,10,11 (blocks 6,7 are most central non-MoE → dropped)
# #    moe_layers remapped to positions of original blocks 8 and 10 in the new list.
# run_train "small4e_moe4_mlp4_hl1_kd_topk2_depth17" '{
#   "student_arch":"deit_small_patch16_224",
#   "student_num_experts":4,
#   "student_mlp_ratio":4.0,
#   "student_moe_mlp_ratio":4.0,
#   "student_expert_num_hidden_layers":1,
#   "student_depth_prune_ratio":0.17,
#   "router":"cosine_top",
#   "router_top_k":2,
#   "use_kd":true
# }'

# # 8) Combined: depth pruning (33% = 4 blocks dropped) + backbone pruning (20%)
# #    depth 12 → 8,  embed_dim 384 → 306.
# #    student_mlp_ratio MUST stay 4.0.
# run_train "small4e_moe4_mlp4_hl1_kd_topk2_depth33_prune20" '{
#   "student_arch":"deit_small_patch16_224",
#   "student_num_experts":4,
#   "student_mlp_ratio":4.0,
#   "student_moe_mlp_ratio":4.0,
#   "student_expert_num_hidden_layers":1,
#   "student_depth_prune_ratio":0.33,
#   "student_backbone_prune_ratio":0.2,
#   "router":"cosine_top",
#   "router_top_k":2,
#   "use_kd":true
# }'

# # 9) Scale to 12 experts with pretrained FFN init — keeps accuracy when increasing experts.
# #    Each expert is a copy of the pretrained dense FFN + small noise (noise_std=0.01).
# #    Budget is kept constant: 12 experts × moe_mlp_ratio=2.0 ≈ 6 experts × moe_mlp_ratio=4.0
# run_train "small12e_moe2_mlp4_hl1_kd_topk2_pretrained_init" '{
#   "student_arch":"deit_small_patch16_224",
#   "student_num_experts":12,
#   "student_mlp_ratio":4.0,
#   "student_moe_mlp_ratio":2.0,
#   "student_expert_num_hidden_layers":1,
#   "student_expert_init_from_pretrained":true,
#   "student_expert_init_noise":0.01,
#   "router":"cosine_top",
#   "router_top_k":2,
#   "use_kd":true,
#   "kd_alpha":0.9,
#   "kd_temperature":5.0
# }'

# # ──────────────────────────────────────────────────────────────────────────────
# # Tiny-backbone experiments: more experts / better init
# # ──────────────────────────────────────────────────────────────────────────────

# # 10) KEY FIX A: switch moe2 (2-hidden-layer) → moe1 (1-hidden-layer tutel).
# #     tutel properly initialises ALL expert weights from pretrained DeiT-tiny FFN.
# #     24 experts × moe_mlp_ratio=2.0 (hidden=384) with top-k=2, no KD.
# #     Same param budget as tiny12e_moe2 (~7M expert params) but fully pretrained init.
# run_train "tiny24e_moe1_hl1_topk2_nokd" '{
#   "student_arch":"deit_tiny_patch16_224",
#   "student_num_experts":24,
#   "student_mlp_ratio":4.0,
#   "student_moe_mlp_ratio":2.0,
#   "student_expert_num_hidden_layers":1,
#   "student_expert_init_from_pretrained":true,
#   "student_expert_init_noise":0.01,
#   "router":"cosine_top",
#   "router_top_k":2,
#   "use_kd":false
# }'

# # 11) KEY FIX B: add KD from DeiT-small teacher (biggest single lever for OOD).
# #     12 experts, 1-hidden-layer tutel, kd_alpha=0.5 so CE and KD contribute equally.
# #     Teacher is pretrained DeiT-small (no checkpoint needed; initialised from timm).
# run_train "tiny12e_moe1_hl1_topk2_kd_small" '{
#   "student_arch":"deit_tiny_patch16_224",
#   "student_num_experts":12,
#   "student_mlp_ratio":4.0,
#   "student_moe_mlp_ratio":2.0,
#   "student_expert_num_hidden_layers":1,
#   "student_expert_init_from_pretrained":true,
#   "student_expert_init_noise":0.01,
#   "router":"cosine_top",
#   "router_top_k":2,
#   "use_kd":true,
#   "kd_alpha":0.5,
#   "kd_temperature":3.0,
#   "teacher_arch":"deit_small_patch16_224",
#   "teacher_num_experts":12,
#   "teacher_moe_mlp_ratio":4.0,
#   "teacher_ckpt_path":""
# }'

run_train "deit12e_tiny_aux025" '{
  "student_arch":"deit_tiny_patch16_224",
  "student_num_experts":12,
  "student_mlp_ratio":4.0,
  "student_moe_mlp_ratio":2.5,
  "student_expert_num_hidden_layers":1,
  "student_expert_init_from_pretrained":true,
  "student_expert_init_noise":0.01,
  "router":"cosine_top",  
  "router_top_k":2,
  "router_sampling":"gumbel_topk",
  "router_gumbel_temp":0.7,
  "router_uniform_until_step":500,
  "freeze_router_steps":500,
  "student_cross_layer_routing":true,
  "student_expert_history_depth":6,
  "student_moe_layer_positions":[10],
  "router_jitter_std":0.05,
  "moe_aux_loss_weight":0.2,
  "use_kd":false,
  "dg_loss":"coral",
  "coral_lambda":0.9,
  "dg_anneal_steps":1000,
  "dg_lambda_ramp_steps":2000,
  "router_entropy_weight":0.003,
  "router_diversity_weight":0.02,
  "cross_domain_mixup_alpha":0.1,
  "router_domain_align_weight":0.05,
  "lr":5e-5
}' 30000

run_train "deit12e_tiny_aux025_expert_choice_3" '{
  "student_arch":"deit_tiny_patch16_224",
  "student_num_experts":16,
  "student_mlp_ratio":4.0,
  "student_moe_mlp_ratio":2.5,
  "student_expert_num_hidden_layers":1,
  "student_expert_init_from_pretrained":true,
  "student_expert_init_noise":0.01,
  "router":"cosine_top",  
  "router_top_k":2,
  "router_sampling":"gumbel_topk",
  "router_gumbel_temp":0.7,
  "router_uniform_until_step":1000,
  "freeze_router_steps":1000,
  "student_cross_layer_routing":true,
  "student_expert_history_depth":3,
  "student_moe_layer_positions":[10],
  "router_jitter_std":0.05,
  "moe_aux_loss_weight":0.3,
  "use_kd":true,
  "dg_loss":"coral",
  "coral_lambda":0.9,
  "dg_anneal_steps":1000,
  "dg_lambda_ramp_steps":2000,
  "router_entropy_weight":0.003,
  "router_diversity_weight":0.02,
  "cross_domain_mixup_alpha":0.1,
  "router_domain_align_weight":0.05,
  "teacher_arch":"deit_small_patch16_224",
  "teacher_num_experts":12,
  "teacher_moe_mlp_ratio":4.0,
  "teacher_ckpt_path":"/home/pnu_r/.cache/torch/hub/checkpoints/deit_small_patch16_224-cd65a155.pth",
  "lr":5e-5
}' 30000



run_train "deit12e_tiny_aux025_expert_choice_2" '{
  "student_arch":"deit_tiny_patch16_224",
  "student_num_experts":12,
  "student_mlp_ratio":4.0,
  "student_moe_mlp_ratio":2.5,
  "student_expert_num_hidden_layers":1,
  "student_expert_init_from_pretrained":true,
  "student_expert_init_noise":0.01,
  "router":"expert_choice",  
  "router_top_k":2,
  "router_sampling":"gumbel_topk",
  "router_gumbel_temp":0.7,
  "router_uniform_until_step":500,
  "freeze_router_steps":500,
  "student_cross_layer_routing":true,
  "student_expert_history_depth":2,
  "student_moe_layer_positions":[10],
  "router_jitter_std":0.05,
  "moe_aux_loss_weight":0.2,
  "use_kd":false,
  "dg_loss":"coral",
  "coral_lambda":0.9,
  "dg_anneal_steps":1000,
  "dg_lambda_ramp_steps":2000,
  "router_entropy_weight":0.003,
  "router_diversity_weight":0.02,
  "cross_domain_mixup_alpha":0.1,
  "router_domain_align_weight":0.05,
  "lr":3e-5
}' 30000
 #expert_choice


run_train "deit12e_tiny_aux025_expert_choice" '{
  "student_arch":"deit_tiny_patch16_224",
  "student_num_experts":12,
  "student_mlp_ratio":4.0,
  "student_moe_mlp_ratio":2.5,
  "student_expert_num_hidden_layers":1,
  "student_expert_init_from_pretrained":true,
  "student_expert_init_noise":0.01,
  "router":"expert_choice",  
  "router_top_k":2,
  "router_sampling":"gumbel_topk",
  "router_gumbel_temp":0.7,
  "router_uniform_until_step":500,
  "freeze_router_steps":500,
  "student_cross_layer_routing":true,
  "student_expert_history_depth":6,
  "student_moe_layer_positions":[10],
  "router_jitter_std":0.05,
  "moe_aux_loss_weight":0.2,
  "use_kd":false,
  "dg_loss":"coral",
  "coral_lambda":0.9,
  "dg_anneal_steps":1000,
  "dg_lambda_ramp_steps":2000,
  "router_entropy_weight":0.003,
  "router_diversity_weight":0.02,
  "cross_domain_mixup_alpha":0.1,
  "router_domain_align_weight":0.05,
  "lr":5e-5
}' 30000

run_train "deit12e_tiny_aux025_expert_choice" '{
  "student_arch":"deit_tiny_patch16_224",
  "student_num_experts":12,
  "student_mlp_ratio":4.0,
  "student_moe_mlp_ratio":2.5,
  "student_expert_num_hidden_layers":1,
  "student_expert_init_from_pretrained":true,
  "student_expert_init_noise":0.01,
  "router":"expert_choice",  
  "router_top_k":2,
  "router_sampling":"gumbel_topk",
  "router_gumbel_temp":0.7,
  "router_uniform_until_step":500,
  "freeze_router_steps":500,
  "student_cross_layer_routing":true,
  "student_expert_history_depth":6,
  "student_moe_layer_positions":[10],
  "router_jitter_std":0.05,
  "moe_aux_loss_weight":0.2,
  "use_kd":false,
  "dg_loss":"coral",
  "coral_lambda":0.9,
  "dg_anneal_steps":1000,
  "dg_lambda_ramp_steps":2000,
  "router_entropy_weight":0.003,
  "router_diversity_weight":0.02,
  "cross_domain_mixup_alpha":0.1,
  "router_domain_align_weight":0.05,
  "lr":3e-5
}' 30000


run_train "deit12e_tiny_aux025_expert_choice_3" '{
  "student_arch":"deit_tiny_patch16_224",
  "student_num_experts":12,
  "student_mlp_ratio":4.0,
  "student_moe_mlp_ratio":2.5,
  "student_expert_num_hidden_layers":1,
  "student_expert_init_from_pretrained":true,
  "student_expert_init_noise":0.01,
  "router":"expert_choice",  
  "router_top_k":2,
  "router_sampling":"gumbel_topk",
  "router_gumbel_temp":0.7,
  "router_uniform_until_step":500,
  "freeze_router_steps":500,
  "student_cross_layer_routing":true,
  "student_expert_history_depth":3,
  "student_moe_layer_positions":[10],
  "router_jitter_std":0.05,
  "moe_aux_loss_weight":0.2,
  "use_kd":false,
  "dg_loss":"coral",
  "coral_lambda":0.9,
  "dg_anneal_steps":1000,
  "dg_lambda_ramp_steps":2000,
  "router_entropy_weight":0.003,
  "router_diversity_weight":0.02,
  "cross_domain_mixup_alpha":0.1,
  "router_domain_align_weight":0.05,
  "lr":3e-5
}' 30000


run_train "deit12e_small_aux025_expert_choice_3" '{
  "student_arch":"deit_small_patch16_224",
  "student_num_experts":6,
  "student_mlp_ratio":4.0,
  "student_moe_mlp_ratio":2.5,
  "student_expert_num_hidden_layers":1,
  "student_expert_init_from_pretrained":true,
  "student_expert_init_noise":0.01,
  "router":"expert_choice",  
  "router_top_k":2,
  "router_sampling":"gumbel_topk",
  "router_gumbel_temp":0.7,
  "router_uniform_until_step":1000,
  "freeze_router_steps":1000,
  "student_cross_layer_routing":true,
  "student_expert_history_depth":5,
  "student_moe_layer_positions":[10],
  "router_jitter_std":0.05,
  "moe_aux_loss_weight":0.3,
  "use_kd":true,
  "dg_loss":"coral",
  "coral_lambda":0.9,
  "dg_anneal_steps":1000,
  "dg_lambda_ramp_steps":2000,
  "router_entropy_weight":0.003,
  "router_diversity_weight":0.02,
  "cross_domain_mixup_alpha":0.1,
  "router_domain_align_weight":0.05,
  "teacher_arch":"deit_small_patch16_224",
  "teacher_num_experts":12,
  "teacher_moe_mlp_ratio":4.0,
  "teacher_ckpt_path":"/home/pnu_r/.cache/torch/hub/checkpoints/deit_small_patch16_224-cd65a155.pth",
  "lr":5e-5
}' 30000

echo "All runs finished."
