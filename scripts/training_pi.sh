set -euo pipefail
source /data1/kgs/config/lerobot_storage.sh
export HF_TOKEN_PATH=/data1/kgs/.cache/huggingface/token

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false


accelerate launch \
    --multi_gpu \
    --num_processes=7 \
    --num_machines=1 \
    --main_process_port=29502 \
    --mixed_precision=bf16 \
    $(which lerobot-train) \
    --policy.type=pi05 \
    --policy.pretrained_path=lerobot/pi05_base \
    --policy.repo_id=rainbowrobotics/pi05_rb5_demo_rel \
    --output_dir=./outputs/train/pi05_rb5_demo \
    --job_name=pi05_rb5_demo \
    --policy.dtype=bfloat16 \
    --policy.compile_model=false \
    --policy.compile_mode=max-autotune \
    --policy.gradient_checkpointing=true \
    --policy.freeze_vision_encoder=false \
    --policy.chunk_size=40 \
    --policy.n_action_steps=40 \
    --dataset.repo_id=rainbowrobotics/rb5_pp_demo_rel \
    --policy.use_relative_actions=true \
    --policy.relative_exclude_joints='["gripper"]' \
    --policy.optimizer_lr=2.5e-5 \
    --policy.optimizer_grad_clip_norm=1.0 \
    --policy.scheduler_warmup_steps=400 \
    --policy.scheduler_decay_steps=15000 \
    --policy.scheduler_decay_lr=2.5e-6 \
    --batch_size=49 \
    --seed=42 \
    --num_workers=4 \
    --steps=20000 \
    --save_checkpoint=true \
    --save_freq=20000 \
    --log_freq=50 \
    --policy.push_to_hub=true \
    --wandb.enable=true \
    --wandb.project=rb5_demo \
    --wandb.disable_artifact=true


# set -euo pipefail
# source /data1/kgs/config/lerobot_storage.sh
# export HF_TOKEN_PATH=/data1/kgs/.cache/huggingface/token

# export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
# export CUDA_VISIBLE_DEVICES=2,3,4,5,6,7
# export TOKENIZERS_PARALLELISM=false


# accelerate launch \
#     --multi_gpu \
#     --num_processes=6 \
#     --num_machines=1 \
#     --main_process_port=29502 \
#     --mixed_precision=bf16 \
#     $(which lerobot-train) \
#     --dataset.repo_id=kaiseong/opening_ceremony_0626_rel \
#     --policy.type=pi05 \
#     --policy.pretrained_path=lerobot/pi05_base \
#     --policy.repo_id=kaiseong/pi05_rby1_flower_0626_lerobot \
#     --output_dir=./outputs/train/pi05_rby1_flower_0626_lerobot \
#     --job_name=pi05_rby1 \
#     --policy.dtype=bfloat16 \
#     --policy.compile_model=false \
#     --policy.compile_mode=max-autotune \
#     --policy.gradient_checkpointing=true \
#     --policy.freeze_vision_encoder=false \
#     --policy.use_relative_actions=true \
#     --policy.relative_exclude_joints='["gripper"]' \
#     --policy.chunk_size=40 \
#     --policy.n_action_steps=40 \
#     --policy.optimizer_lr=2.5e-5 \
#     --policy.optimizer_grad_clip_norm=1.0 \
#     --policy.scheduler_warmup_steps=900 \
#     --policy.scheduler_decay_steps=30000 \
#     --policy.scheduler_decay_lr=2.5e-6 \
#     --batch_size=49 \
#     --seed=42 \
#     --num_workers=2 \
#     --steps=50000 \
#     --save_checkpoint=true \
#     --save_freq=25000 \
#     --log_freq=50 \
#     --policy.push_to_hub=true \
#     --wandb.enable=true \
#     --wandb.project=pi05_rby1 \
#     --wandb.disable_artifact=true
