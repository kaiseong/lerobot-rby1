# source /data1/kgs/config/lerobot_storage.sh
# export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
# export CUDA_VISIBLE_DEVICES=1

# accelerate launch \
#     --num_processes=1 \
#     --num_machines=1 \
#     --main_process_port=29503 \
#     --mixed_precision=bf16 \
#     $(which lerobot-train) \
#     --dataset.repo_id=kaiseong/rb10_demo_tape \
#     --policy.type=diffusion \
#     --policy.repo_id=rainbowrobotics/dp_rb10_demo_tape \
#     --output_dir=./outputs/train/dp_rb10_demo_tape \
#     --job_name=dp_rb10_demo_tape \
#     --policy.chunk_size=40 \
#     --policy.n_action_steps=40 \
#     --policy.optimizer_lr=1e-5 \
#     --batch_size=512 \
#     --num_workers=8 \
#     --steps=10000 \
#     --save_checkpoint=true \
#     --save_freq=5000 \
#     --log_freq=50 \
#     --policy.push_to_hub=true \
#     --wandb.enable=true \
#     --wandb.project=rb10_vr_demo \
#     --wandb.disable_artifact=true

source /data1/kgs/config/lerobot_storage.sh
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES=1
accelerate launch \
    --num_processes=1 \
    --num_machines=1 \
    --main_process_port=29503 \
    --mixed_precision=bf16 \
    "$(which lerobot-train)" \
    --dataset.repo_id=kaiseong/rb10_demo_tape \
    --policy.type=diffusion \
    --policy.repo_id=rainbowrobotics/dp_rb10_demo_tape \
    --output_dir=./outputs/train/dp_rb10_demo_tape \
    --job_name=dp_rb10_demo_tape \
    --policy.horizon=48 \
    --policy.n_action_steps=40 \
    --use_policy_training_preset=false \
    --optimizer.type=adamw \
    --optimizer.lr=1e-5 \
    --optimizer.betas='[0.9,0.999]' \
    --optimizer.eps=1e-8 \
    --optimizer.weight_decay=1e-4 \
    --optimizer.grad_clip_norm=10.0 \
    --scheduler.type=diffuser \
    --scheduler.name=cosine \
    --scheduler.num_warmup_steps=500 \
    --batch_size=300 \
    --seed=42 \
    --num_workers=8 \
    --steps=10000 \
    --save_checkpoint=true \
    --save_freq=5000 \
    --log_freq=50 \
    --policy.push_to_hub=true \
    --wandb.enable=true \
    --wandb.project=rb10_vr_demo \
    --wandb.disable_artifact=true
