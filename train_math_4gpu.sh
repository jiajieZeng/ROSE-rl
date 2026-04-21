set -x
set -o pipefail

CLIPO_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_PATH=/root/autodl-tmp/models/Qwen2.5-3B-Instruct
PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/envs/clipo/bin/python3}
TRAIN_CUDA_VISIBLE_DEVICES=${TRAIN_CUDA_VISIBLE_DEVICES:-0,1,2,3}
SCORING_CUDA_VISIBLE_DEVICE=${SCORING_CUDA_VISIBLE_DEVICE:-4}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-${TRAIN_CUDA_VISIBLE_DEVICES},${SCORING_CUDA_VISIBLE_DEVICE}}
SEGMENT_INTRINSIC_GATING_DEVICE=${SEGMENT_INTRINSIC_GATING_DEVICE:-cuda:${SCORING_CUDA_VISIBLE_DEVICE}}
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"

export CUDA_VISIBLE_DEVICES
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
export WANDB_INIT_TIMEOUT=${WANDB_INIT_TIMEOUT:-120}
export WANDB_RESUME=${WANDB_RESUME:-allow}
# 段级 hidden state 保持 fp32 回传，避免 decode 侧额外 cast 回 bf16 反而拖慢速度。
export CLIPO_HIDDEN_SEGMENT_RETURN_DTYPE=${CLIPO_HIDDEN_SEGMENT_RETURN_DTYPE:-float32}

cd ${CLIPO_PATH}

if [ ! -d "${MODEL_PATH}" ]; then
    echo "Model path not found: ${MODEL_PATH}" >&2
    exit 1
fi

if [ ! -x "${PYTHON_BIN}" ]; then
    echo "Python interpreter not found or not executable: ${PYTHON_BIN}" >&2
    exit 1
fi

# 段级 intrinsic reward 现在要求 SGLang 在 server decode 阶段直接返回段级 mean hidden。
# 训练前覆盖当前环境的 SGLang patch，避免下游把 token-level trajectory 当成段级矩阵。
PYTHON_BIN="${PYTHON_BIN}" bash modified/sglang_modify.sh || exit 1

LOCAL_DATA_DIR=${CLIPO_PATH}/data
LOCAL_TRAIN_DIR=${LOCAL_DATA_DIR}/train
LOCAL_TEST_DIR=${LOCAL_DATA_DIR}/test
DEFAULT_TRAIN_FILE=${LOCAL_TRAIN_DIR}/math75.parquet
DEFAULT_VAL_FILE=${LOCAL_TEST_DIR}/math.parquet
TRAIN_FILE=${TRAIN_FILE:-${DEFAULT_TRAIN_FILE}}

if [ ! -f "${TRAIN_FILE}" ]; then
    echo "Training file not found: ${TRAIN_FILE}" >&2
    exit 1
fi

VAL_FILES=${VAL_FILES:-}
VAL_FILE=${VAL_FILE:-}

if [ -n "${VAL_FILES}" ]; then
    TEST_FILE="${VAL_FILES}"
elif [ -n "${VAL_FILE}" ]; then
    if [ ! -f "${VAL_FILE}" ]; then
        echo "Validation file not found: ${VAL_FILE}" >&2
        exit 1
    fi
    TEST_FILE="['${VAL_FILE}']"
else
    if [ ! -f "${DEFAULT_VAL_FILE}" ]; then
        echo "Validation file not found: ${DEFAULT_VAL_FILE}" >&2
        exit 1
    fi
    TEST_FILE="['${DEFAULT_VAL_FILE}']"
fi

project_name="clipo_math_grpo_4gpu"
exp_name="grpo-math75-online-gate-no-warmup-qwen25-3b"
default_local_dir="${CLIPO_PATH}/checkpoints/${project_name}/${exp_name}"
wandb_run_id_file="${default_local_dir}/wandb_run_id.txt"
save_prompt_response_jsonl=${SAVE_PROMPT_RESPONSE_JSONL:-True}
default_prompt_response_jsonl_path="${default_local_dir}/train_prompt_response.jsonl"
prompt_response_jsonl_path=${PROMPT_RESPONSE_JSONL_PATH:-${default_prompt_response_jsonl_path}}

# GRPO: start
use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=True
kl_loss_coef=0.001
# GRPO: end

# Segment intrinsic reward: rollout 返回 response hidden trajectories，训练侧按段级 method 计算 intrinsic reward。
enable_con_lm_head=False
enable_return_hidden_states=True
monitor_hidden_metrics=False
segment_intrinsic_enable=True
segment_intrinsic_normalized_bins=30
segment_intrinsic_aggregation=mean
segment_intrinsic_gating_mode=transformer
segment_intrinsic_gating_hard_threshold=${SEGMENT_INTRINSIC_GATING_HARD_THRESHOLD:-False}
segment_intrinsic_apply_gate_only_to_incorrect_answers=${SEGMENT_INTRINSIC_APPLY_GATE_ONLY_TO_INCORRECT_ANSWERS:-False}
segment_intrinsic_weight=1.0
segment_intrinsic_weight_schedule=${SEGMENT_INTRINSIC_WEIGHT_SCHEDULE:-cosine}
# math75 约 11875 条样本，train_batch_size=128 时约 93 step/epoch；
# 这里让 cosine decay 在 5 个 epoch 内走完，约等于 465 steps，最终衰减到 0.5 (= 1.0 * 0.5)。
segment_intrinsic_weight_decay_steps=${SEGMENT_INTRINSIC_WEIGHT_DECAY_STEPS:-465}
segment_intrinsic_weight_min_scale=${SEGMENT_INTRINSIC_WEIGHT_MIN_SCALE:-0.5}
segment_intrinsic_advantage_clip_kappa=${SEGMENT_INTRINSIC_ADVANTAGE_CLIP_KAPPA:-2.0}
segment_intrinsic_eps=1e-6
segment_intrinsic_debug_table_enable=${SEGMENT_INTRINSIC_DEBUG_TABLE_ENABLE:-True}
segment_intrinsic_debug_table_frequency=${SEGMENT_INTRINSIC_DEBUG_TABLE_FREQUENCY:-1}
segment_intrinsic_debug_table_max_groups=${SEGMENT_INTRINSIC_DEBUG_TABLE_MAX_GROUPS:-4}
segment_intrinsic_debug_table_max_rollouts_per_group=${SEGMENT_INTRINSIC_DEBUG_TABLE_MAX_ROLLOUTS_PER_GROUP:-8}
segment_intrinsic_debug_table_max_segments_per_rollout=${SEGMENT_INTRINSIC_DEBUG_TABLE_MAX_SEGMENTS_PER_ROLLOUT:-8}
# gating transformer 输出二分类正类概率，用该概率乘段级 exploration reward；默认从零开始在线更新。
segment_intrinsic_gating_train=${SEGMENT_INTRINSIC_GATING_TRAIN:-True}
segment_intrinsic_gating_update_mode=${SEGMENT_INTRINSIC_GATING_UPDATE_MODE:-per_step}
segment_intrinsic_gating_default_score=${SEGMENT_INTRINSIC_GATING_DEFAULT_SCORE:-0.5}
segment_intrinsic_gating_device=${SEGMENT_INTRINSIC_GATING_DEVICE}
# 在线 gating 现在按 micro-batch 直接 optimizer.step()，不再做梯度累计。
segment_intrinsic_gating_micro_batch_size=${SEGMENT_INTRINSIC_GATING_MICRO_BATCH_SIZE:-32}
segment_intrinsic_gating_model_dim=${SEGMENT_INTRINSIC_GATING_MODEL_DIM:-4096}
segment_intrinsic_gating_num_heads=${SEGMENT_INTRINSIC_GATING_NUM_HEADS:-32}
segment_intrinsic_gating_feedforward_dim=${SEGMENT_INTRINSIC_GATING_FEEDFORWARD_DIM:-8192}
segment_intrinsic_gating_classifier_hidden_dim=${SEGMENT_INTRINSIC_GATING_CLASSIFIER_HIDDEN_DIM:-1024}
segment_intrinsic_gating_num_layers=2
segment_intrinsic_gating_dropout=0.1
# 训练期 gating 位置上限需要覆盖长尾段数，避免在线更新时触发越界。
segment_intrinsic_gating_max_positions=${SEGMENT_INTRINSIC_GATING_MAX_POSITIONS:-4096}
segment_intrinsic_gating_lr=1e-4
segment_intrinsic_gating_weight_decay=1e-2
segment_intrinsic_gating_log_histogram_bins=${SEGMENT_INTRINSIC_GATING_LOG_HISTOGRAM_BINS:-False}
# 默认直接加载现成的 warm-up gate checkpoint；这条训练入口不再保留“从零开始 warm-up gate”的默认行为。
default_segment_intrinsic_gating_load_path=${CLIPO_PATH}/checkpoints/gate/segment_gating_warmup_math75_128q8a_aligned/segment_gating_model.pt
segment_intrinsic_gating_load_path=${SEGMENT_INTRINSIC_GATING_LOAD_PATH:-${default_segment_intrinsic_gating_load_path}}
reward_score_path=${REWARD_SCORE_PATH:-${CLIPO_PATH}/verl/utils/reward_score/math_boxed_dapo_loose_minerva.py}

if [ "${segment_intrinsic_gating_load_path}" = "null" ] || [ -z "${segment_intrinsic_gating_load_path}" ]; then
    echo "SEGMENT_INTRINSIC_GATING_LOAD_PATH must point to an existing gate checkpoint." >&2
    exit 1
fi

if [ ! -f "${segment_intrinsic_gating_load_path}" ]; then
    echo "Segment intrinsic gating checkpoint not found: ${segment_intrinsic_gating_load_path}" >&2
    exit 1
fi

# 这里保留按题目数配置的全局 batch 语义：
# - data.train_batch_size / ppo_mini_batch_size 都按“题目数”计
# - rollout_n=8 表示每题 8 条 rollout
# - ppo_micro_batch_size_per_gpu 主要控制 old/ref log-prob 这类固定条数路径
# - actor update 仍由 dynamic bsz + ppo_max_token_len_per_gpu 按 token 上限切分
train_batch_size=${TRAIN_BATCH_SIZE:-128}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-128}
batch_size_per_gpu=${BATCH_SIZE_PER_GPU:-16}
rollout_n=${ROLLOUT_N:-8}
max_prompt_length=1024
max_response_length=3072
val_rollout=4
do_sample=True
rollout_mode=${ROLLOUT_MODE:-async}

n_gpus_per_node=4
nnodes=1
# 不再保留 actor warm-up 阶段，从 global_step=0 开始允许 actor 更新。
warmup=0
save_freq=50
max_ckpt_to_keep=2
test_freq=${TEST_FREQ:-29}
val_before_train=${VAL_BEFORE_TRAIN:-True}
total_epochs=6

offload=False
gpu_memory_utilization=0.8
use_dynamic_bsz=True
max_num_seqs=64
max_num_batched_tokens=$((max_prompt_length + max_response_length))
ppo_max_token_len_per_gpu=$(((max_prompt_length + max_response_length) * 8))

mkdir -p "${default_local_dir}"

resume_args=(
    trainer.resume_mode=auto
)

if [ -s "${wandb_run_id_file}" ]; then
    WANDB_RUN_ID="$(tr -d '[:space:]' < "${wandb_run_id_file}")"
else
    WANDB_RUN_ID="$("${PYTHON_BIN}" - <<'PY'
import os
import random
import string

default_run_id = os.environ.get("DEFAULT_WANDB_RUN_ID", "").strip()
if default_run_id:
    print(default_run_id)
else:
    alphabet = string.ascii_lowercase + string.digits
    print("".join(random.choice(alphabet) for _ in range(8)))
PY
)"
    printf '%s\n' "${WANDB_RUN_ID}" > "${wandb_run_id_file}"
fi

export WANDB_RUN_ID
export WANDB_RESUME=allow

cmd=(
    "${PYTHON_BIN}" -m verl.trainer.main_ppo
    algorithm.adv_estimator=grpo
    "algorithm.segment_intrinsic.enable=${segment_intrinsic_enable}"
    "algorithm.segment_intrinsic.normalized_bins=${segment_intrinsic_normalized_bins}"
    "algorithm.segment_intrinsic.aggregation=${segment_intrinsic_aggregation}"
    "algorithm.segment_intrinsic.gating_mode=${segment_intrinsic_gating_mode}"
    "algorithm.segment_intrinsic.gating_hard_threshold=${segment_intrinsic_gating_hard_threshold}"
    "algorithm.segment_intrinsic.apply_gate_only_to_incorrect_answers=${segment_intrinsic_apply_gate_only_to_incorrect_answers}"
    "algorithm.segment_intrinsic.gating_model.train=${segment_intrinsic_gating_train}"
    "algorithm.segment_intrinsic.gating_model.update_mode=${segment_intrinsic_gating_update_mode}"
    "algorithm.segment_intrinsic.gating_model.default_score=${segment_intrinsic_gating_default_score}"
    "algorithm.segment_intrinsic.gating_model.device=${segment_intrinsic_gating_device}"
    "algorithm.segment_intrinsic.gating_model.micro_batch_size=${segment_intrinsic_gating_micro_batch_size}"
    "algorithm.segment_intrinsic.gating_model.model_dim=${segment_intrinsic_gating_model_dim}"
    "algorithm.segment_intrinsic.gating_model.num_heads=${segment_intrinsic_gating_num_heads}"
    "algorithm.segment_intrinsic.gating_model.feedforward_dim=${segment_intrinsic_gating_feedforward_dim}"
    "algorithm.segment_intrinsic.gating_model.classifier_hidden_dim=${segment_intrinsic_gating_classifier_hidden_dim}"
    "algorithm.segment_intrinsic.gating_model.num_layers=${segment_intrinsic_gating_num_layers}"
    "algorithm.segment_intrinsic.gating_model.dropout=${segment_intrinsic_gating_dropout}"
    "algorithm.segment_intrinsic.gating_model.max_positions=${segment_intrinsic_gating_max_positions}"
    "algorithm.segment_intrinsic.gating_model.lr=${segment_intrinsic_gating_lr}"
    "algorithm.segment_intrinsic.gating_model.weight_decay=${segment_intrinsic_gating_weight_decay}"
    "algorithm.segment_intrinsic.gating_model.load_path=${segment_intrinsic_gating_load_path}"
    +algorithm.segment_intrinsic.gating_model.test_enable=False
    "algorithm.segment_intrinsic.gating_model.log_histogram_bins=${segment_intrinsic_gating_log_histogram_bins}"
    "algorithm.segment_intrinsic.weight=${segment_intrinsic_weight}"
    "algorithm.segment_intrinsic.weight_schedule=${segment_intrinsic_weight_schedule}"
    "algorithm.segment_intrinsic.weight_decay_steps=${segment_intrinsic_weight_decay_steps}"
    "algorithm.segment_intrinsic.weight_min_scale=${segment_intrinsic_weight_min_scale}"
    "algorithm.segment_intrinsic.advantage_clip_kappa=${segment_intrinsic_advantage_clip_kappa}"
    "algorithm.segment_intrinsic.eps=${segment_intrinsic_eps}"
    "algorithm.segment_intrinsic.debug_table_enable=${segment_intrinsic_debug_table_enable}"
    "algorithm.segment_intrinsic.debug_table_frequency=${segment_intrinsic_debug_table_frequency}"
    "algorithm.segment_intrinsic.debug_table_max_groups=${segment_intrinsic_debug_table_max_groups}"
    "algorithm.segment_intrinsic.debug_table_max_rollouts_per_group=${segment_intrinsic_debug_table_max_rollouts_per_group}"
    "algorithm.segment_intrinsic.debug_table_max_segments_per_rollout=${segment_intrinsic_debug_table_max_segments_per_rollout}"
    "algorithm.use_kl_in_reward=${use_kl_in_reward}"
    "algorithm.kl_ctrl.kl_coef=${kl_coef}"
    "custom_reward_function.path=${reward_score_path}"
    custom_reward_function.name=compute_score
    +custom_reward_function.reward_kwargs.positive_score=1.0
    +custom_reward_function.reward_kwargs.negative_score=-1.0
    "data.train_files=${TRAIN_FILE}"
    "data.val_files=${TEST_FILE}"
    "data.train_batch_size=${train_batch_size}"
    "data.max_prompt_length=${max_prompt_length}"
    "data.max_response_length=${max_response_length}"
    data.filter_overlong_prompts=True
    data.return_raw_chat=True
    "data.truncation=error"
    "actor_rollout_ref.model.path=${MODEL_PATH}"
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.model.use_remove_padding=True
    "actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}"
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${batch_size_per_gpu}"
    "actor_rollout_ref.actor.use_kl_loss=${use_kl_loss}"
    "actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef}"
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    "actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz}"
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len_per_gpu}"
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    "actor_rollout_ref.model.enable_con_lm_head=${enable_con_lm_head}"
    "actor_rollout_ref.actor.fsdp_config.param_offload=${offload}"
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload}"
    "actor_rollout_ref.rollout.enable_return_hidden_states=${enable_return_hidden_states}"
    +actor_rollout_ref.rollout.segment_hidden_states_only=True
    "actor_rollout_ref.rollout.monitor_hidden_metrics=${monitor_hidden_metrics}"
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${batch_size_per_gpu}"
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.name=sglang
    "actor_rollout_ref.rollout.mode=${rollout_mode}"
    "actor_rollout_ref.rollout.max_num_seqs=${max_num_seqs}"
    "actor_rollout_ref.rollout.max_num_batched_tokens=${max_num_batched_tokens}"
    "actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_memory_utilization}"
    "actor_rollout_ref.rollout.n=${rollout_n}"
    "actor_rollout_ref.rollout.val_kwargs.do_sample=${do_sample}"
    "actor_rollout_ref.rollout.val_kwargs.n=${val_rollout}"
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${batch_size_per_gpu}"
    "actor_rollout_ref.ref.fsdp_config.param_offload=${offload}"
    "trainer.critic_warmup=${warmup}"
    'trainer.logger=["console","wandb","tensorboard"]'
    "trainer.project_name=${project_name}"
    "trainer.experiment_name=${exp_name}"
    "trainer.default_local_dir=${default_local_dir}"
    "trainer.save_prompt_response_jsonl=${save_prompt_response_jsonl}"
    "trainer.prompt_response_jsonl_path=${prompt_response_jsonl_path}"
    "trainer.n_gpus_per_node=${n_gpus_per_node}"
    "trainer.nnodes=${nnodes}"
    "trainer.save_freq=${save_freq}"
    "trainer.max_actor_ckpt_to_keep=${max_ckpt_to_keep}"
    "trainer.max_critic_ckpt_to_keep=${max_ckpt_to_keep}"
    "trainer.test_freq=${test_freq}"
    "trainer.val_before_train=${val_before_train}"
    "trainer.total_epochs=${total_epochs}"
    +trainer.log_validation_aux_metrics=False
    "${resume_args[@]}"
    "$@"
)

"${cmd[@]}" 2>&1 | tee -a train_math_4gpu.log
