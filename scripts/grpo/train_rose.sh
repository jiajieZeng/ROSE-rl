set -x
set -o pipefail

ROSE_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/envs/clipo/bin/python3}
MODEL_PATH=${MODEL_PATH:-/root/autodl-tmp/models/Qwen2.5-3B-Instruct}

CLIPO_DATA_ROOT=${CLIPO_DATA_ROOT:-/root/autodl-tmp/my/CLIPO/data}
DEFAULT_TRAIN_FILE=${CLIPO_DATA_ROOT}/train/math75.parquet
DEFAULT_MATH500_VAL_FILE=${CLIPO_DATA_ROOT}/test/math500-clipo-prompt.parquet

TRAIN_FILE=${TRAIN_FILE:-${DEFAULT_TRAIN_FILE}}
MATH500_VAL_FILE=${MATH500_VAL_FILE:-${DEFAULT_MATH500_VAL_FILE}}

cd "${ROSE_PATH}"

if [ ! -x "${PYTHON_BIN}" ]; then
    echo "Python interpreter not found or not executable: ${PYTHON_BIN}" >&2
    exit 1
fi

if [ ! -d "${MODEL_PATH}" ]; then
    echo "Model path not found: ${MODEL_PATH}" >&2
    exit 1
fi

model_shards=("${MODEL_PATH}"/*.safetensors)
if [ ! -e "${model_shards[0]}" ]; then
    echo "No safetensors shards found under MODEL_PATH: ${MODEL_PATH}" >&2
    exit 1
fi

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
    if [ ! -f "${MATH500_VAL_FILE}" ]; then
        echo "Validation file not found: ${MATH500_VAL_FILE}" >&2
        exit 1
    fi
    TEST_FILE="['${MATH500_VAL_FILE}']"
fi

project_name=${PROJECT_NAME:-rose_math_grpo_4gpu}
exp_name=${EXP_NAME:-grpo-tree-qwen25-3b}
default_local_dir="${ROSE_PATH}/checkpoints/${project_name}/${exp_name}"
wandb_run_id_file="${default_local_dir}/wandb_run_id.txt"
rollout_data_dir=${ROLLOUT_DATA_DIR:-${default_local_dir}/train_rollouts}
validation_data_dir=${VALIDATION_DATA_DIR:-${default_local_dir}/validation_rollouts}

rollout_backend=${ROLLOUT_BACKEND:-vllm}
use_tree_branching=${USE_TREE_BRANCHING:-True}
filter_groups_enable=${FILTER_GROUPS_ENABLE:-True}
filter_groups_metric=${FILTER_GROUPS_METRIC:-seq_final_reward}
max_num_gen_batches=${MAX_NUM_GEN_BATCHES:-8}
entropy_branching_epsilon=${ENTROPY_BRANCHING_EPSILON:-0.5}
norm_adv_by_std_in_grpo=${NORM_ADV_BY_STD_IN_GRPO:-True}
length_penalty=${LENGTH_PENALTY:-0}
branch_metric=${BRANCH_METRIC:-cosine-entropy}
entropy_branching_mode=${ENTROPY_BRANCHING_MODE:-iterative}
loss_type=${LOSS_TYPE:-ppo}
loss_agg_mode=${LOSS_AGG_MODE:-token-mean}

train_batch_size=${TRAIN_BATCH_SIZE:-128}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-128}
batch_size_per_gpu=${BATCH_SIZE_PER_GPU:-16}
log_prob_batch_size_per_gpu=${LOG_PROB_BATCH_SIZE_PER_GPU:-16}
rollout_n=${ROLLOUT_N:-8}
max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
max_response_length=${MAX_RESPONSE_LENGTH:-3072}
val_rollout=${VAL_ROLLOUT:-4}
test_freq=${TEST_FREQ:-29}
total_epochs=${TOTAL_EPOCHS:-6}
save_freq=${SAVE_FREQ:-50}
max_ckpt_to_keep=${MAX_CKPT_TO_KEEP:-1}

gpu_memory_utilization=${GPU_MEMORY_UTILIZATION:-0.8}
total_sequence_length=$((max_prompt_length + max_response_length))
max_num_seqs=${MAX_NUM_SEQS:-64}
max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-${total_sequence_length}}
ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((total_sequence_length * rollout_n))}

if [ "${use_tree_branching}" = "True" ] && [ "${rollout_backend}" = "sglang" ]; then
    echo "ROSE tree branching is only implemented in vllm_rollout in this codebase; sglang backend cannot preserve the tree-sampling data flow." >&2
    exit 1
fi

mkdir -p "${default_local_dir}" "${rollout_data_dir}" "${validation_data_dir}"

if [ -s "${wandb_run_id_file}" ]; then
    WANDB_RUN_ID="$(tr -d '[:space:]' < "${wandb_run_id_file}")"
else
    WANDB_RUN_ID="$("${PYTHON_BIN}" - <<'PY'
import random
import string

alphabet = string.ascii_lowercase + string.digits
print("".join(random.choice(alphabet) for _ in range(8)))
PY
)"
    printf '%s\n' "${WANDB_RUN_ID}" > "${wandb_run_id_file}"
fi

export WANDB_RUN_ID
export WANDB_RESUME=allow
export WANDB_INIT_TIMEOUT=${WANDB_INIT_TIMEOUT:-120}
export WANDB_API_KEY=${WANDB_API_KEY:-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}

cmd=(
    "${PYTHON_BIN}" -m verl.trainer.main_ppo
    algorithm.adv_estimator=grpo_iterative_branching
    algorithm.norm_adv_by_std_in_grpo="${norm_adv_by_std_in_grpo}"
    algorithm.length_penalty="${length_penalty}"
    algorithm.filter_groups.enable="${filter_groups_enable}"
    algorithm.filter_groups.metric="${filter_groups_metric}"
    algorithm.filter_groups.max_num_gen_batches="${max_num_gen_batches}"
    algorithm.use_kl_in_reward=False
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size="${train_batch_size}"
    data.max_prompt_length="${max_prompt_length}"
    data.max_response_length="${max_response_length}"
    data.filter_overlong_prompts=True
    data.return_raw_chat=True
    data.truncation=error
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.ppo_mini_batch_size="${ppo_mini_batch_size}"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${batch_size_per_gpu}"
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.loss_type="${loss_type}"
    actor_rollout_ref.actor.loss_agg_mode="${loss_agg_mode}"
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${ppo_max_token_len_per_gpu}"
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.rollout.name="${rollout_backend}"
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.use_entropy_branching="${use_tree_branching}"
    actor_rollout_ref.rollout.entropy_branching_mode="${entropy_branching_mode}"
    actor_rollout_ref.rollout.branch_metric="${branch_metric}"
    actor_rollout_ref.rollout.entropy_branching_epsilon="${entropy_branching_epsilon}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${gpu_memory_utilization}"
    actor_rollout_ref.rollout.max_num_seqs="${max_num_seqs}"
    actor_rollout_ref.rollout.max_num_batched_tokens="${max_num_batched_tokens}"
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${log_prob_batch_size_per_gpu}"
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${ppo_max_token_len_per_gpu}"
    actor_rollout_ref.rollout.n="${rollout_n}"
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    actor_rollout_ref.rollout.val_kwargs.n="${val_rollout}"
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${log_prob_batch_size_per_gpu}"
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${ppo_max_token_len_per_gpu}"
    actor_rollout_ref.ref.fsdp_config.param_offload=False
    trainer.critic_warmup=0
    trainer.logger="['console','wandb']"
    trainer.project_name="${project_name}"
    trainer.experiment_name="${exp_name}"
    trainer.default_local_dir="${default_local_dir}"
    trainer.rollout_data_dir="${rollout_data_dir}"
    trainer.validation_data_dir="${validation_data_dir}"
    trainer.log_val_generations=0
    trainer.val_before_train=True
    trainer.n_gpus_per_node=4
    trainer.nnodes=1
    trainer.save_freq="${save_freq}"
    trainer.test_freq="${test_freq}"
    trainer.max_actor_ckpt_to_keep="${max_ckpt_to_keep}"
    trainer.max_critic_ckpt_to_keep="${max_ckpt_to_keep}"
    trainer.total_epochs="${total_epochs}"
    trainer.resume_mode=auto
    "$@"
)

"${cmd[@]}" 2>&1 | tee -a train_math_grpo_4gpu.log
