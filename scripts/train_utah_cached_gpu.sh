#!/usr/bin/env bash
# Run with bash from a Slurm login node using two existing GPU allocations.
set -eo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: bash $0 GPU1_ALLOCATION GPU2_ALLOCATION CACHE_DIR [RAW_NRRD_DIR]" >&2
    exit 2
fi

GPU1="$1"
GPU2="$2"
CACHE_DIR="$3"
RAW_NRRD_DIR="${4:-}"
if [[ ! "$GPU1" =~ ^[0-9]+$ || ! "$GPU2" =~ ^[0-9]+$ || "$GPU1" == "$GPU2" ]]; then
    echo "Provide two distinct Slurm allocation IDs." >&2
    exit 2
fi
CACHE_DIR="$(cd -- "$CACHE_DIR" && pwd -P)"
if [[ ! -f "$CACHE_DIR/index-224x224.json" ]]; then
    echo "Missing $CACHE_DIR/index-224x224.json. Upload the entire prepared cache directory." >&2
    exit 2
fi

if [[ -n "$RAW_NRRD_DIR" ]]; then
    RAW_NRRD_DIR="$(cd -- "$RAW_NRRD_DIR" && pwd -P)"
    if [[ -z "$(find "$RAW_NRRD_DIR" -name lgemri.nrrd -type f -print -quit)" ]]; then
        echo "No lgemri.nrrd files found under $RAW_NRRD_DIR." >&2
        exit 2
    fi
fi

PROJECT_DIR="${PROJECT_DIR:-/datapool/home/ph_teacher1/zhangjh/AttCo}"
EPOCHS="${EPOCHS:-400}"
NUM_WORKERS="${NUM_WORKERS:-4}"
cd "$PROJECT_DIR"
source activate zjh_attco
PYTHON_BIN="$(command -v python)"

mkdir -p "$PWD/logs"
LOG_DIR="$(mktemp -d "$PWD/logs/UTAH2018_cached_$(date +%Y%m%d-%H%M%S)_XXXXXX")"
echo "Dispatcher PID: $$"
echo "Slurm allocations: $GPU1 $GPU2"
echo "Slice cache: $CACHE_DIR"
if [[ -n "$RAW_NRRD_DIR" ]]; then
    echo "3D models will use original volumes: $RAW_NRRD_DIR"
fi
echo "Logs and checkpoints: $LOG_DIR"

train_model() {
    local allocation="$1" model="$2" batch_size="$3" input="$4"
    local workers
    local -a data_args
    case "$input" in
        cache)
            data_args=(--utah_slice_cache "$CACHE_DIR")
            workers="$NUM_WORKERS"
            ;;
        volume)
            data_args=(--path_image "$RAW_NRRD_DIR")
            workers=0
            ;;
        *)
            echo "Unsupported input type: $input" >&2
            return 2
            ;;
    esac

    echo "$(date): starting $model ($input) on allocation $allocation"
    srun --jobid="$allocation" --exact --nodes=1 --ntasks=1 \
        --gres=gpu:1 --cpus-per-task=8 --mem=32G \
        --job-name="${model}-UTAH-${input}" --input=none --kill-on-bad-exit=1 \
        "$PYTHON_BIN" -u main.py \
        --dataname UTAH2018 --modelname "$model" --epochs "$EPOCHS" \
        --train_mode single --gpu_ids 0 --num_workers "$workers" \
        --train_batch_size "$batch_size" --val_batch_size "$batch_size" \
        --checkpoint_dir "$LOG_DIR/checkpoints" "${data_args[@]}" \
        > "$LOG_DIR/${allocation}_${model}.log" 2>&1 || return $?
    echo "$(date): completed $model"
}

(
    train_model "$GPU1" WaveDe 12 cache || exit $?
    train_model "$GPU1" Mamba-UNet 12 cache || exit $?
    train_model "$GPU1" MT-UNet 12 cache || exit $?
    train_model "$GPU1" U-Net 12 cache || exit $?
    if [[ -n "$RAW_NRRD_DIR" ]]; then
        train_model "$GPU1" EffiDec3D 1 volume || exit $?
    fi
) > "$LOG_DIR/GPU1_queue.log" 2>&1 &
PID1=$!

(
    train_model "$GPU2" EMCAD 12 cache || exit $?
    train_model "$GPU2" CASCADE 12 cache || exit $?
    train_model "$GPU2" TransUNet 12 cache || exit $?
    if [[ -n "$RAW_NRRD_DIR" ]]; then
        train_model "$GPU2" EfficientMedNeXt 1 volume || exit $?
    fi
) > "$LOG_DIR/GPU2_queue.log" 2>&1 &
PID2=$!

STATUS1=0
STATUS2=0
wait "$PID1" || STATUS1=$?
wait "$PID2" || STATUS2=$?
echo "GPU1 queue exit code: $STATUS1"
echo "GPU2 queue exit code: $STATUS2"
[[ "$STATUS1" -eq 0 && "$STATUS2" -eq 0 ]]
