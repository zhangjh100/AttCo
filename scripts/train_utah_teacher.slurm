#!/usr/bin/env bash
#SBATCH --job-name=utah-dispatch
#SBATCH --partition=phys_hq
#SBATCH --account=phys_hq_teacher
#SBATCH --qos=gpu_xl_2
#SBATCH --time=0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --output=utah-dispatch-%j.log

set -euo pipefail

# Submit from the AttCo project directory.
export PROJECT_DIR="$SLURM_SUBMIT_DIR"
cd "$PROJECT_DIR"
if [[ ! -f scripts/train_utah_cached_gpu.sh ]]; then
    echo "Submit from the AttCo project directory containing scripts/train_utah_cached_gpu.sh." >&2
    exit 2
fi

# The GPU steps attach to the two existing GPU allocations, not to this CPU job.
for var in ${!SLURM_@}; do
    unset "$var"
done

exec bash scripts/train_utah_cached_gpu.sh "$@"
