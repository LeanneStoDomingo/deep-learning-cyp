#!/bin/bash
#BSUB -q gpuv100
#BSUB -J cyp_optuna
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 04:00
#BSUB -o outputs/optuna_%J.out
#BSUB -e outputs/optuna_%J.err
set -euo pipefail

# One Optuna worker. Submit with, for example:
#   bsub -env "STUDY=reg_regression, SPACE=reg, WORKER=1, TRIALS=4, EPOCHS=8" < optuna.sh
# STUDY: study name (workers sharing a name share one study)
# SPACE: base | reg | warmup      WORKER: id, sets the sampler seed
# TRIALS: trials for THIS worker  EPOCHS: epochs per trial
STUDY="${STUDY:?set STUDY, e.g. -env \"STUDY=reg_regression\"}"
SPACE="${SPACE:-reg}"
WORKER="${WORKER:-0}"
TRIALS="${TRIALS:-4}"
EPOCHS="${EPOCHS:-8}"
TASK="${TASK:-regression}"

# Submit from the project directory. The venv must exist BEFORE submitting.
cd "${LS_SUBCWD:?Submit using bsub from the project directory}"
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA-enabled PyTorch/GPU required"; print(torch.__version__, torch.version.cuda)'

for f in train val test; do
    [[ -f "data/$TASK/$f.csv" ]] || { echo "Missing data/$TASK/$f.csv; run prepare_data.sh first" >&2; exit 2; }
done

python -u optuna_search.py --study "$STUDY" --task "$TASK" --space "$SPACE" \
    --worker "$WORKER" --trials "$TRIALS" --epochs "$EPOCHS"
