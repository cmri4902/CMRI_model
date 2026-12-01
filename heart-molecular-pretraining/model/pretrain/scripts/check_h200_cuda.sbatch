#!/bin/bash
#SBATCH --job-name=cmri-model-cuda-check
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=00:10:00
#SBATCH --output=/project/yli4/ypan/heart_pilot_logs/cuda-%j.out
#SBATCH --error=/project/yli4/ypan/heart_pilot_logs/cuda-%j.err

# NODE SELECTION: deliberately unpinned.
#   This is the node-HEALTH PROBE -- the job whose failure on cmri-gpu04 and
#   success on cmri-gpu05 established the default node used elsewhere. It must
#   stay able to target ANY node, so it carries no #SBATCH --nodelist. Probe a
#   specific node from the command line:
#       sbatch --nodelist=cmri-gpu04 scripts/check_h200_cuda.sbatch
#       sbatch --nodelist=cmri-gpu05 scripts/check_h200_cuda.sbatch
#   Production GPU jobs get their node from scripts/cmri_gpu_node.sh instead
#   (default cmri-gpu05).

set -euo pipefail

echo "HOST=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

nvidia-smi || true

/home/ypan/.conda/envs/heart_gpu/bin/python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

torch.cuda.init()
print("GPU:", torch.cuda.get_device_name(0))

x = torch.ones(4, device="cuda")
print("CUDA tensor:", x)
PY
