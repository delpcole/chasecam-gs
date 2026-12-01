#!/usr/bin/env bash
# One-time setup on Ubuntu 22.04/24.04 (native or WSL2) with an NVIDIA GPU.
# Creates 3 conda envs + 1 uv venv, because the tools have incompatible pins:
#   chasecam-waymo  (TF 2.12 + Waymo SDK, Python 3.10)   -> stage 1
#   chasecam        (PyTorch + gsplat)                    -> stages 2, 3, 5 (driver), 6
#   chasecam-difix  (Difix3D requirements)                -> stage 4
#   third_party/seedvr2/.venv (SeedVR2 CLI)               -> stage 5 (worker)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found. Install the NVIDIA *Windows* driver (WSL) or Linux driver first."; exit 1; }
sudo apt-get update && sudo apt-get install -y ffmpeg git build-essential ninja-build curl

if ! command -v conda >/dev/null; then
  curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
  "$HOME/miniconda3/bin/conda" init bash
  echo "Conda installed. Open a new shell and re-run this script."; exit 0
fi
eval "$(conda shell.bash hook)"
mkdir -p third_party

# ---------------------------------------------------------------- stage 1: Waymo
conda create -y -n chasecam-waymo python=3.10
conda run -n chasecam-waymo pip install -r envs/requirements-waymo.txt
conda run -n chasecam-waymo pip install -e . --no-deps

# ---------------------------------------------------------------- stages 2/3/5/6: gsplat
conda create -y -n chasecam python=3.10
conda install -y -n chasecam -c "nvidia/label/cuda-12.4.1" cuda-toolkit   # nvcc for gsplat's CUDA kernels
conda run -n chasecam pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
# Prebuilt gsplat wheel if available, else build from source (takes ~10 min the first time).
conda run -n chasecam pip install gsplat==1.5.3 --index-url https://docs.gsplat.studio/whl/pt24cu124 \
  || conda run -n chasecam pip install gsplat==1.5.3
conda run -n chasecam pip install -r envs/requirements-gs.txt
conda run -n chasecam pip install -e . --no-deps
echo "Compiling/checking gsplat CUDA kernels..."
conda run -n chasecam python -c "import torch, gsplat; from gsplat import rasterization; \
m=torch.zeros(1,3,device='cuda'); q=torch.tensor([[1.,0,0,0]],device='cuda'); s=torch.ones(1,3,device='cuda')*.1; \
o=torch.ones(1,device='cuda'); c=torch.ones(1,3,device='cuda'); v=torch.eye(4,device='cuda')[None]; v[0,2,3]=3; \
K=torch.tensor([[[100.,0,32],[0,100,32],[0,0,1]]],device='cuda'); \
r,a,_=rasterization(m,q,s,o,c,v,K,64,64); print('gsplat OK', r.shape, torch.cuda.get_device_name())"

# ---------------------------------------------------------------- stage 4: Difix
[ -d third_party/Difix3D ] || git clone https://github.com/nv-tlabs/Difix3D.git third_party/Difix3D
conda create -y -n chasecam-difix python=3.10
conda run -n chasecam-difix pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
conda run -n chasecam-difix pip install -r third_party/Difix3D/requirements.txt
conda run -n chasecam-difix pip install pyyaml tqdm pillow
conda run -n chasecam-difix pip install -e . --no-deps

# ---------------------------------------------------------------- stage 5: SeedVR2
[ -d third_party/seedvr2 ] || git clone https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git third_party/seedvr2
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
( cd third_party/seedvr2 && uv venv --python 3.12 && \
  uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128 && \
  uv pip install --python .venv/bin/python -r requirements.txt && \
  .venv/bin/python inference_cli.py --help >/dev/null && echo "SeedVR2 CLI OK" )

echo
echo "All environments ready. Next: download a segment (scripts/download_segment.sh) and run scripts/run_all.sh"
