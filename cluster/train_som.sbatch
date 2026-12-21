#!/bin/bash
#SBATCH --job-name=som
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

module load miniconda3/25.9.1
eval "$(conda shell.bash hook)"
conda activate ~/somlogic/env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd ~/somlogic
nvidia-smi
python train_som.py --micro 4 --accum 8 "$@"
