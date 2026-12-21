#!/bin/bash
#SBATCH --job-name=som-test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

module load miniconda3/25.9.1
eval "$(conda shell.bash hook)"
conda activate ~/somlogic/env
cd ~/somlogic
python score_test.py
