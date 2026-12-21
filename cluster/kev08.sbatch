#!/bin/bash
#SBATCH --job-name=kev08
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

cd ~/kev
export HF_HUB_OFFLINE=1
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1
nvidia-smi --query-gpu=name,memory.total --format=csv
~/.local/bin/uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b@v1.0 --port 8009 > ~/kev_server.log 2>&1 &
for i in $(seq 1 120); do curl -sf --noproxy '*' http://127.0.0.1:8009/v1/models > /dev/null && break; sleep 5; done
grep -E "fused|serving" ~/kev_server.log
~/.local/bin/uv run --extra serve python ~/somlogic/score_kev08.py && ~/.local/bin/uv run --extra serve python ~/somlogic/score_kev08_yaml.py
kill %1
