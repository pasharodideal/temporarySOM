#!/bin/bash
#SBATCH --job-name=kev-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

cd ~/kev
export HF_HUB_OFFLINE=1
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1
nvidia-smi --query-gpu=name,memory.total --format=csv
~/.local/bin/uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b@v1.0 --port 8009 > ~/kev_server.log 2>&1 &
for i in $(seq 1 60); do curl -sf --noproxy '*' http://127.0.0.1:8009/v1/models > /dev/null && break; sleep 5; done
curl -sf --noproxy "*" http://127.0.0.1:8009/v1/models > /dev/null && echo "server ready after about $((i * 5)) s" || echo "server NOT ready"
tail -5 ~/kev_server.log
curl -s --noproxy '*' http://127.0.0.1:8009/v1/models | head -c 600; echo
curl -s --noproxy '*' http://127.0.0.1:8009/v1/systemone -H 'content-type: application/json' -d '{"state": "If we allow students to retake one exam, soon they will demand to retake every exam, and grades will mean nothing.", "model": "kev-latest", "questions": {"fallacy": {"type": "noul", "instructions": "Does the text contain a fallacy?", "criteria": {"true": "The text contains a fallacy.", "false": "The text contains no fallacy."}}, "type": {"type": "choice", "instructions": "Which fallacy does the text contain?", "criteria": {"slippery_slope": "A chain of unjustified consequences.", "ad_hominem": "Attacking the person instead of the argument.", "none": "The text contains no known fallacy."}}}}'
echo
kill %1
