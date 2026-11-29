#!/bin/bash
# Start one vLLM server per model plus the compare UI. Logs in ~/wsp/logs_serve/.
cd ~/wsp && source .venv/bin/activate && mkdir -p logs_serve
pkill -f "vllm serve" ; pkill -f "uvicorn app:app"; sleep 2
common="--dtype bfloat16 --max-model-len 34816 --gpu-memory-utilization 0.42 --limit-mm-per-prompt {\"image\":0,\"video\":0} --seed 0"
nohup vllm serve models/orig --served-model-name original --port 8001 $common > logs_serve/orig.log 2>&1 < /dev/null &
sleep 60  # stagger so both servers do not profile GPU memory at once
nohup vllm serve models/edit --served-model-name published_edit --port 8002 $common > logs_serve/edit.log 2>&1 < /dev/null &
nohup uvicorn app:app --host 127.0.0.1 --port 8000 > logs_serve/ui.log 2>&1 < /dev/null &
echo started
