#!/usr/bin/env bash
# Drive the experiment on a Lambda GPU instance from your local machine.
#   ./run_lambda.sh setup     copy remote/ to the instance, install vLLM + models (~10 min)
#   ./run_lambda.sh notebook  build and execute the notebook on the GPU, then fetch it back
#   ./run_lambda.sh way1      run the short-vs-rich catalog comparison (needs `ui` running)
#   ./run_lambda.sh ui        start both vLLM servers + compare UI, open tunnel at localhost:8000
#   ./run_lambda.sh fetch     copy notebook and results/ back to this machine
#   ./run_lambda.sh status    GPU, running services, result files
# Settings come from .env (see .env.example). Nothing secret is printed.
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] || { echo "Missing .env: cp .env.example .env and fill it in"; exit 1; }
val() { grep -E "^$1 *=" .env | head -1 | cut -d= -f2- | sed 's/^ *//; s/ *$//'; }
IP=$(val LAMBDA_INSTANCE_IP); USER_=$(val LAMBDA_SSH_USER); USER_=${USER_:-ubuntu}
KEY=$(val LAMBDA_SSH_KEY); KEY=${KEY/#\~/$HOME}
[ -n "$IP" ] && [ -f "$KEY" ] || { echo "Set LAMBDA_INSTANCE_IP and LAMBDA_SSH_KEY in .env"; exit 1; }
SSH=(ssh -i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$USER_@$IP")
SCP=(scp -q -i "$KEY" -o IdentitiesOnly=yes)

push_code() { "${SSH[@]}" 'mkdir -p ~/wsp'; "${SCP[@]}" remote/*.py remote/*.sh remote/ui.html "$USER_@$IP:~/wsp/"; }
fetch() {
  mkdir -p results
  "${SCP[@]}" "$USER_@$IP:~/wsp/qwen_wsp_experiment.ipynb" . 2>/dev/null || true
  "${SCP[@]}" "$USER_@$IP:~/wsp/results/*" results/
  echo "fetched notebook and results/"
}

case "${1:-}" in
  setup)
    push_code
    "${SCP[@]}" remote/setup.sh "$USER_@$IP:~/setup.sh"
    "${SSH[@]}" 'bash ~/setup.sh > ~/setup.log 2>&1; tail -3 ~/setup.log; grep VERSIONS ~/setup.log'
    ;;
  notebook)
    push_code
    "${SSH[@]}" 'cd ~/wsp && source .venv/bin/activate && python build_nb.py && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 qwen_wsp_experiment.ipynb'
    fetch
    ;;
  way1)
    push_code
    "${SSH[@]}" 'cd ~/wsp && source .venv/bin/activate && python way1.py'
    fetch
    ;;
  ui)
    push_code
    "${SSH[@]}" '(bash ~/wsp/serve.sh > ~/wsp/serve_launch.log 2>&1 &)'
    echo "waiting for vLLM servers (2-4 min)..."
    until "${SSH[@]}" 'curl -sf localhost:8001/v1/models >/dev/null && curl -sf localhost:8002/v1/models >/dev/null && curl -sf localhost:8000/api/meta >/dev/null'; do sleep 15; done
    echo "UI ready: open http://localhost:8000 (Ctrl-C closes the tunnel; servers keep running)"
    ssh -i "$KEY" -o IdentitiesOnly=yes -N -L 8000:127.0.0.1:8000 "$USER_@$IP"
    ;;
  fetch) fetch ;;
  status)
    "${SSH[@]}" 'nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; for p in 8000 8001 8002; do printf "port %s: " $p; curl -s -o /dev/null -w "%{http_code}\n" localhost:$p/$([ $p = 8000 ] && echo api/meta || echo v1/models) || echo down; done; ls ~/wsp/results 2>/dev/null'
    ;;
  *) sed -n '2,9p' "$0"; exit 1 ;;
esac
