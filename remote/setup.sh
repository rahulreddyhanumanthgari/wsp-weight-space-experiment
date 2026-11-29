set -x
mkdir -p ~/wsp && cd ~/wsp
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "vllm==0.33.0" || uv pip install vllm
uv pip install "math-verify==0.9.0" safetensors huggingface_hub jupyter nbconvert ipykernel pandas
python -c "import vllm,torch,transformers;print('VERSIONS',vllm.__version__,torch.__version__,transformers.__version__,torch.cuda.is_available())"
mkdir -p models
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir models/orig || hf download Qwen/Qwen3.5-0.8B --local-dir models/orig
hf download RikiyaT/Qwen3.5-0.8B-weight-space-programming --local-dir models/edit --exclude "eval/*"
git clone --depth 1 https://github.com/RikiyaT/lm_understand-logs logs
du -sh models/* logs
echo SETUP_DONE
