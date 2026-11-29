# Qwen weight-space programming experiment

Can we see exactly which weights changed in a model, and what difference that makes to its answers?

We compare `Qwen/Qwen3.5-0.8B` (original) with `RikiyaT/Qwen3.5-0.8B-weight-space-programming` (the **published edit** from the [weight-space programming post](https://rikiyat.github.io/blog/weight-space-programming/)), then test both on a small lab-test lookup task ("Test Finder") using three Labcorp CBC records. The full brief is in [`context.txt`](context.txt).

## Results so far

| Step | Finding |
|---|---|
| 2. Weight diff | Only 2 tensors differ: `layers.15.mlp.down_proj.weight` and `layers.19.mlp.down_proj.weight`, 64 columns each (~130k weights). sha256 matches the model card. |
| 3. Exp 8 math prompt | Original loops and hits the 32,768-token limit with no answer. Published edit finishes with the correct answer (0). One sampled prompt: shows the mechanism, not the benchmark score. |
| 4. Test Finder (short records) | Both models 3/5. Both pick 005013 for "CBC with differential and reflex to smear" (expected 005009) and pick a code for bare "CBC" instead of clarifying. |
| Way 1: rich records | Same models and prompt, catalog records filled with facts from Labcorp's test pages: the original matches Labcorp's own AI Test Finder on **12/12** questions (7/12 with short records). See `results/way1.csv`, `results/labcorp_reference.csv`. |
| Step 5: own weight edit | **Not done yet.** Target: fix the reflex-to-smear error with the short records through weights alone. |

## Layout

```
context.txt                 the experiment brief
qwen_wsp_experiment.ipynb   executed notebook (steps 1-5 gate), outputs included
run_lambda.sh               one command per stage on a Lambda GPU (reads .env)
remote/                     code that runs ON the GPU machine (copied to ~/wsp/)
  setup.sh                  venv, vLLM 0.33.0, transformers 5.20.2, both checkpoints, authors' logs
  build_nb.py               generates the notebook
  gen.py                    one vLLM generation job in a fresh process (one model on the GPU at a time)
  way1.py                   short vs rich catalog comparison (uses the running vLLM servers)
  serve.sh, app.py, ui.html two vLLM servers + FastAPI compare UI
results/                    CSV/JSON outputs fetched back from the GPU
labcorp_check/              Playwright scripts + screenshots of Labcorp's Test Finder answers
wsp_plan_diagram.html       interactive plan diagram
```

## Run it on a new machine

Needs: a Lambda (or any CUDA) instance with a bf16 GPU (A10/A6000/A100/H100), SSH access, ~10 GB disk.

```bash
git clone https://github.com/rahulreddyhanumanthgari/wsp-weight-space-experiment.git
cd wsp-weight-space-experiment
cp .env.example .env            # fill LAMBDA_INSTANCE_IP and LAMBDA_SSH_KEY
./run_lambda.sh setup           # ~10 min: env + models
./run_lambda.sh notebook        # ~10 min: weight diff, math demo (2 x 32k tokens), Test Finder; fetched back
./run_lambda.sh ui              # opens http://localhost:8000 via SSH tunnel
./run_lambda.sh way1            # with the UI servers running: short vs rich records
```

Labcorp reference (runs locally, headless Chrome): `cd labcorp_check && uv run --with playwright python ask.py`

**Terminate the Lambda instance when done**: it bills until terminated.

## Notes

- Versions match the authors: vLLM 0.33.0, transformers 5.20.2, bf16, their Exp 8 sampling settings (temp 0.6, top_p 0.95, top_k 20, presence_penalty 1.5, 32k tokens, seed 0).
- Test Finder runs use greedy decoding, thinking off, a fresh conversation per question.
- Labcorp catalog facts were checked against labcorp.com on 2026-11-28. Check Labcorp's terms before scraping at scale.
