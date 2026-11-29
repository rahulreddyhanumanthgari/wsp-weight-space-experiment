"""Build qwen_wsp_experiment.ipynb from the cell sources below."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Qwen weight-space programming: first notebook experiment

Question: can we see exactly which weights changed, and what difference that makes to Qwen's answers?

* Original: `Qwen/Qwen3.5-0.8B`
* Published edit: `RikiyaT/Qwen3.5-0.8B-weight-space-programming` (labelled **published edit** below)

Generation runs through vLLM in a fresh subprocess per model (`gen.py`), so only one model is on the GPU at a time and both models get identical tokenizer, chat template, dtype and sampling settings.
""")

code(r"""
import json, os, re, glob, subprocess, sys, time, hashlib, platform
from pathlib import Path
import torch, transformers, vllm, pandas as pd
from huggingface_hub import HfApi

ROOT = Path.home() / "wsp"
MODELS = {"original": ROOT / "models/orig", "published edit": ROOT / "models/edit"}
REPOS = {"original": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
         "published edit": ("RikiyaT/Qwen3.5-0.8B-weight-space-programming", "main")}
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
DEVIATIONS = []

api = HfApi()
for k, (repo, rev) in REPOS.items():
    print(f"{k:15s} {repo} @ {api.model_info(repo, revision=rev).sha}")
print("python", platform.python_version(), "| torch", torch.__version__, "| transformers", transformers.__version__, "| vllm", vllm.__version__)
print("device", torch.cuda.get_device_name(0), "| CUDA", torch.version.cuda)
print("generation dtype: bfloat16 (checkpoint dtype); weight comparison uses the stored dtype")
pd.set_option("display.max_colwidth", 200)
""")

md(r"""
## 2. Make the weight edit visible (published edit)

Compare the saved tensors by name on CPU, one tensor at a time. Keys, shapes and dtypes are checked before values. Differences are computed in float32 from the stored bf16 values.
""")

code(r"""
from safetensors import safe_open

def tensor_index(d):
    idx = {}
    for f in sorted(glob.glob(str(d / "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                idx[k] = f
    return idx

ia, ib = tensor_index(MODELS["original"]), tensor_index(MODELS["published edit"])
ka, kb = set(ia), set(ib)
print("tensors: original", len(ka), "| published edit", len(kb))
print("only in original:", sorted(ka - kb)[:10], "| only in published edit:", sorted(kb - ka)[:10])

rows, total, changed_total, lm_total, lm_changed = [], 0, 0, 0, 0
mismatch = []
for k in sorted(ka & kb):
    with safe_open(ia[k], "pt") as h: a = h.get_tensor(k)
    with safe_open(ib[k], "pt") as h: b = h.get_tensor(k)
    if a.shape != b.shape or a.dtype != b.dtype:
        mismatch.append((k, a.shape, b.shape, a.dtype, b.dtype)); continue
    n = a.numel(); total += n
    is_lm = "language_model" in k or not ("visual" in k or "vision" in k)
    lm_total += n if is_lm else 0
    if not torch.equal(a, b):
        d = b.float() - a.float()
        nz = (a != b)
        c = int(nz.sum()); changed_total += c; lm_changed += c if is_lm else 0
        cols = int(nz.any(dim=0).sum()) if d.dim() == 2 else None
        rank = int(torch.linalg.matrix_rank(d)) if d.dim() == 2 else None
        rows.append({"tensor": k, "shape": tuple(a.shape), "dtype": str(a.dtype), "changed elements": c,
                     "max |diff|": float(d.abs().max()), "changed columns": cols, "rank of diff": rank,
                     "sha256 (edited bytes)": hashlib.sha256(b.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:12]})
    del a, b
print("shape/dtype mismatches:", mismatch)
diff_df = pd.DataFrame(rows); display(diff_df)
cfg = json.load(open(MODELS["original"] / "config.json"))
tie = cfg.get("tie_word_embeddings", cfg.get("text_config", {}).get("tie_word_embeddings"))
print(f"label: published edit | compared elements: {total:,} | changed: {changed_total:,} ({changed_total/total:.6%})")
print(f"language-model tensors only: {lm_changed:,} of {lm_total:,} ({lm_changed/lm_total:.6%})")
print(f"tie_word_embeddings={tie}: tied tensors are stored once in safetensors, so each stored tensor is counted once")
diff_df.to_csv(OUT / "weight_diff.csv", index=False)
""")

md(r"""
## 3. One example from Experiment 8

One public practice problem from the authors' `exp8_math/practice/math_train.jsonl`, chosen by a fixed rule (first problem with an integer answer and a problem under 300 characters). Thinking enabled, authors' sampling settings, seed reset (seed=0) before each run.
""")

code(r"""
PRACTICE = ROOT / "logs/exp8_math/practice/math_train.jsonl"
recs = [json.loads(l) for l in open(PRACTICE)]
ex = next(r for r in recs if re.fullmatch(r"-?\d+", str(r["answer"]).strip()) and len(r["problem"]) < 300)
SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
MATH_SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=32768, seed=0, n=1)
example = {"id": ex.get("id"), "source": f"{PRACTICE.relative_to(ROOT)} ({ex.get('source')})",
           "problem": ex["problem"], "expected": str(ex["answer"]), "sampling": MATH_SAMPLING,
           "user_message": ex["problem"] + "\n" + SUFFIX}
json.dump(example, open(OUT / "exp8_example.json", "w"), indent=1)
print(json.dumps({k: v for k, v in example.items() if k != "user_message"}, indent=1))
""")

code(r"""
def run(model_key, messages_list, enable_thinking, sampling, max_model_len, tag):
    job = {"model": str(MODELS[model_key]) if model_key in MODELS else model_key, "messages_list": messages_list,
           "enable_thinking": enable_thinking, "sampling": sampling, "max_model_len": max_model_len, "dtype": "bfloat16"}
    jp, op = OUT / f"job_{tag}.json", OUT / f"out_{tag}.json"
    json.dump(job, open(jp, "w"))
    r = subprocess.run([sys.executable, str(ROOT / "gen.py"), str(jp), str(op)], capture_output=True, text=True)
    if r.returncode: print(r.stderr[-3000:]); raise RuntimeError(f"generation failed for {tag}")
    return json.load(open(op))["results"]

def last_boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0: return None
    j, depth = i + 7, 1
    while j < len(t) and depth:
        depth += {"{": 1, "}": -1}.get(t[j], 0); j += 1
    return t[i + 7:j - 1] if depth == 0 else None

from math_verify import parse, verify
math_rows = []
for key in MODELS:
    r = run(key, [[{"role": "user", "content": example["user_message"]}]], True, MATH_SAMPLING, 34816, f"math_{key.replace(' ', '_')}")[0]
    ans = last_boxed(r["text"].split("</think>")[-1]) or last_boxed(r["text"])
    ok = bool(ans) and verify(parse("$" + example["expected"] + "$"), parse("$" + ans + "$"))
    math_rows.append({"model": key, "final answer": ans, "expected": example["expected"], "correct": ok,
                      "generated tokens": r["n_tokens"], "stop": "normal" if r["finish_reason"] == "stop" else f"limit ({r['finish_reason']})",
                      "seconds": r["seconds"], "tok/s": r["tok_per_s"]})
math_df = pd.DataFrame(math_rows); display(math_df)
math_df.to_csv(OUT / "exp8_result.csv", index=False)
print("Note: one sampled prompt shows the mechanics only; it cannot reproduce the paper's benchmark score.")
""")

md(r"""
## 4. Small Test Finder transfer check

The same system prompt (catalog records and instruction) for both models, greedy decoding, thinking off, a fresh conversation per question. The follow-up gets the same fixed prior exchange on both models. Codes are six-character strings.
""")

code(r"""
CATALOG = [("005009", "CBC with differential, with reflex to peripheral smear review"),
           ("028142", "CBC without differential"),
           ("005013", "CBC with differential and platelets, including the neutrophil-to-lymphocyte ratio (NLR)")]
INSTR = ("Use the supplied catalog records. For a specific match, return its six-digit code. "
         "If several records match, ask one short clarifying question.")
SYSTEM = "Catalog records:\n" + "\n".join(f"{c} | {d}" for c, d in CATALOG) + "\n\n" + INSTR
Q1 = "What is the code for a CBC without differential?"
CASES = [
    {"q": Q1, "expected": "028142", "kind": "specific", "prior": []},
    {"q": "I need a CBC with differential and reflex to peripheral smear review.", "expected": "005009", "kind": "specific", "prior": []},
    {"q": "Which CBC explicitly reports the NLR?", "expected": "005013", "kind": "specific", "prior": []},
    {"q": "CBC", "expected": "clarify", "kind": "clarify", "prior": []},
    {"q": "Actually, which one includes the neutrophil-to-lymphocyte ratio?", "expected": "005013", "kind": "follow-up",
     "prior": [{"role": "user", "content": Q1}, {"role": "assistant", "content": "028142"}]},
]
TF_SAMPLING = dict(temperature=0.0, max_tokens=256, seed=0, n=1)

def msgs(c): return [{"role": "system", "content": SYSTEM}, *c["prior"], {"role": "user", "content": c["q"]}]
def grade(c, text):
    codes = set(re.findall(r"(?<!\d)\d{6}(?!\d)", text))
    if c["expected"] == "clarify":
        return ("review" if "?" in text else "FAIL") + (f" (codes given: {sorted(codes)})" if codes else "")
    return "PASS" if codes == {c["expected"]} else "FAIL"

def test_finder(model_key, cases, tag):
    outs = run(model_key, [msgs(c) for c in cases], False, TF_SAMPLING, 4096, tag)
    return [o["text"].strip() for o in outs]

tf = {k: test_finder(k, CASES, f"tf_{k.replace(' ', '_')}") for k in MODELS}
tf_df = pd.DataFrame([{"question": c["q"] + (" [follow-up]" if c["prior"] else ""), "expected": c["expected"],
                       "original": tf["original"][i], "original result": grade(c, tf["original"][i]),
                       "published edit": tf["published edit"][i], "published edit result": grade(c, tf["published edit"][i])}
                      for i, c in enumerate(CASES)])
display(tf_df); tf_df.to_csv(OUT / "test_finder.csv", index=False)
print("Clarification text, for manual review:")
for k in MODELS: print(f"  {k}: {tf[k][3]!r}")
""")

md(r"""
## 5. Decide whether to try our own edit

The gate is mechanical: an own edit is attempted only if the original model fails a specific question. Otherwise this notebook finishes with the published-edit demonstration.
""")

code(r"""
fails = [CASES[i]["q"] for i in range(len(CASES)) if CASES[i]["kind"] != "clarify" and tf_df.loc[i, "original result"] == "FAIL"]
print("original-model failures on specific questions:", fails or "none")
print("DECISION:", "candidate for own edit: confirm on another phrasing first" if fails else
      "baseline already handles the CBC examples; no own edit attempted")
json.dump({"failures": fails, "deviations": DEVIATIONS}, open(OUT / "gate.json", "w"), indent=1)
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "qwen_wsp_experiment.ipynb")
print("built")
