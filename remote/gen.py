"""Run one batch of chat generations with vLLM in a fresh process and write JSON.

Usage: python gen.py job.json out.json
job.json = {"model": path, "messages_list": [[{role, content}, ...], ...],
            "enable_thinking": bool, "sampling": {...SamplingParams kwargs...},
            "max_model_len": int, "dtype": "bfloat16"}
A fresh process per model guarantees one model on the GPU at a time and
identical settings for each paired comparison.
"""
import json, sys, time

def main():
    job = json.load(open(sys.argv[1]))
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(job["model"])
    prompts = [
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                enable_thinking=job["enable_thinking"])
        for m in job["messages_list"]
    ]
    llm = LLM(model=job["model"], dtype=job.get("dtype", "bfloat16"),
              max_model_len=job["max_model_len"], seed=job["sampling"].get("seed", 0),
              limit_mm_per_prompt={"image": 0, "video": 0}, gpu_memory_utilization=0.85)
    sp = SamplingParams(**job["sampling"])
    results = []
    for p in prompts:  # one at a time so wall time per prompt is meaningful
        t0 = time.time()
        o = llm.generate([p], sp, use_tqdm=False)[0].outputs[0]
        dt = time.time() - t0
        n = len(o.token_ids)
        results.append({"prompt": p, "text": o.text, "n_tokens": n,
                        "finish_reason": o.finish_reason, "seconds": round(dt, 2),
                        "tok_per_s": round(n / dt, 1) if dt else None})
    json.dump({"model": job["model"], "results": results}, open(sys.argv[2], "w"), indent=1)
    print("wrote", sys.argv[2])


if __name__ == "__main__":
    main()
