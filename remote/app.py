"""WSP compare UI: one click sends the same prompt to every model and grades the answers.

Models are vLLM OpenAI-compatible servers listed in MODELS; add our own edited
checkpoint later by appending one entry. Run: uvicorn app:app --port 8000
"""
import csv, json, re, time
from pathlib import Path
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from math_verify import parse, verify

ROOT = Path.home() / "wsp"
MODELS = {  # key -> (label, vLLM base url, served model name)
    "original": ("Original · Qwen3.5-0.8B", "http://127.0.0.1:8001/v1", "original"),
    "published_edit": ("Published edit · layers 15 + 19", "http://127.0.0.1:8002/v1", "published_edit"),
}

CATALOG = [("005009", "CBC with differential, with reflex to peripheral smear review"),
           ("028142", "CBC without differential"),
           ("005013", "CBC with differential and platelets, including the neutrophil-to-lymphocyte ratio (NLR)")]
INSTR = ("Use the supplied catalog records. For a specific match, return its six-digit code. "
         "If several records match, ask one short clarifying question.")
SYSTEM = "Catalog records:\n" + "\n".join(f"{c} | {d}" for c, d in CATALOG) + "\n\n" + INSTR
Q1 = "What is the code for a CBC without differential?"
TF = dict(temperature=0.0, max_tokens=256, seed=0)
OPEN = dict(temperature=0.0, max_tokens=1024, seed=0)  # custom open questions: no catalog, room for an overview
ex = json.load(open(ROOT / "results/exp8_example.json"))
MATH = dict(temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=32768, seed=0)

CASES = [
    {"id": "tf1", "group": "Test Finder", "title": "CBC without differential", "q": Q1, "expected": "028142", "kind": "code"},
    {"id": "tf2", "group": "Test Finder", "title": "CBC with diff + reflex to smear",
     "q": "I need a CBC with differential and reflex to peripheral smear review.", "expected": "005009", "kind": "code"},
    {"id": "tf3", "group": "Test Finder", "title": "Which CBC reports the NLR?", "q": "Which CBC explicitly reports the NLR?", "expected": "005013", "kind": "code"},
    {"id": "tf4", "group": "Test Finder", "title": "Bare “CBC” (should clarify)", "q": "CBC", "expected": "clarify", "kind": "clarify"},
    {"id": "tf5", "group": "Test Finder", "title": "Follow-up: which has NLR?", "q": "Actually, which one includes the neutrophil-to-lymphocyte ratio?",
     "expected": "005013", "kind": "code", "prior": [{"role": "user", "content": Q1}, {"role": "assistant", "content": "028142"}]},
    {"id": "math", "group": "Experiment 8 math", "title": f"{ex['id']} (thinking on, 32k)", "q": ex["user_message"],
     "expected": ex["expected"], "kind": "math"},
]
BY_ID = {c["id"]: c for c in CASES}


CUSTOM = {"id": "custom", "group": "Custom", "title": "Custom question", "q": "", "expected": None, "kind": "custom"}


def messages(c, q=None, catalog=False):
    if c["kind"] == "custom":
        return ([{"role": "system", "content": SYSTEM}] if catalog else []) + [{"role": "user", "content": q}]
    if c["kind"] == "math":
        return [{"role": "user", "content": c["q"]}]
    return [{"role": "system", "content": SYSTEM}, *c.get("prior", []), {"role": "user", "content": q or c["q"]}]


def last_boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(t) and d:
        d += {"{": 1, "}": -1}.get(t[j], 0); j += 1
    return t[i + 7:j - 1] if d == 0 else None


def grade(c, text, finish):
    if c["kind"] == "math":
        ans = last_boxed(text.split("</think>")[-1]) or last_boxed(text)
        if not ans:
            why = "No \\boxed{} answer. " + ("Hit the token limit while still thinking (looping)." if finish == "length" else "Stopped without answering.")
            return {"verdict": "FAIL", "answer": None, "why": why}
        ok = verify(parse(f"${c['expected']}$"), parse(f"${ans}$"))
        return {"verdict": "PASS" if ok else "FAIL", "answer": ans,
                "why": f"Final boxed answer {ans} {'matches' if ok else 'does not match'} expected {c['expected']}."}
    codes = sorted(set(re.findall(r"(?<!\d)\d{6}(?!\d)", text)))
    if c["kind"] == "clarify":
        if "?" in text and not codes:
            return {"verdict": "REVIEW", "answer": "question asked", "why": "Asked a question with no code: check the wording by hand."}
        return {"verdict": "FAIL", "answer": ", ".join(codes) or None,
                "why": f"Expected a clarifying question; it gave code(s) {', '.join(codes)} instead." if codes else "Expected a clarifying question; none asked."}
    if codes == [c["expected"]]:
        return {"verdict": "PASS", "answer": codes[0], "why": f"Returned only the correct code {c['expected']}."}
    if not codes:
        return {"verdict": "FAIL", "answer": None, "why": "No six-digit code in the answer."}
    wrong = [x for x in codes if x != c["expected"]]
    desc = {k: v for k, v in CATALOG}
    return {"verdict": "FAIL", "answer": ", ".join(codes),
            "why": f"Expected {c['expected']} ({desc.get(c['expected'], '')}); got {', '.join(wrong)} ({'; '.join(desc.get(w, '?') for w in wrong)})."}


app = FastAPI()


@app.get("/")
def index():
    return FileResponse(ROOT / "ui.html")


@app.get("/api/meta")
def meta():
    diff = list(csv.DictReader(open(ROOT / "results/weight_diff.csv")))
    return {"models": {k: v[0] for k, v in MODELS.items()}, "cases": CASES, "catalog": CATALOG,
            "system": SYSTEM, "diff": diff, "settings": {"test_finder": TF, "math": MATH, "open": OPEN}}


@app.get("/api/run")
async def run(case: str, model: str, q: str | None = None, catalog: bool = False):
    if model not in MODELS or (case not in BY_ID and case != "custom") or (case == "custom" and not q):
        raise HTTPException(404)
    c = CUSTOM if case == "custom" else BY_ID[case]
    _, base, name = MODELS[model]
    s = MATH if c["kind"] == "math" else OPEN if c["kind"] == "custom" and not catalog else TF
    body = {"model": name, "messages": messages(c, q, catalog), "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": c["kind"] == "math"}, **s}

    async def events():
        t0, text, finish, ntok, ttft = time.perf_counter(), "", None, 0, None
        try:
            async with httpx.AsyncClient(timeout=None) as cl:
                async with cl.stream("POST", f"{base}/chat/completions", json=body) as r:
                    if r.status_code != 200:
                        yield f"data: {json.dumps({'error': f'vLLM HTTP {r.status_code}: ' + (await r.aread()).decode()[:300]})}\n\n"; return
                    async for line in r.aiter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        d = json.loads(line[6:])
                        if d.get("usage"): ntok = d["usage"]["completion_tokens"]
                        for ch in d.get("choices", []):
                            delta = ch["delta"].get("content") or ch["delta"].get("reasoning_content") or ch["delta"].get("reasoning") or ""
                            if delta:
                                if ttft is None: ttft = time.perf_counter() - t0
                                text += delta
                                yield f"data: {json.dumps({'t': delta})}\n\n"
                            finish = ch.get("finish_reason") or finish
        except Exception as e:  # surface server errors in the UI rather than hanging
            yield f"data: {json.dumps({'error': str(e)})}\n\n"; return
        dt = time.perf_counter() - t0
        gen = dt - (ttft or 0)  # decode time after the first token
        if case == "custom":
            g = {"verdict": "—", "answer": None, "why": "Custom question: no answer key." + (" Check it against the catalog." if catalog else "")}
        else:
            g = grade(c, text, finish)
        yield f"data: {json.dumps({'done': True, 'finish': finish, 'tokens': ntok, 'seconds': round(dt, 2), 'ttft': round(ttft, 3) if ttft is not None else None, 'tps': round(ntok / gen, 1) if gen > 0 and ntok else None, **g})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
