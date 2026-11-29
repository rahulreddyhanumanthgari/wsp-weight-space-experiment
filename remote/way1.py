"""Way 1: does richer catalog information fix the CBC mistakes without touching weights?

Same models, same instruction, same greedy decoding. Only the catalog records change:
'short' = the one-line records from context.txt, 'rich' = details from Labcorp's own test pages.
Runs against the vLLM servers already up on ports 8001/8002. Writes results/way1.csv and .json.
"""
import csv, json, re
from pathlib import Path
import httpx

ROOT = Path.home() / "wsp"
MODELS = {"original": ("http://127.0.0.1:8001/v1", "original"),
          "published_edit": ("http://127.0.0.1:8002/v1", "published_edit")}
INSTR = ("Use the supplied catalog records. For a specific match, return its six-digit code. "
         "If several records match, ask one short clarifying question.")
SHORT = [("005009", "CBC with differential, with reflex to peripheral smear review"),
         ("028142", "CBC without differential"),
         ("005013", "CBC with differential and platelets, including the neutrophil-to-lymphocyte ratio (NLR)")]
# Every fact below is from the Labcorp test page for that code (checked 2026-11-28).
RICH = [
    ("005009", "Official name: Complete Blood Count (CBC) With Differential, Reflex to Peripheral Smear Review. "
               "CPT 85025. Includes: hematocrit, hemoglobin, MCV, MCH, MCHC, RDW, percentage and absolute differential "
               "counts, platelet count, RBC, WBC. Reflex: a peripheral smear is made and reviewed when analyzer flags "
               "and rules detect specific morphologic abnormalities. NLR is not part of this test."),
    ("028142", "Official name: Complete Blood Count (CBC) Without Differential. Synonym: Hemogram. CPT 85027. "
               "Includes: hematocrit, hemoglobin, MCH, MCHC, MCV, RDW, RBC, platelet count, WBC. No differential."),
    ("005013", "Official name: Neutrophil to Lymphocyte Ratio (NLR), Complete Blood Count (CBC) With Differential and "
               "Platelet. Synonym: CBC/D/Plt+NLR. CPT 85025. CBC with differential and platelets plus the calculated NLR "
               "(absolute neutrophil count divided by absolute lymphocyte count)."),
]
Q1 = "What is the code for a CBC without differential?"
CASES = [  # set: 'practice' = the five from context.txt, 'new' = phrasings not used before
    ("practice", Q1, "028142", []),
    ("practice", "I need a CBC with differential and reflex to peripheral smear review.", "005009", []),
    ("practice", "Which CBC explicitly reports the NLR?", "005013", []),
    ("practice", "CBC", "clarify", []),
    ("practice", "Actually, which one includes the neutrophil-to-lymphocyte ratio?", "005013",
     [{"role": "user", "content": Q1}, {"role": "assistant", "content": "028142"}]),
    ("new", "Order code for a CBC w/ diff that reflexes to a smear review?", "005009", []),
    ("new", "CBC with differential, reflex to smear, please.", "005009", []),
    ("new", "Hemogram", "028142", []),
    ("new", "Blood count, no diff.", "028142", []),
    ("new", "Which test divides absolute neutrophils by absolute lymphocytes?", "005013", []),
    ("new", "CBC/D/Plt+NLR", "005013", []),
    ("new", "I need a complete blood count with differential.", "clarify", []),
]


def system(cat):
    return "Catalog records:\n" + "\n".join(f"{c} | {d}" for c, d in cat) + "\n\n" + INSTR


def grade(exp, text):
    codes = sorted(set(re.findall(r"(?<!\d)\d{6}(?!\d)", text)))
    if exp == "clarify":  # a question that offers the options is a valid clarification
        return ("PASS" if "?" in text and len(codes) != 1 else "FAIL"), codes
    return ("PASS" if codes == [exp] else "FAIL"), codes


rows = []
with httpx.Client(timeout=120) as cl:
    for catname, cat in (("short", SHORT), ("rich", RICH)):
        for model, (base, name) in MODELS.items():
            for s, q, exp, prior in CASES:
                msgs = [{"role": "system", "content": system(cat)}, *prior, {"role": "user", "content": q}]
                r = cl.post(f"{base}/chat/completions", json={"model": name, "messages": msgs, "temperature": 0.0,
                            "max_tokens": 256, "seed": 0, "chat_template_kwargs": {"enable_thinking": False}}).json()
                text = r["choices"][0]["message"]["content"].strip()
                v, codes = grade(exp, text)
                rows.append({"catalog": catname, "model": model, "set": s, "question": q, "expected": exp,
                             "codes": " ".join(codes), "result": v, "answer": text})
w = csv.DictWriter(open(ROOT / "results/way1.csv", "w"), fieldnames=list(rows[0]))
w.writeheader(); w.writerows(rows)
json.dump({"short": system(SHORT), "rich": system(RICH)}, open(ROOT / "results/way1_prompts.json", "w"), indent=1)
for catname in ("short", "rich"):
    for model in MODELS:
        for s in ("practice", "new"):
            sub = [r for r in rows if r["catalog"] == catname and r["model"] == model and r["set"] == s]
            print(f"{catname:5s} {model:15s} {s:8s} {sum(r['result'] == 'PASS' for r in sub)}/{len(sub)}")
print()
for r in rows:
    if r["model"] == "original":
        print(f"{r['catalog']:5s} {r['result']:4s} exp={r['expected']:7s} got=[{r['codes']}] | {r['question'][:60]} | {r['answer'][:110]!r}")
