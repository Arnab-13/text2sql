"""
How much accuracy does 4-bit quantization cost? Re-answer the first N BIRD dev questions with the GGUF on CPU,
using the exact System D retrieval prompts, and compare with the fp16 System D results on the same questions.
CPU only, roughly 20-40 s per question on 4 cores.

  python check_gguf.py --gguf /kaggle/working/text2sql-d-Q4_K_M.gguf --dev_db_root R \
      --prompts results/c_dev_full_prompts.json --fp16_results d_dev_full_results.json --n 100
"""
import os, sys, json, time, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "eval"))
from common.prompts import extract_sql
from harness import score_dataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True); ap.add_argument("--dev_db_root", required=True)
    ap.add_argument("--dev_json", required=True); ap.add_argument("--prompts", required=True)
    ap.add_argument("--fp16_results", required=True); ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="/kaggle/working/gguf_check.json")
    a = ap.parse_args()
    from llama_cpp import Llama
    llm = Llama(model_path=a.gguf, n_ctx=4096, n_threads=os.cpu_count() or 2, verbose=False)
    prompts = json.load(open(a.prompts))
    ref = {e["question_id"]: e for e in json.load(open(a.fp16_results))["per_example"]}
    dev = sorted(json.load(open(a.dev_json)), key=lambda e: e["question_id"])
    dev = dev[::max(1, len(dev) // a.n)][:a.n]
    examples, t0 = [], time.time()
    for i, ex in enumerate(dev, 1):
        out = llm.create_chat_completion(messages=[{"role": "user", "content": prompts[str(ex["question_id"])]}],
                                         temperature=0.0, max_tokens=400)
        examples.append({"question_id": ex["question_id"], "id": ex["question_id"], "db_id": ex["db_id"],
                         "difficulty": ex.get("difficulty"), "gold_sql": ex["SQL"],
                         "pred_sql": extract_sql(out["choices"][0]["message"]["content"])})
        if i % 10 == 0:
            print(f"{i}/{len(dev)}  {time.time()-t0:.0f}s", flush=True)
    res = score_dataset(examples, a.dev_db_root, timeout=30, n_workers=2)
    ids = [e["question_id"] for e in res["per_example"] if e["gold_valid"] and e["question_id"] in ref]
    q = {e["question_id"]: e["correct"] for e in res["per_example"]}
    f = {i: ref[i]["correct"] for i in ids}
    print(f"\n[GGUF Q4_K_M] EX {sum(q[i] for i in ids)/len(ids):.3f} | fp16 System D on the same {len(ids)} questions "
          f"EX {sum(f.values())/len(ids):.3f} | answers that changed: {sum(q[i] != f[i] for i in ids)}")
    json.dump(res, open(a.out, "w"))

if __name__ == "__main__":
    main()
