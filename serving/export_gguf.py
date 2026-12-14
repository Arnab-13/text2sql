"""
Merge a LoRA adapter into Qwen2.5-Coder-3B-Instruct and export a 4-bit GGUF for llama.cpp.
CPU only (a Kaggle notebook with the accelerator set to None). ~25-40 minutes.

  python export_gguf.py --hub_name text2sql-lora-d --adapter epoch-1 --gguf_repo text2sql-d-gguf --out_name text2sql-d

Steps: download adapter -> merge into the fp16 base -> convert to f16 GGUF (llama.cpp) -> build llama-quantize
       -> quantize to Q4_K_M -> upload only the Q4_K_M file to a Hugging Face model repo (private by default).
"""
import os, sys, shutil, argparse, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--hub_name", required=True, help="adapter repo name, e.g. text2sql-lora-d")
ap.add_argument("--adapter", default="epoch-1", help="folder inside the adapter repo")
ap.add_argument("--gguf_repo", required=True, help="name of the model repo that will hold the GGUF")
ap.add_argument("--out_name", default="text2sql-d", help="file prefix: <out_name>-Q4_K_M.gguf")
ap.add_argument("--work", default="/kaggle/temp/gguf_work", help="scratch folder (needs ~16 GB)")
ap.add_argument("--final", default="/kaggle/working", help="where the finished .gguf is also copied")
ap.add_argument("--public", action="store_true", help="make the GGUF repo public (read the Qwen license first)")
args = ap.parse_args()
sh = lambda cmd, **kw: subprocess.run(cmd, shell=True, check=True, **kw)
os.makedirs(args.work, exist_ok=True)

try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    token = os.environ.get("HF_TOKEN")
from huggingface_hub import HfApi, snapshot_download
api = HfApi(token=token)
user = api.whoami()["name"]
MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"

# 1) merge (fp32 on CPU for a clean merge, saved as fp16) -- same weights the evaluation used: fp16 base + adapter
merged = f"{args.work}/merged"
if not os.path.exists(f"{merged}/config.json"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    d = snapshot_download(f"{user}/{args.hub_name}", allow_patterns=f"{args.adapter}/*", token=token)
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, token=token)
    model = PeftModel.from_pretrained(base, os.path.join(d, args.adapter)).merge_and_unload()
    model.to(torch.float16).save_pretrained(merged, safe_serialization=True)
    AutoTokenizer.from_pretrained(MODEL_ID, token=token).save_pretrained(merged)
    del model, base
    print("merged ->", merged, flush=True)

# 2) llama.cpp: converter + quantizer
lc = f"{args.work}/llama.cpp"
if not os.path.exists(lc):
    sh(f"git clone --depth 1 https://github.com/ggml-org/llama.cpp {lc}")
sh("pip install -q gguf sentencepiece protobuf")
f16 = f"{args.work}/{args.out_name}-f16.gguf"
if not os.path.exists(f16):
    sh(f"python {lc}/convert_hf_to_gguf.py {merged} --outfile {f16} --outtype f16")
quant_bin = f"{lc}/build/bin/llama-quantize"
if not os.path.exists(quant_bin):
    sh(f"cd {lc} && cmake -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release > /dev/null "
       f"&& cmake --build build --target llama-quantize -j 4")
q4 = f"{args.work}/{args.out_name}-Q4_K_M.gguf"
if not os.path.exists(q4):
    sh(f"{quant_bin} {f16} {q4} Q4_K_M")
print("sizes (GB):", {os.path.basename(p): round(os.path.getsize(p) / 1e9, 2) for p in (f16, q4)}, flush=True)
shutil.copy(q4, args.final)

# 3) upload only the 4-bit file
repo = f"{user}/{args.gguf_repo}"
api.create_repo(repo, private=not args.public, exist_ok=True, repo_type="model")
readme = f"""---
base_model: {MODEL_ID}
license: other
license_name: qwen-research
tags: [text-to-sql, gguf, qlora, bird]
---
# {args.out_name} (GGUF Q4_K_M)
Qwen2.5-Coder-3B-Instruct fine-tuned with QLoRA for schema-aware Text-to-SQL on BIRD (adapter `{args.hub_name}/{args.adapter}`),
merged and quantized with llama.cpp. Built with Qwen: this derivative is subject to the Qwen Research License of the base model.
Prompt format: see `common/prompts.py` in the project repository. Execution accuracy on BIRD dev is reported in the project README.
"""
api.upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md", repo_id=repo)
api.upload_file(path_or_fileobj=q4, path_in_repo=os.path.basename(q4), repo_id=repo)
print(f"uploaded -> https://huggingface.co/{repo}  ({'public' if args.public else 'private'})", flush=True)
