"""Quick environment check before first run.  Usage: python scripts/check_env.py   (exit code 1 if something required is missing)"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import urllib.request

ok = True


def line(status: str, name: str, detail: str = "") -> None:
    print(f"[{status:^7}] {name}{(' - ' + detail) if detail else ''}")


def need(cond: bool, name: str, detail: str, fix: str) -> None:
    global ok
    if cond:
        line("OK", name, detail)
    else:
        ok = False
        line("MISSING", name, fix)


need(sys.version_info >= (3, 11), "Python >= 3.11", sys.version.split()[0], "install Python 3.11+ (tested on 3.12)")
for mod, pip in (("fastapi", "fastapi"), ("chromadb", "chromadb"), ("pypdf", "pypdf"), ("pydantic_settings", "pydantic-settings"), ("httpx", "httpx")):
    need(importlib.util.find_spec(mod) is not None, f"python package {pip}", "", "pip install -r backend/requirements.txt")
st = importlib.util.find_spec("sentence_transformers") is not None
line("OK" if st else "MISSING", "python package sentence-transformers", "" if st else "pip install -r backend/requirements.txt (pulls PyTorch; use the CPU wheel: pip install torch --index-url https://download.pytorch.org/whl/cpu)")
ok = ok and st
node = shutil.which("node")
ver = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip() if node else ""
need(bool(node), "Node.js (frontend)", ver, "install Node 22 LTS (the frontend toolchain needs a current LTS)")
base = os.environ.get("RAGSHIELD_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
model = os.environ.get("RAGSHIELD_OLLAMA_MODEL", "llama3.2:3b")
try:
    names = {m["name"] for m in json.load(urllib.request.urlopen(f"{base}/api/tags", timeout=3)).get("models", [])}
    need(True, "Ollama reachable", base, "")
    need(model in names or f"{model}:latest" in names, f"Ollama model {model}", "installed", f"ollama pull {model}")
except Exception:
    ok = False
    line("MISSING", "Ollama reachable", f"start it with `ollama serve` (expected at {base}); install from https://ollama.com")
data = os.environ.get("RAGSHIELD_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
need(os.access(data, os.W_OK), "data directory writable", os.path.abspath(data), f"create/chmod {os.path.abspath(data)}")
print("\nAll required checks passed." if ok else "\nSome checks failed; see MISSING lines above.")
sys.exit(0 if ok else 1)
