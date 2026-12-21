"""Pre-downloads the Sentence Transformers model so the first upload is not slow (or offline-fails).
Usage: python scripts/download-embedding-model.py [model-id]   (needs internet once; honours HF_HOME)"""
import os
import sys

model = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RAGSHIELD_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    sys.exit("sentence-transformers is not installed: pip install -r backend/requirements.txt")
m = SentenceTransformer(model)
dim = len(m.encode(["hello"], normalize_embeddings=True)[0])
print(f"OK: {model} loaded, embedding dimension {dim}")
