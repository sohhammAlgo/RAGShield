"""Local micro-benchmarks of RAGShield's own code paths (no LLM, no real embedding model).
Run: cd backend && python ../scripts/bench.py     Numbers depend on your machine; they are not model benchmarks."""
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.cache.semantic_cache import CacheConfig, Scope, SemanticCache  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.db.session import Database  # noqa: E402
from app.retrieval.chunking import chunk_pages  # noqa: E402


def timeit(fn, n=20):
    xs = []
    for _ in range(n):
        t = time.perf_counter(); fn(); xs.append((time.perf_counter() - t) * 1000)
    return statistics.median(xs), max(xs)


random.seed(1)
DIM = 384  # all-MiniLM-L6-v2 dimension
rv = lambda: [random.random() - 0.5 for _ in range(DIM)]  # noqa: E731
scope = Scope("kb", "m", "p", 4, "e")
cache = SemanticCache(CacheConfig(max_entries=5000, similarity_threshold=0.99))
for i in range(500):
    cache.store(scope, f"q{i}", rv(), {"answer": "a"})
q = rv()
print("cache lookup, 500 entries x 384 dims (median / max ms): %.2f / %.2f" % timeit(lambda: cache.lookup(scope, q)))
for i in range(500, 5000):
    cache.store(scope, f"q{i}", rv(), {"answer": "a"})
print("cache lookup, 5000 entries x 384 dims (median / max ms): %.2f / %.2f" % timeit(lambda: cache.lookup(scope, q), 5))

text = ("lorem ipsum dolor sit amet " * 40 + "\n\n") * 400   # ~430 kB of text
print("chunking 430 kB (median / max ms): %.2f / %.2f" % timeit(lambda: chunk_pages([(None, text)], 800, 100), 5))

with tempfile.TemporaryDirectory() as d:
    db = Database(Path(d) / "b.db")
    with db.connect() as c:
        c.executemany("INSERT INTO query_log (id,created_at,origin,answer_source,cache_checked,cache_hit,cache_bypassed,cache_lookup_ms,retrieval_ms,"
                      "generation_ms,total_ms,question_chars) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      [(f"id{i}", "2026-01-01T00:00:00", "query", "generated", 1, 0, 0, 0.1, 5.0, 900.0, 910.0, 20) for i in range(20000)])
    from app.services.cache_service import CacheService
    cs = CacheService(db, SemanticCache(), Settings(data_dir=Path(d)))
    print("cache stats over 20,000 logged queries (median / max ms): %.2f / %.2f" % timeit(cs.stats, 5))
    with db.connect() as c:
        t = time.perf_counter()
        rows = [dict(r) for r in c.execute("SELECT origin, answer_source, retrieval_ms, generation_ms, total_ms, prompt_tokens, completion_tokens FROM query_log")]
        print("metrics row fetch, 20,000 rows: %.1f ms (%d rows)" % ((time.perf_counter() - t) * 1000, len(rows)))
