import math


def summarize(values: list[float]) -> dict:
    """n / mean / sample stdev / min / max / range of real recorded scores (None when n == 0)."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "stdev": None, "min": None, "max": None, "range": None}
    mean = sum(values) / n
    stdev = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": round(mean, 4), "stdev": round(stdev, 4), "min": min(values), "max": max(values),
            "range": max(values) - min(values)}


def distribution(values: list[float]) -> dict[str, int]:
    out = {str(i): 0 for i in range(1, 6)}
    for v in values:
        out[str(min(5, max(1, int(round(v)))))] += 1
    return out


def percentile(sorted_values: list[float], p: float) -> float:
    """Nearest-rank percentile of an already sorted, non-empty list."""
    k = max(1, math.ceil(p / 100 * len(sorted_values)))
    return sorted_values[k - 1]


def latency_stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None}
    v = sorted(values)
    return {"n": len(v), "mean_ms": round(sum(v) / len(v), 2), "p50_ms": round(percentile(v, 50), 2),
            "p95_ms": round(percentile(v, 95), 2), "max_ms": round(v[-1], 2)}
