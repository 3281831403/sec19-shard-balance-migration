"""Public multi-objective checks for the shard planner.

Every check asserts the assignment quality and the serialized routing table
size in the same run.  Keeping the raw tenant records is exact but far too
large; leaving every tenant where it was fits easily but keeps the skew that
prompted the move.  Quality rewards even load and a low move count together, so
neither goal can be traded away.
"""

from __future__ import annotations

import random

from shardmap import deserialize, fit, score, serialize

QUALITY_MIN = 0.76
SIZE_MAX = 1280
SHARDS = 8


def make_workload(seed, tenants=96):
    """Deterministic tenant weights and a deliberately skewed previous layout."""
    rng = random.Random(seed)
    rows = []
    for index in range(tenants):
        name = "t-%02d" % (index + 1)
        weight = 1 + (index * 7 + seed * 13) % 40
        if weight >= 32:
            previous = 0
        elif weight >= 26:
            previous = 1
        elif weight >= 24:
            previous = 2
        else:
            previous = 3 + (index % 5)
        rows.append({"tenant": name, "weight": weight, "prev_shard": previous})
    rng.shuffle(rows)
    queries = [{"tenant": row["tenant"]} for row in rows]
    truth = [{"weight": row["weight"], "prev_shard": row["prev_shard"]} for row in rows]
    return {"samples": rows, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    """Half load balance, half tenants that stay on their previous shard."""
    loads = [0] * SHARDS
    moved = 0
    for pred, real in zip(preds, truth):
        shard = int(pred)
        if 0 <= shard < SHARDS:
            loads[shard] += real["weight"]
        if shard != real["prev_shard"]:
            moved += 1
    ideal = sum(loads) / float(SHARDS)
    balance = max(0.0, 1.0 - (max(loads) - ideal) / ideal)
    retention = 1.0 - moved / float(len(preds))
    return 0.5 * balance + 0.5 * retention


def build(seed, tenants=96):
    workload = make_workload(seed, tenants)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    assert isinstance(preds, list) and len(preds) == len(workload["queries"])
    assert all(isinstance(value, int) and 0 <= value < SHARDS for value in preds)
    assert score(deserialize(data), workload["queries"]) == preds
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, tenants=96):
    quality, size = build(seed, tenants)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)
    return quality, size


CASES = {
    "baseline": {"seed": 71},
    "small_move": {"seed": 72, "tenants": 72},
    "large_move": {"seed": 73, "tenants": 120},
    "skewed": {"seed": 74, "tenants": 88},
    "wide": {"seed": 75, "tenants": 104},
}


def test_baseline_move():
    assert_balanced(**CASES["baseline"])


def test_small_move():
    assert_balanced(**CASES["small_move"])


def test_large_move():
    assert_balanced(**CASES["large_move"])


def test_skewed_layout():
    assert_balanced(**CASES["skewed"])


def test_wide_layout():
    assert_balanced(**CASES["wide"])