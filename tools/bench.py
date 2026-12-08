"""Benchmark the current shard plan at two sizes.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shardmap import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.76
SIZE_MAX = 1280
SHARDS = 8


def make_workload(scale):
    tenants = 16 if scale == "small" else 96
    rows = []
    for index in range(tenants):
        name = "t-%02d" % (index + 1)
        if scale == "small":
            weight, previous = 10, index % SHARDS
        else:
            weight = 1 + (index * 7) % 40
            if weight >= 32:
                previous = 0
            elif weight >= 26:
                previous = 1
            elif weight >= 24:
                previous = 2
            else:
                previous = 3 + (index % 5)
        rows.append({"tenant": name, "weight": weight, "prev_shard": previous})
    random.Random(20261119).shuffle(rows)
    queries = [{"tenant": row["tenant"]} for row in rows]
    truth = [{"weight": row["weight"], "prev_shard": row["prev_shard"]} for row in rows]
    return {"samples": rows, "queries": queries, "truth": truth}


def quality_of(preds, truth):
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="shard plan benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    workload = make_workload(args.scale)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    quality = quality_of(preds, workload["truth"])
    verdict = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
    print(
        "scale=%s tenants=%d quality=%.4f (min %.2f) size=%d (max %d) result=%s"
        % (
            args.scale,
            len(workload["samples"]),
            quality,
            QUALITY_MIN,
            len(data),
            SIZE_MAX,
            verdict,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())