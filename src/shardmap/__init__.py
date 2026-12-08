"""Shard planner for a resharding move.

The proxy reloads one compact routing table, so the planner keeps a fixed number
of tenant groups and gives each group a shard.  Groups are spread by tenant name
and the group weight is the sum of its members.
"""

from __future__ import annotations

import hashlib

HEADER = "SM1\n"
GROUPS = 32


def _group(tenant):
    digest = hashlib.sha256(tenant.encode("utf-8")).digest()
    return int.from_bytes(digest[0:8], "big") % GROUPS


def fit(samples):
    """Plan one shard per tenant group."""
    grouped = {}
    shards = 1
    for row in samples:
        tenant = str(row["tenant"])
        group = _group(tenant)
        entry = grouped.setdefault(group, {"weight": 0, "previous": {}})
        entry["weight"] += max(1, int(row["weight"]))
        previous = int(row["prev_shard"])
        entry["previous"][previous] = entry["previous"].get(previous, 0) + 1
        shards = max(shards, previous + 1)
    for entry in grouped.values():
        entry["prev"] = min(entry["previous"].items(), key=lambda item: (-item[1], item[0]))[0]
    ideal = sum(entry["weight"] for entry in grouped.values()) / float(shards)
    loads = [0] * shards
    order = sorted(grouped, key=lambda group: -grouped[group]["weight"])
    mapping = {}
    for group in order:
        entry = grouped[group]
        low = min(range(shards), key=lambda index: loads[index])
        pick = entry["prev"] if loads[entry["prev"]] + entry["weight"] <= ideal * 1.05 else low
        mapping[group] = pick
        loads[pick] += entry["weight"]
    return {"groups": mapping, "count": shards}


def score(model, queries):
    """Return the planned shard for every tenant group."""
    mapping = model["groups"]
    return [mapping.get(_group(str(row["tenant"])), 0) for row in queries]


def serialize(model):
    """Encode one shard per group; the length is the memory cost."""
    lines = ["%d:%d" % (group, shard) for group, shard in sorted(model["groups"].items())]
    return (HEADER + "\n".join(lines)).encode("ascii")


def deserialize(data):
    """Rebuild the assignment from the serialized bytes."""
    text = data.decode("ascii")
    lines = text.splitlines()
    if not lines or lines[0] != "SM1":
        raise ValueError("bad magic")
    mapping = {}
    for line in lines[1:]:
        if not line:
            continue
        group, shard = line.split(":")
        mapping[int(group)] = int(shard)
    return {"groups": mapping, "count": max(mapping.values()) + 1 if mapping else 1}