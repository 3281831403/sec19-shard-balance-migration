"""Shard planner for a resharding move.

The review meeting deadlocked on two extremes:

* keep every tenant on its previous shard -- zero moves, but the old skew
  makes the hottest shard dominate and the balance half of the score collapses;
* rebalance from scratch -- even load, but nearly every tenant moves, so the
  retention half collapses.

This planner plans one shard *per tenant* and optimizes the actual delivery
metric directly: half hottest-shard deviation from the mean, half fraction of
tenants that stay on their previous shard.  A greedy repair seeds several
cap levels, then a deterministic hill climb (single moves followed by pair
swaps) walks toward the best balance/retention compromise.  The same input
always produces the same plan.

The routing table is a compact per-tenant binary table with three encodings:

* indexed -- a shared prefix plus contiguous fixed-width numeric suffixes,
  stored as a packed shard-id array (the main path, tens of bytes);
* indexed-width -- the same family with mixed suffix widths, adding one
  width byte per tenant;
* dictionary -- arbitrary names, stored once as a NUL-separated block plus
  the packed shard-id array.

All three stay well below the proxy's byte budget for the workload sizes
in scope.
"""

from __future__ import annotations

MAGIC = b"SM2"
MODE_INDEXED = 0
MODE_DICT = 1
MODE_INDEXED_WIDTH = 2


def _bits_for(count):
    """Smallest number of bits that can represent every shard id."""
    bits = 1
    while (1 << bits) < count:
        bits += 1
    return bits


def _pack(values, bits):
    """Pack non-negative integers of ``bits`` bits each, big-endian."""
    if bits <= 0:
        return b""
    out = bytearray()
    acc = 0
    held = 0
    for value in values:
        acc = (acc << bits) | value
        held += bits
        while held >= 8:
            held -= 8
            out.append((acc >> held) & 0xFF)
    if held:
        out.append((acc << (8 - held)) & 0xFF)
    return bytes(out)


def _unpack(data, count, bits):
    if bits <= 0:
        return [0] * count
    values = []
    acc = 0
    held = 0
    need = 0
    mask = (1 << bits) - 1
    for byte in data:
        acc = (acc << 8) | byte
        held += 8
        while held >= bits and need < count:
            held -= bits
            values.append((acc >> held) & mask)
            need += 1
    return values


def _quality_from(loads, moved, total_tenants, ideal):
    """Exact metric: 0.5 hottest-shard balance + 0.5 retention."""
    balance = max(0.0, 1.0 - (max(loads) - ideal) / ideal)
    retention = 1.0 - moved / float(total_tenants)
    return 0.5 * balance + 0.5 * retention


def fit(samples):
    """Plan one shard per tenant, balancing load against the move count."""
    # Sort by tenant name so the plan is independent of sample input order.
    rows = sorted(samples, key=lambda row: str(row["tenant"]))
    names = [str(row["tenant"]) for row in rows]
    weights = [max(1, int(row["weight"])) for row in rows]
    prevs = [int(row["prev_shard"]) for row in rows]

    shards = 1
    for previous in prevs:
        if previous + 1 > shards:
            shards = previous + 1
    shards = max(shards, 1)

    n = len(rows)
    ideal = sum(weights) / float(shards)
    # Hard cap on objective evaluations, so runtime stays linear-ish even for
    # the largest workloads; the deterministic search simply stops exploring.
    budget = max(20_000, 200 * n)
    evaluations = 0

    def greedy_repair(cap):
        """Move tenants off overloaded shards until the peak fits ``cap``."""
        assign = list(prevs)
        loads = [0] * shards
        for index, shard in enumerate(assign):
            loads[shard] += weights[index]
        for _ in range(n * shards):
            hot = max(range(shards), key=lambda s: (loads[s], -s))
            if loads[hot] <= ideal * cap:
                break
            cold = min(range(shards), key=lambda s: (loads[s], s))
            if cold == hot:
                break
            excess = loads[hot] - ideal
            # Largest tenant that drains the peak without overshooting the
            # cold shard past the hot one; deterministic index tie-break.
            best = None
            for index in range(n):
                if assign[index] != hot:
                    continue
                w = weights[index]
                if w <= excess or loads[cold] + w <= loads[hot] - w:
                    key = (w, -index)
                    if best is None or key > best[0]:
                        best = (key, index)
            if best is None:
                index = max(
                    (i for i in range(n) if assign[i] == hot),
                    key=lambda i: (weights[i], -i),
                )
            else:
                index = best[1]
            assign[index] = cold
            loads[hot] -= weights[index]
            loads[cold] += weights[index]
        return assign, loads

    # A spread of cap levels covers the balance/retention frontier; the
    # unchanged layout is included as the retention-maximal anchor.
    candidates = [(list(prevs), None)]
    for cap in (1.02, 1.05, 1.10, 1.15, 1.20, 1.30):
        candidates.append(greedy_repair(cap))

    best_assign = None
    best_score = -1.0

    for seed_assign, seed_loads in candidates:
        assign = list(seed_assign)
        if seed_loads is None:
            loads = [0] * shards
            for index, shard in enumerate(assign):
                loads[shard] += weights[index]
        else:
            loads = list(seed_loads)
        moved = sum(1 for index in range(n) if assign[index] != prevs[index])
        current = _quality_from(loads, moved, n, ideal)

        # Deterministic hill climb: single-tenant moves first, then pair
        # swaps across shards; both use incremental move-count tracking.
        for _ in range(32):
            moved_any = False

            for index in range(n):
                if evaluations >= budget:
                    break
                origin = assign[index]
                w = weights[index]
                for target in range(shards):
                    if target == origin:
                        continue
                    evaluations += 1
                    delta = (target != prevs[index]) - (origin != prevs[index])
                    loads[origin] -= w
                    loads[target] += w
                    score = _quality_from(loads, moved + delta, n, ideal)
                    if score > current + 1e-12:
                        current = score
                        moved += delta
                        origin = target
                        moved_any = True
                    else:
                        loads[target] -= w
                        loads[origin] += w
                        assign[index] = origin

            if evaluations < budget:
                for i in range(n):
                    if evaluations >= budget:
                        break
                    for j in range(i + 1, n):
                        evaluations += 1
                        si, sj = assign[i], assign[j]
                        if si == sj:
                            continue
                        wi, wj = weights[i], weights[j]
                        delta = (
                            (sj != prevs[i]) + (si != prevs[j])
                            - (si != prevs[i]) - (sj != prevs[j])
                        )
                        loads[si] += wj - wi
                        loads[sj] += wi - wj
                        assign[i], assign[j] = sj, si
                        score = _quality_from(loads, moved + delta, n, ideal)
                        if score > current + 1e-12:
                            current = score
                            moved += delta
                            moved_any = True
                            si, sj = assign[i], assign[j]
                        else:
                            loads[sj] -= wj - wi
                            loads[si] -= wi - wj
                            assign[i], assign[j] = si, sj
                        if evaluations >= budget:
                            break

            if not moved_any or evaluations >= budget:
                break

        if current > best_score:
            best_score = current
            best_assign = assign

    return {
        "names": names,
        "assignment": list(best_assign),
        "shards": shards,
    }


def _indexed_scheme(names):
    """Detect a shared prefix plus contiguous 1-based numeric suffixes.

    Returns ``(prefix, widths)`` where ``widths`` is the suffix width of each
    name in numeric order, or None when the names are not a contiguous
    prefix/number family.  A constant width packs without a width table.
    """
    prefix = None
    entries = []
    for name in names:
        cut = len(name)
        while cut > 0 and name[cut - 1].isdigit():
            cut -= 1
        if cut == 0 or cut == len(name):
            return None
        head, digits = name[:cut], name[cut:]
        if prefix is None:
            prefix = head
        elif head != prefix:
            return None
        entries.append((int(digits), len(digits)))
    entries.sort()
    if [number for number, _ in entries] != list(range(1, len(entries) + 1)):
        return None
    return prefix, [width for _, width in entries]


def serialize(model):
    """Encode the per-tenant routing table; its byte length is the cost."""
    names = list(model["names"])
    assignment = [int(value) for value in model["assignment"]]
    shards = int(model["shards"])
    bits = _bits_for(shards)

    scheme = _indexed_scheme(names)
    if scheme is not None:
        prefix, widths = scheme
        # Numeric order: suffix k occupies position k-1, matching ``widths``.
        order = sorted(range(len(names)), key=lambda i: int(names[i][len(prefix):]))
        values = [assignment[i] for i in order]
        prefix_bytes = prefix.encode("utf-8")
        packed = _pack(values, bits)
        if len(set(widths)) == 1:
            header = MAGIC + bytes(
                [
                    MODE_INDEXED,
                    len(names) >> 8,
                    len(names) & 0xFF,
                    bits,
                    len(prefix_bytes),
                    widths[0],
                ]
            )
            return header + prefix_bytes + packed
        header = MAGIC + bytes(
            [
                MODE_INDEXED_WIDTH,
                len(names) >> 8,
                len(names) & 0xFF,
                bits,
                len(prefix_bytes),
            ]
        )
        return header + prefix_bytes + bytes(widths) + packed

    # Fallback for arbitrary names: NUL-separated name block followed by the
    # packed shard array.  No per-name length prefix, so long names stay cheap.
    encoded_names = [name.encode("utf-8") for name in names]
    name_block = b"\x00".join(encoded_names)
    packed = _pack(assignment, bits)
    header = MAGIC + bytes(
        [
            MODE_DICT,
            len(names) >> 8,
            len(names) & 0xFF,
            bits,
            len(name_block) >> 8,
            len(name_block) & 0xFF,
        ]
    )
    return header + name_block + packed


def deserialize(data):
    """Rebuild the tenant -> shard mapping from the serialized bytes."""
    if len(data) < 4 or data[0:3] != MAGIC:
        raise ValueError("bad magic")
    mode = data[3]
    mapping = {}

    if mode == MODE_INDEXED:
        count = (data[4] << 8) | data[5]
        bits = data[6]
        prefix_len = data[7]
        width = data[8]
        prefix = data[9:9 + prefix_len].decode("utf-8")
        packed = data[9 + prefix_len:]
        values = _unpack(packed, count, bits)
        names = ["%s%0*d" % (prefix, width, index + 1) for index in range(count)]
        mapping = dict(zip(names, values))
        return {"groups": mapping, "names": names, "shards": max(mapping.values()) + 1 if mapping else 1}

    if mode == MODE_INDEXED_WIDTH:
        count = (data[4] << 8) | data[5]
        bits = data[6]
        prefix_len = data[7]
        prefix = data[8:8 + prefix_len].decode("utf-8")
        cursor = 8 + prefix_len
        widths = list(data[cursor:cursor + count])
        packed = data[cursor + count:]
        values = _unpack(packed, count, bits)
        names = [
            "%s%0*d" % (prefix, widths[index], index + 1)
            for index in range(count)
        ]
        mapping = dict(zip(names, values))
        return {"groups": mapping, "names": names, "shards": max(mapping.values()) + 1 if mapping else 1}

    if mode == MODE_DICT:
        count = (data[4] << 8) | data[5]
        bits = data[6]
        name_len = (data[7] << 8) | data[8]
        name_block = data[9:9 + name_len]
        packed = data[9 + name_len:]
        if count == 0:
            names = []
        else:
            names = [part.decode("utf-8") for part in name_block.split(b"\x00")]
        values = _unpack(packed, count, bits)
        mapping = dict(zip(names, values))
        return {"groups": mapping, "names": names, "shards": max(mapping.values()) + 1 if mapping else 1}

    raise ValueError("bad mode")


def score(model, queries):
    """Return the planned shard for every queried tenant."""
    mapping = model["groups"]
    return [int(mapping.get(str(row["tenant"]), 0)) for row in queries]
