"""Exact 0/1 knapsack solver, built for speed.

Reads a batch of cases (T, then per case N W and N weight/value lines)
from the single file in /input and writes one maximum-value line per
case to the matching file in /output.  With no /input it falls back to
standard input/output, which is how it is tested locally.

Per case it dispatches between four exact methods, cheapest first:

* all-fit: if the usable items' total weight fits, sum their values;
* branch-and-bound over items sorted by value/weight ratio, pruned by
  the fractional-knapsack (LP) bound, with a node cap;
* SWAR packed-lane DP over capacities: the whole DP row lives in one
  big integer, one lane per capacity, and a lane-wise max is a handful
  of big-integer operations, so an item costs O(W * lane_bits) work in
  C instead of O(W) Python steps;
* the same packed-lane DP over values (lane = minimum weight for that
  value), for cases with small total value and huge weights;
* meet-in-the-middle for few items with huge capacities/values, which
  is also the fallback when branch-and-bound hits its node cap (for
  example when values are proportional to weights and the LP bound
  barely prunes).

Many items with a small capacity are first grouped by weight: of one
weight only the top W//weight values can ever be taken.
"""

from itertools import accumulate
from operator import truediv
from os import listdir

_bisect_right = None


def _br():
    global _bisect_right
    if _bisect_right is None:
        from _bisect import bisect_right

        _bisect_right = bisect_right
    return _bisect_right


_rep_cache = {}
_cap_cache = {}


def _repunit(lanes, width):
    """Integer with a 1 at the base of each of `lanes` lanes of `width` bits."""
    key = (lanes, width)
    rep = _rep_cache.get(key)
    if rep is None:
        rep = 1
        built = 1
        while built < lanes:
            step = built if built <= lanes - built else lanes - built
            rep |= (rep & ((1 << (step * width)) - 1)) << (built * width)
            built += step
        _rep_cache[key] = rep
    return rep


def cap_dp(ws, vs, capacity, total_value):
    """Packed-lane DP over capacities; returns the optimum value.

    Lane c holds the best value within capacity c.  Lane width leaves a
    guard bit above every reachable value, so for a candidate row
    cand[c] = dp[c-w] + v (with the guard bit added into every lane)
    the packed difference cand - dp never borrows between lanes, its
    guard bit marks exactly the lanes where the candidate wins, and
    dp += diff & mask applies the lane-wise max in a few big-int ops.
    Low lanes (c < w) are masked down to just the guard bit, which
    loses against every real dp lane.
    """
    width = total_value.bit_length() + 1
    lanes = capacity + 1
    key = (lanes, width)
    entry = _cap_cache.get(key)
    if entry is None:
        rep = _repunit(lanes, width)
        guard = rep << (width - 1)
        full = (1 << (lanes * width)) - 1
        entry = (rep, guard, full, {})
        _cap_cache[key] = entry
    rep, guard, full, keeps = entry
    guard_lane = 1 << (width - 1)
    dp = 0
    for w, v in zip(ws, vs):
        keep = keeps.get(w)
        if keep is None:
            low = (1 << (w * width)) - 1
            keep = ((full ^ low) | (guard & low), w * width)
            keeps[w] = keep
        mask_keep, shift = keep
        cand = ((dp << shift) + (v + guard_lane) * rep) & mask_keep
        diff = cand - dp
        mark = diff & guard
        dp += diff & (mark - (mark >> (width - 1)))
    return dp >> (capacity * width)


def val_dp(ws, vs, capacity, total_value):
    """Packed-lane DP over values; lane v holds the minimum weight
    achieving value v, or capacity+1 when unreachable.  The lane-wise
    min uses the same guard-bit trick: (dp|guard) - cand has its guard
    bit set exactly where the candidate is no heavier, and there
    diff & (guard-1 per lane) is dp - cand.
    """
    inf = capacity + 1
    width = (inf + max(ws)).bit_length() + 1
    lanes = total_value + 1
    rep = _repunit(lanes, width)
    guard = rep << (width - 1)
    full = (1 << (lanes * width)) - 1
    dp = inf * rep - inf  # lane 0 is 0, every other lane is inf
    masks = {}
    for w, v in zip(ws, vs):
        pair = masks.get(v)
        if pair is None:
            low = (1 << (v * width)) - 1
            pair = (full ^ low, (inf * rep) & low, v * width)
            masks[v] = pair
        keep, low_inf, shift = pair
        cand = ((dp << shift) + w * rep) & keep | low_inf
        diff = (dp | guard) - cand
        mark = diff & guard
        dp -= diff & (mark - (mark >> (width - 1)))
    lane_mask = (1 << width) - 1
    for value in range(total_value, -1, -1):
        if (dp >> (value * width)) & lane_mask <= capacity:
            return value
    return 0


def branch_and_bound(ws, vs, capacity, node_cap):
    """Exact search in value/weight ratio order with the fractional
    knapsack bound.  Returns None when the node cap is exceeded, so
    the caller can fall back to a DP whose cost is known up front.
    Also returns None at once for few items whose ratios are nearly
    equal (values proportional to weights): the bound cannot prune
    there and meet-in-the-middle is cheaper.
    """
    items = sorted(zip(map(truediv, vs, ws), ws, vs), reverse=True)
    n = len(items)
    if n <= 30 and items[0][0] < items[-1][0] * 1.05:
        return None
    # Float ratios can misorder near-equal ratios; fix the order
    # exactly so the fractional bound is a true upper bound.
    for i in range(1, n):
        j = i
        while j > 0 and items[j][2] * items[j - 1][1] > items[j - 1][2] * items[j][1]:
            items[j], items[j - 1] = items[j - 1], items[j]
            j -= 1
    sw = [w for _, w, v in items]
    sv = [v for _, w, v in items]
    ratio = [r for r, w, v in items]
    prefix_w = [0] + list(accumulate(sw))
    prefix_v = [0] + list(accumulate(sv))
    bisect_right = _br()
    # Feasible starting best: the ratio-order prefix that fits, or the
    # single most valuable item.
    best = max(vs)
    fill = bisect_right(prefix_w, capacity) - 1
    if prefix_v[fill] > best:
        best = prefix_v[fill]
    nodes = 0
    stack = [(0, capacity, 0)]
    pop = stack.pop
    push = stack.append
    while stack:
        i, cap, cur = pop()
        nodes += 1
        if nodes > node_cap:
            return None
        if cur > best:
            best = cur
        if i >= n:
            continue
        # Fractional fill of the remaining capacity from item i on.
        j = bisect_right(prefix_w, prefix_w[i] + cap, i, n + 1) - 1
        bound = cur + prefix_v[j] - prefix_v[i]
        if j < n:
            rem = cap - (prefix_w[j] - prefix_w[i])
            if rem:
                bound += rem * ratio[j]
        if bound <= best:
            continue
        push((i + 1, cap, cur))
        w = sw[i]
        if w <= cap:
            push((i + 1, cap - w, cur + sv[i]))
    return best


def meet_in_the_middle(ws, vs, capacity):
    """Enumerate both halves; prune the second to its Pareto frontier
    (weight up, value strictly up) and bisect it for every subset of
    the first half."""
    n1 = len(ws) // 2
    ws2 = [0]
    vs2 = [0]
    for w, v in zip(ws[n1:], vs[n1:]):
        ws2 += [x + w for x in ws2]
        vs2 += [x + v for x in vs2]
    frontier_w = []
    frontier_v = []
    best_so_far = -1
    for w, v in sorted((w, v) for w, v in zip(ws2, vs2) if w <= capacity):
        if v > best_so_far:
            best_so_far = v
            frontier_w.append(w)
            frontier_v.append(v)
    ws1 = [0]
    vs1 = [0]
    for w, v in zip(ws[:n1], vs[:n1]):
        ws1 += [x + w for x in ws1]
        vs1 += [x + v for x in vs1]
    bisect_right = _br()
    return max(
        v + frontier_v[bisect_right(frontier_w, capacity - w) - 1]
        for w, v in zip(ws1, vs1)
        if w <= capacity
    )


def solve_case(ws, vs, capacity):
    if not ws:
        return 0
    if sum(ws) <= capacity:
        return sum(vs)
    pairs = [(w, v) for w, v in zip(ws, vs) if w <= capacity and v]
    if not pairs:
        return 0
    ws, vs = zip(*pairs)
    if sum(ws) <= capacity:
        return sum(vs)
    n = len(ws)
    total_value = sum(vs)
    if n > 3000 and capacity <= 4000:
        # Of one weight, only the top capacity//weight values can be
        # taken together; the rest can never be in an optimum.
        groups = {}
        for w, v in pairs:
            group = groups.get(w)
            if group is None:
                groups[w] = [v]
            else:
                group.append(v)
        ws = []
        vs = []
        for w, group in groups.items():
            keep = capacity // w
            if len(group) > keep:
                group = sorted(group, reverse=True)[:keep]
            ws.extend([w] * len(group))
            vs.extend(group)
        n = len(ws)
        total_value = sum(vs)
        if sum(ws) <= capacity:
            return total_value
    cap_bits = (capacity + 1) * (total_value.bit_length() + 1)
    val_bits = (total_value + 1) * ((capacity + 1 + max(ws)).bit_length() + 1)
    swar_bits = cap_bits if cap_bits < val_bits else val_bits
    # Branch-and-bound is tried first unless the shape is one where it
    # is known to flounder: tiny cases (packed DP is already a few
    # microseconds), many items of tiny value (value DP), and moderate
    # capacity with values comparable to weights (capacity DP).
    if not (
        (n <= 14 and capacity <= 200)
        or (n > 100 and total_value <= 8 * n)
        or (1500 < capacity <= 20000 and n <= 200 and total_value < 200 * capacity)
    ):
        estimate = n * (0.5 + swar_bits / 4000)
        node_cap = int(2 * estimate)
        if node_cap < 3000:
            node_cap = 3000
        elif node_cap > 30000:
            node_cap = 30000
        answer = branch_and_bound(ws, vs, capacity, node_cap)
        if answer is not None:
            return answer
    # Fallback: meet-in-the-middle only when its subset count beats
    # the packed DP's bit work.
    if n <= 30 and (1 << (n // 2)) < n * (0.5 + swar_bits / 4000):
        return meet_in_the_middle(ws, vs, capacity)
    if cap_bits <= val_bits:
        return cap_dp(ws, vs, capacity, total_value)
    return val_dp(ws, vs, capacity, total_value)


def solve_data(data):
    numbers = list(map(int, data.split()))
    if not numbers:
        return []
    answers = []
    append = answers.append
    pos = 1
    for _ in range(numbers[0]):
        n = numbers[pos]
        capacity = numbers[pos + 1]
        pos += 2
        ws = numbers[pos:pos + 2 * n:2]
        vs = numbers[pos + 1:pos + 2 * n:2]
        pos += 2 * n
        append(solve_case(ws, vs, capacity))
    return answers


def main():
    try:
        names = listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as handle:
            data = handle.read()
        answers = solve_data(data)
        with open("/output/" + name[:-2] + "out", "w") as handle:
            handle.write("\n".join(map(str, answers)) + "\n")
    else:
        with open(0, "rb") as handle:
            data = handle.read()
        answers = solve_data(data)
        print("\n".join(map(str, answers)))


if __name__ == "__main__":
    main()
