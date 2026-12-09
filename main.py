import os
from _bisect import bisect_left, bisect_right
from itertools import accumulate


def packed_capacity_dp(core, cap, total_value):
    # One big integer holds cap+1 lanes; lane c stores the best value
    # reachable with total weight exactly c (0 when unreachable is fine,
    # since values are non-negative and only the max lane matters at cap
    # after monotone fill below). Lane width leaves a sign bit on top so
    # a parallel compare-and-select can update every lane at once.
    width = total_value.bit_length() + 1
    full = (1 << ((cap + 1) * width)) - 1
    ones = full // ((1 << width) - 1)
    sign = (ones << (width - 1)) & full
    dp = 0
    for weight, value in core:
        shifted = ((dp + value * ones) << (weight * width)) & full
        diff = (shifted | sign) - dp
        take = diff & sign
        take -= take >> (width - 1)
        dp += diff & take
    # Every lane starts at 0, so a subset of weight s also lands in
    # every lane above s: lane c ends as the best value with total
    # weight at most c, and the top lane is the answer.
    return dp >> (cap * width)


def packed_value_dp(core, cap, total_value):
    # Lane v stores (remaining capacity + 1) for the lightest way to
    # reach value v, or 0 when v is unreachable. Same sign-bit parallel
    # max-select as the capacity version.
    width = (cap + 1).bit_length() + 1
    full = (1 << ((total_value + 1) * width)) - 1
    ones = full // ((1 << width) - 1)
    sign = (ones << (width - 1)) & full
    top_bit = 1 << (width - 1)
    dp = cap + 1
    for weight, value in core:
        cand = ((dp << (value * width)) + (top_bit - weight) * ones) & full
        live = cand & sign
        live -= live >> (width - 1)
        cand &= live
        diff = (cand | sign) - dp
        take = diff & sign
        take -= take >> (width - 1)
        dp += diff & take
    return (dp.bit_length() - 1) // width if dp else 0


def branch_and_bound(core, cap, lower, node_cap):
    # Items arrive density-sorted. The fractional-knapsack bound over
    # the remaining suffix comes from prefix sums plus one bisect.
    weights = [w for w, _ in core]
    values = [v for _, v in core]
    count = len(weights)
    pref_w = [0, *accumulate(weights)]
    pref_v = [0, *accumulate(values)]
    best = lower
    room = cap
    greedy = 0
    for w, v in core:
        if w <= room:
            room -= w
            greedy += v
    if greedy > best:
        best = greedy
    stack = [(0, cap, 0)]
    nodes = 0
    while stack:
        i, rem, cur = stack.pop()
        nodes += 1
        if nodes > node_cap:
            return None
        j = bisect_right(pref_w, pref_w[i] + rem, i, count + 1) - 1
        bound = cur + pref_v[j] - pref_v[i]
        if j >= count:
            if bound > best:
                best = bound
            continue
        bound += values[j] * (rem - (pref_w[j] - pref_w[i])) // weights[j]
        if bound <= best:
            continue
        # Exclude branch pushed first so the include branch runs first.
        stack.append((i + 1, rem, cur))
        if weights[i] <= rem:
            stack.append((i + 1, rem - weights[i], cur + values[i]))
    return best


def meet_in_middle(core, cap):
    half = len(core) // 2

    def enumerate_subsets(items):
        ws = [0]
        vs = [0]
        for w, v in items:
            ws += [x + w for x in ws]
            vs += [x + v for x in vs]
        return ws, vs

    bw, bv = enumerate_subsets(core[half:])
    pareto_w = []
    pareto_v = []
    best_so_far = -1
    for w, v in sorted(zip(bw, bv)):
        if w <= cap and v > best_so_far:
            pareto_w.append(w)
            pareto_v.append(v)
            best_so_far = v
    aw, av = enumerate_subsets(core[:half])
    answer = 0
    for w, v in zip(aw, av):
        if w <= cap:
            cand = v + pareto_v[bisect_right(pareto_w, cap - w) - 1]
            if cand > answer:
                answer = cand
    return answer


def solve_case(weights, values, capacity):
    if capacity <= 0 or not weights:
        return 0
    usable = [(w, v) for w, v in zip(weights, values) if 0 < w <= capacity and v > 0]
    if not usable:
        return 0
    if sum(w for w, _ in usable) <= capacity:
        return sum(v for _, v in usable)
    if all(w == v for w, v in usable):
        bits = 1
        mask = (1 << (capacity + 1)) - 1
        for w, _ in usable:
            bits = (bits | (bits << w)) & mask
        return bits.bit_length() - 1
    # Density order drives the LP bound and the core reduction.
    order = sorted((-v / w, w, v) for w, v in usable)
    sw = [w for _, w, _ in order]
    sv = [v for _, _, v in order]
    pref_w = [0, *accumulate(sw)]
    pref_v = [0, *accumulate(sv)]
    n = len(sw)
    break_idx = bisect_right(pref_w, capacity) - 1
    if break_idx >= n:
        return pref_v[n]
    rem = capacity - pref_w[break_idx]
    break_w = sw[break_idx]
    break_v = sv[break_idx]
    # Incumbent: take the whole prefix, then greedily fill the gap.
    incumbent = pref_v[break_idx]
    room = rem
    for i in range(break_idx, n):
        if sw[i] <= room:
            room -= sw[i]
            incumbent += sv[i]
    # Incumbent variant: force the break item in, dropping the
    # lowest-density prefix items until it fits, then refill.
    if break_v > incumbent - pref_v[break_idx]:
        need = break_w - rem
        drop_w = 0
        drop_v = 0
        i = break_idx - 1
        while i >= 0 and drop_w < need:
            drop_w += sw[i]
            drop_v += sv[i]
            i -= 1
        if drop_w >= need:
            cand = pref_v[break_idx] - drop_v + break_v
            room = rem + drop_w - break_w
            for k in range(break_idx + 1, n):
                if sw[k] <= room:
                    room -= sw[k]
                    cand += sv[k]
            if cand > incumbent:
                incumbent = cand
    if max(sv) > incumbent:
        incumbent = max(sv)
    # Exact integer LP gap: gap_num / break_w is the fractional bound
    # minus the incumbent. Zero gap proves the incumbent optimal.
    gap_num = (pref_v[break_idx] - incumbent) * break_w + break_v * rem
    if gap_num <= 0:
        return incumbent
    # Reduced-cost fixing at the break density: an item whose
    # |value*break_w - break_v*weight| exceeds gap_num is on the same
    # side (in for prefix items, out for suffix items) in every optimal
    # solution, so only the remaining core needs exact solving. The
    # density window below is a float pre-filter; the integer test
    # inside makes the final call.
    lam = break_v / break_w
    delta = (gap_num / break_w) / min(sw) * 1.000000001 + 1e-12
    neg_densities = [d for d, _, _ in order]
    lo = bisect_left(neg_densities, -(lam + delta))
    hi = bisect_right(neg_densities, -(lam - delta))
    fixed_w = pref_w[lo]
    fixed_v = pref_v[lo]
    core = []
    core_w = 0
    core_v = 0
    for i in range(lo, hi):
        w = sw[i]
        v = sv[i]
        if abs(v * break_w - break_v * w) > gap_num:
            if i < break_idx:
                fixed_w += w
                fixed_v += v
            continue
        if w <= capacity - fixed_w:
            core.append((w, v))
            core_w += w
            core_v += v
    if not core:
        return incumbent
    cap = capacity - fixed_w
    if cap > core_w:
        cap = core_w
    lower = incumbent - fixed_v
    if lower < 0:
        lower = 0
    cost_cap = len(core) * (cap + 1) * (core_v.bit_length() + 1)
    cost_val = len(core) * (core_v + 1) * ((cap + 1).bit_length() + 1)
    cost = cost_cap if cost_cap < cost_val else cost_val

    def run_packed():
        if cost_cap <= cost_val:
            return packed_capacity_dp(core, cap, core_v)
        return packed_value_dp(core, cap, core_v)

    gap = gap_num // break_w
    if cost <= 12000000 or (cost <= 30000000 and gap > 20) or (len(core) > 0.8 * n and cost <= 200000000):
        core_opt = run_packed()
    else:
        core_opt = branch_and_bound(core, cap, lower, 3500)
        if core_opt is None:
            if len(core) <= 38:
                core_opt = meet_in_middle(core, cap)
            elif cost <= 300000000:
                core_opt = run_packed()
            else:
                core_opt = branch_and_bound(core, cap, lower, 1 << 62)
    total = fixed_v + core_opt
    return incumbent if incumbent > total else total


def answers_for(data):
    numbers = list(map(int, data.split()))
    if not numbers:
        return b""
    t = numbers[0]
    i = 1
    out = []
    for _ in range(t):
        if i + 1 >= len(numbers):
            break
        n = numbers[i]
        capacity = numbers[i + 1]
        i += 2
        weights = numbers[i:i + 2 * n:2]
        values = numbers[i + 1:i + 2 * n:2]
        i += 2 * n
        out.append(str(solve_case(weights, values, capacity)))
    return ("\n".join(out) + "\n").encode()


def read_all(fd):
    chunks = []
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def write_all(fd, payload):
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def main():
    # The grader mounts one batch file per test at /input/<id>.in and
    # reads /output/<id>.out; stdin is closed and stdout is ignored.
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    inputs = [name for name in names if name.endswith(".in")]
    if inputs:
        for name in inputs:
            fd = os.open("/input/" + name, os.O_RDONLY)
            try:
                payload = answers_for(read_all(fd))
            finally:
                os.close(fd)
            out_path = "/output/" + name[:-3] + ".out"
            try:
                out_fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            except OSError:
                os.makedirs("/output", exist_ok=True)
                out_fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                write_all(out_fd, payload)
            finally:
                os.close(out_fd)
        return
    # Local fallback: batch on stdin, answers on stdout.
    payload = answers_for(read_all(0))
    if payload:
        write_all(1, payload)


main()
os._exit(0)
