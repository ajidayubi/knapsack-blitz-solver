from os import listdir, read, write, close, _exit
from os import open as os_open

# Lazy two-tier entry: this small spine answers tiny batches itself
# (all-fit, small-capacity DP, or subset enumeration) so they never
# pay to compile the full solver below; larger batches exec it.


def tiny_solve(weights, values, cap):
    if cap <= 0 or not weights:
        return 0
    if sum(weights) <= cap:
        return sum(values)
    pairs = [(w, v) for w, v in zip(weights, values) if v and w <= cap]
    if not pairs:
        return 0
    if cap <= 4000 and len(pairs) * cap <= 100000:
        dp = [0] * (cap + 1)
        for w, v in pairs:
            for c in range(cap, w - 1, -1):
                if dp[c - w] + v > dp[c]:
                    dp[c] = dp[c - w] + v
        return dp[cap]
    if len(pairs) <= 18:
        subsets = [(0, 0)]
        for w, v in pairs:
            subsets += [(a + w, b + v) for a, b in subsets if a + w <= cap]
        return max([v for w, v in subsets])
    return None


SOLVER = '''
def rep_mask(lanes, bits):
    # One set bit at the start of every lane, built by doubling.
    rep, step, total = 1, bits, lanes * bits
    while step < total:
        rep |= rep << step
        step <<= 1
    return rep & ((1 << total) - 1)


def swar_capacity(items, cap, total_v):
    # Lane c = best value with weight at most c. Taking an item shifts
    # lanes up by its weight and adds its value; a guard-bit
    # subtraction picks the lane-wise maximum.
    bits = total_v.bit_length() + 1
    rep = rep_mask(cap + 1, bits)
    guard, full = rep << (bits - 1), (1 << ((cap + 1) * bits)) - 1
    dp = 0
    for item in items:
        w, v = item[-2], item[-1]
        cand = ((dp << (w * bits)) + v * rep) & full
        cand &= full << (w * bits)
        ge = ((dp | guard) - cand) & guard
        keep = (ge << 1) - (ge >> (bits - 1))
        dp = (dp & keep) | (cand & ~keep)
    return dp >> (cap * bits)


def swar_value(items, cap, total_v):
    # Lane p from the top = least weight reaching value total_v - p,
    # capped at cap + 1. Taking an item shifts lanes down by its
    # value and adds its weight; impossible lanes stay at the cap.
    sentinel = cap + 1
    heaviest = max([item[-2] for item in items])
    bits = (sentinel + heaviest).bit_length() + 1
    rep = rep_mask(total_v + 1, bits)
    guard, full = rep << (bits - 1), (1 << ((total_v + 1) * bits)) - 1
    dp = sentinel * rep - (sentinel << (total_v * bits))
    for item in items:
        w, v = item[-2], item[-1]
        cand = ((dp >> (v * bits)) + w * rep) & full
        cand |= sentinel * ((rep << ((total_v - v + 1) * bits)) & full)
        ge = ((cand | guard) - dp) & guard
        keep = (ge << 1) - (ge >> (bits - 1))
        dp = (dp & keep) | (cand & ~keep)
    lane = (1 << bits) - 1
    for p in range(total_v + 1):
        if ((dp >> (p * bits)) & lane) <= cap:
            return total_v - p
    return 0


def meet_middle(items, cap):
    # Enumerate both halves, prune the second to its Pareto frontier,
    # then sweep the first in decreasing weight with one pointer.
    half = len(items) // 2
    left = [(0, 0)]
    for item in items[:half]:
        w, v = item[-2], item[-1]
        left += [(a + w, b + v) for a, b in left]
    right = [(0, 0)]
    for item in items[half:]:
        w, v = item[-2], item[-1]
        right += [(a + w, b + v) for a, b in right if a + w <= cap]
    right.sort()
    fw, fv, best_v = [], [], -1
    for w, v in right:
        if v > best_v:
            fw.append(w)
            fv.append(v)
            best_v = v
    best, j, top = 0, 0, len(fw) - 1
    for w, v in sorted(left, reverse=True):
        if w > cap:
            continue
        room = cap - w
        while j < top and fw[j + 1] <= room:
            j += 1
        if v + fv[j] > best:
            best = v + fv[j]
    return best


def branch_bound(core, cap, budget):
    # Depth-first search over the density-sorted core, bounded by the
    # fractional fill from each node. None when the budget runs out.
    n, best, room, greedy = len(core), 0, cap, 0
    for w, v in core:
        if w <= room:
            room -= w
            greedy += v
        if v > best and w <= cap:
            best = v
    if greedy > best:
        best = greedy
    stack, nodes = [(0, cap, 0)], 0
    while stack:
        idx, room, value = stack.pop()
        nodes += 1
        if nodes > budget:
            return None
        bound, left, k = value, room, idx
        while k < n:
            w, v = core[k]
            if w <= left:
                left -= w
                bound += v
                k += 1
            else:
                bound += v * left // w
                break
        if bound <= best or idx >= n:
            if value > best:
                best = value
            continue
        w, v = core[idx]
        stack.append((idx + 1, room, value))
        if w <= room:
            stack.append((idx + 1, room - w, value + v))
    return best


def solve_case(weights, values, cap):
    if cap <= 0 or not weights:
        return 0
    if cap <= 160:
        # Packed DP over the few capacities. With very many items keep
        # only the best cap//w values of each weight w first.
        if len(weights) > 400:
            buckets = [[] for _ in range(cap + 1)]
            for w, v in zip(weights, values):
                if v and w <= cap:
                    buckets[w].append(v)
            pairs = []
            for w in range(1, cap + 1):
                if buckets[w]:
                    buckets[w].sort(reverse=True)
                    pairs += [(w, v) for v in buckets[w][:cap // w]]
        else:
            pairs = [(w, v) for w, v in zip(weights, values) if v and w <= cap]
        if not pairs:
            return 0
        return swar_capacity(pairs, cap, sum([v for w, v in pairs]))
    if sum(weights) <= cap:
        return sum(values)
    items = [(v / w, w, v) for w, v in zip(weights, values) if v and w <= cap]
    if not items:
        return 0
    if sum([w for d, w, v in items]) <= cap:
        return sum([v for d, w, v in items])
    n = len(items)
    if n < 22:
        return meet_middle(items, cap)
    items.sort(reverse=True)
    # Fractional-knapsack break item; incumbent = prefix plus a greedy
    # fill of the suffix that skips the break item.
    used = taken_v = break_idx = 0
    for i in range(n):
        d, w, v = items[i]
        if used + w > cap:
            break_idx = i
            break
        used += w
        taken_v += v
    else:
        return sum([v for d, w, v in items])
    d, break_w, break_v = items[break_idx]
    room, incumbent = cap - used, taken_v
    for i in range(break_idx + 1, n):
        d, w, v = items[i]
        if w <= room:
            room -= w
            incumbent += v
    if break_v > incumbent:
        incumbent = break_v
    # Reduced-cost fixing at the break density, exact integers: items
    # whose reduced profit beats the LP gap are fixed in or out.
    gap = (taken_v - incumbent) * break_w + break_v * (cap - used)
    core, fixed_w, fixed_v = [], 0, 0
    for i in range(break_idx):
        d, w, v = items[i]
        if v * break_w - break_v * w > gap:
            fixed_w += w
            fixed_v += v
        else:
            core.append((w, v))
    core.append((break_w, break_v))
    for i in range(break_idx + 1, n):
        d, w, v = items[i]
        if break_v * w - v * break_w <= gap:
            core.append((w, v))
    core_cap = cap - fixed_w
    core_v = sum([v for w, v in core])
    # Small search budget when a DP / meet-in-the-middle finish is
    # cheap, large when search is the only fast way.
    if len(core) <= 34 or core_cap * (core_v.bit_length() + 1) * len(core) < 30000000:
        budget = 6000
    else:
        budget = 60000
    answer = branch_bound(core, core_cap, budget)
    if answer is None:
        if len(core) <= 34:
            answer = meet_middle(core, core_cap)
        elif core_cap * (core_v.bit_length() + 1) <= core_v * 64:
            answer = swar_capacity(core, core_cap, core_v)
        else:
            answer = swar_value(core, core_cap, core_v)
    total = fixed_v + answer
    return total if total > incumbent else incumbent


numbers = list(map(int, data.split()))
pos, answers = 1, []
for _ in range(numbers[0]):
    count, cap = numbers[pos], numbers[pos + 1]
    pos += 2
    end = pos + count + count
    answers.append(str(solve_case(numbers[pos:end:2], numbers[pos + 1:end:2], cap)))
    pos = end
payload = ("\\n".join(answers) + "\\n").encode()
if out_path is None:
    write(1, payload)
else:
    fd = os_open(out_path, 0o1101, 0o644)
    write(fd, payload)
    close(fd)
_exit(0)
'''


def emit(answers, out_path):
    payload = ("\n".join(answers) + "\n").encode()
    if out_path is None:
        write(1, payload)
    else:
        fd = os_open(out_path, 0o1101, 0o644)
        write(fd, payload)
        close(fd)
    _exit(0)


def main():
    try:
        name = listdir("/input")[0]
        fd = os_open("/input/" + name, 0)
        chunks = []
        while True:
            chunk = read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        close(fd)
        data, out_path = b"".join(chunks), "/output/" + name[:-3] + ".out"
    except Exception:
        chunks = []
        while True:
            chunk = read(0, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        data, out_path = b"".join(chunks), None
    if len(data) <= 3000:
        numbers = list(map(int, data.split()))
        if numbers:
            pos, answers, ok = 1, [], True
            for _ in range(numbers[0]):
                count, cap = numbers[pos], numbers[pos + 1]
                pos += 2
                end = pos + count + count
                answer = tiny_solve(numbers[pos:end:2], numbers[pos + 1:end:2], cap)
                if answer is None:
                    ok = False
                    break
                answers.append(str(answer))
                pos = end
            if ok:
                emit(answers, out_path)
    exec(SOLVER, {"data": data, "out_path": out_path, "write": write,
                  "close": close, "_exit": _exit, "os_open": os_open})


main()
