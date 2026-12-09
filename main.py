import os
from _bisect import bisect_right, bisect_left
from itertools import accumulate

def swar_cap(core, cap, vtot):
    L = vtot.bit_length() + 1
    full = (1 << ((cap + 1) * L)) - 1
    R = full // ((1 << L) - 1)
    H = (R << (L - 1)) & full
    dp = 0
    for w, v in core:
        cand = ((dp + v * R) << (w * L)) & full
        t = (cand | H) - dp
        m = t & H
        m -= m >> (L - 1)
        dp += t & m
    return dp >> (cap * L)

def swar_val(core, cap, vtot):
    # lane per value: max remaining capacity + 1, 0 = unreachable
    L = (cap + 1).bit_length() + 1
    Hv = 1 << (L - 1)
    full = (1 << ((vtot + 1) * L)) - 1
    R = full // ((1 << L) - 1)
    H = (R << (L - 1)) & full
    dp = cap + 1
    for w, v in core:
        t = ((dp << (v * L)) + (Hv - w) * R) & full
        m = t & H
        m -= m >> (L - 1)
        cand = t & m
        t2 = (cand | H) - dp
        m2 = t2 & H
        m2 -= m2 >> (L - 1)
        dp += t2 & m2
    return (dp.bit_length() - 1) // L if dp else 0

def bnb(core, cap, lower, node_cap):
    ws = [w for w, v in core]; vs = [v for w, v in core]
    n = len(ws)
    pw = [0, *accumulate(ws)]; pv = [0, *accumulate(vs)]
    best = lower
    r = cap; val = 0
    for w, v in core:
        if w <= r:
            r -= w; val += v
    if val > best: best = val
    nodes = [0]
    br = bisect_right
    def dfs(i, rem, cur):
        nonlocal best
        nodes[0] += 1
        if nodes[0] > node_cap:
            return False
        j = br(pw, pw[i] + rem, i, n + 1) - 1
        bound = cur + pv[j] - pv[i]
        if j >= n:
            if bound > best: best = bound
            return True
        bound += vs[j] * (rem - (pw[j] - pw[i])) // ws[j]
        if bound <= best:
            return True
        w = ws[i]
        if w <= rem:
            if not dfs(i + 1, rem - w, cur + vs[i]):
                return False
        return dfs(i + 1, rem, cur)
    if dfs(0, cap, 0):
        return best
    return None

def mitm(core, cap):
    h = len(core) // 2
    def enum(items):
        ws = [0]; vs = [0]
        for w, v in items:
            ws += [x + w for x in ws]
            vs += [x + v for x in vs]
        return ws, vs
    bw, bv = enum(core[h:])
    pw = []; pv = []; best = -1
    for w, v in sorted(zip(bw, bv)):
        if w <= cap and v > best:
            pw.append(w); pv.append(v); best = v
    aw, av = enum(core[:h])
    ans = 0; br = bisect_right
    for w, v in zip(aw, av):
        if w <= cap:
            cand = v + pv[br(pw, cap - w) - 1]
            if cand > ans: ans = cand
    return ans

def solve(ws, vs, W):
    if W <= 0 or not ws:
        return 0
    base = 0
    if 0 in ws:
        base = sum(v for w, v in zip(ws, vs) if w == 0 and v > 0)
    if min(ws) > 0 and min(vs) > 0:
        if sum(ws) <= W:
            return base + sum(vs)
        if ws == vs:
            bits = 1; mask = (1 << (W + 1)) - 1
            for w in ws:
                bits = (bits | (bits << w)) & mask
            return base + bits.bit_length() - 1
    dec = sorted((-v / w, w, v) for w, v in zip(ws, vs) if 0 < w <= W and v > 0)
    if not dec:
        return base
    sw = [w for _, w, v in dec]; sv = [v for _, w, v in dec]
    pw = [0, *accumulate(sw)]; pv = [0, *accumulate(sv)]
    n = len(sw)
    b = bisect_right(pw, W) - 1
    if b >= n:
        return base + pv[n]
    rem = W - pw[b]; wb = sw[b]; vb = sv[b]
    inc = pv[b]; r = rem
    for i in range(b, n):
        if sw[i] <= r:
            r -= sw[i]; inc += sv[i]
    # try swapping in the break item, dropping lowest-density prefix items
    if vb > inc - pv[b]:
        need = wb - rem; drop_w = 0; drop_v = 0; i = b - 1
        while i >= 0 and drop_w < need:
            drop_w += sw[i]; drop_v += sv[i]; i -= 1
        if drop_w >= need:
            cand = pv[b] - drop_v + vb; r = rem + drop_w - wb
            for k in range(b + 1, n):
                if sw[k] <= r:
                    r -= sw[k]; cand += sv[k]
            if cand > inc: inc = cand
    if max(sv) > inc:
        inc = max(sv)
    gap = pv[b] + vb * rem // wb - inc
    if gap <= 0:
        return base + inc
    gnum = (pv[b] - inc) * wb + vb * rem
    lam = vb / wb
    delta = (gnum / wb) / min(sw) * 1.000000001 + 1e-12
    nd = [d for d, w, v in dec]
    lo = bisect_left(nd, -(lam + delta))
    hi = bisect_right(nd, -(lam - delta))
    fixed_w = pw[lo]; fixed_v = pv[lo]
    core = []; core_w = 0; core_v = 0
    for i in range(lo, hi):
        w = sw[i]; v = sv[i]
        if abs(v * wb - vb * w) > gnum:
            if i < b:
                fixed_w += w; fixed_v += v
            continue
        if w <= W - fixed_w:
            core.append((w, v)); core_w += w; core_v += v
    cap = W - fixed_w
    if cap > core_w: cap = core_w
    if not core:
        return base + inc
    lower = inc - fixed_v
    if lower < 0: lower = 0
    cost_cap = len(core) * (cap + 1) * (core_v.bit_length() + 1)
    cost_val = len(core) * (core_v + 1) * ((cap + 1).bit_length() + 1)
    cost = cost_cap if cost_cap < cost_val else cost_val
    def run_swar():
        if cost_cap <= cost_val:
            return swar_cap(core, cap, core_v)
        return swar_val(core, cap, core_v)
    if cost <= 12000000 or (cost <= 30000000 and gap > 20) or (len(core) > 0.8 * n and cost <= 200000000):
        core_opt = run_swar()
    else:
        core_opt = bnb(core, cap, lower, 3500)
        if core_opt is None:
            if len(core) <= 38:
                core_opt = mitm(core, cap)
            elif cost <= 300000000:
                core_opt = run_swar()
            else:
                core_opt = bnb(core, cap, lower, 1 << 62)
    ans = fixed_v + core_opt
    return base + (inc if inc > ans else ans)

def main():
    chunks = []; read = os.read
    while True:
        chunk = read(0, 65536)
        if not chunk:
            break
        chunks.append(chunk)
    data = list(map(int, b"".join(chunks).split()))
    if not data:
        return
    t = data[0]; i = 1; out = []
    for _ in range(t):
        if i + 1 >= len(data):
            break
        n = data[i]; W = data[i + 1]; i += 2
        ws = data[i:i + 2 * n:2]; vs = data[i + 1:i + 2 * n:2]; i += 2 * n
        out.append(str(solve(ws, vs, W)))
    os.write(1, ("\n".join(out) + "\n").encode())

main()
os._exit(0)
