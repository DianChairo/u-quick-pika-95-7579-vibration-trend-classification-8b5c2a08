"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR/<stem>.in and writes {"label": ..., "onset_time": ...}
to MAKEFUN_OUTPUT_DIR/<stem>.out. Standard library only.

Method, in brief: separate low floor readings (inactive periods) from
active readings via the largest multiplicative gap in the lower values,
guarded by time interleaving; isolated extreme readings count as glitch
timestamps but not as levels. Rules A/B (count / span) give
insufficient_data. A binned level profile detects spike_recovery (a
single elevated block that returns near baseline; a second elevated
run only counts if it spans days, and the late level may sit up to
50% above baseline, so a modest post-gap regime does not veto a genuine spike).
Otherwise a "constant then linear" changepoint fit on winsorised log values finds
the departure; its size decides change vs no_change and its post-onset
shape decides sustained_rise vs step_stable. A confirmed change's onset is then
refined against the anchored early baseline (first sustained crossing of a low
threshold above the early baseline, averaged with the fitted onset when they
agree, trusted alone when they disagree). A short elevated tail
with no confirmed change is rule C -> insufficient_data.
"""

import json
import math
import os

LOG = math.log


def med(a):
    s = sorted(a)
    n = len(s)
    if n == 0:
        return 0.0
    h = n // 2
    return s[h] if n % 2 else 0.5 * (s[h - 1] + s[h])


def roll_med(vals, w=5):
    h = w // 2
    n = len(vals)
    out = []
    for i in range(n):
        out.append(med(vals[max(0, i - h):min(n, i + h + 1)]))
    return out


def _prefix(tx, w):
    m = len(tx)
    S = [0.0] * (m + 1)
    Q = [0.0] * (m + 1)
    T = [0.0] * (m + 1)
    TT = [0.0] * (m + 1)
    TL = [0.0] * (m + 1)
    for i in range(m):
        S[i + 1] = S[i] + w[i]
        Q[i + 1] = Q[i] + w[i] * w[i]
        T[i + 1] = T[i] + tx[i]
        TT[i + 1] = TT[i] + tx[i] * tx[i]
        TL[i + 1] = TL[i] + tx[i] * w[i]
    return S, Q, T, TT, TL


def _refine_onset(tx, lx, rm, fitted, base):
    """Pull a fitted onset toward the first sustained departure from the
    anchored early baseline.

    A global changepoint fit lands late on a gradual (e.g. convex) rise
    and early on a slowing one: the fitted line can only match the
    post-onset shape by shifting the split. The rolling median's first
    sustained crossing of a low threshold (5% of the total rise,
    floored at 2.5x the pre-onset noise so ordinary pre-onset runs do
    not trip it) marks the departure from the other side. The floor,
    not the fraction, is what makes a departure detectable: the
    fraction only matters for very large rises on very clean series.
    The noise is measured two ways and the larger is taken: the MAD of
    the early window the baseline comes from (which captures slow
    level wander such as recurring operating levels), and the MAD of
    first differences over short time gaps (trend-free, and stable
    where a 20-reading window's MAD wobbles low). Taking the larger
    guards the threshold against an underestimate, which is what lets
    a pre-onset noise run fake a departure; measuring it over the
    fitted pre segment instead would let a late fit's absorbed rise
    inflate it and push the threshold out of reach. When the two
    agree within 6 days they are averaged (for an abrupt step both
    agree and the average cancels the median window's early bias);
    when they disagree the fit is misspecified and the crossing is
    trusted alone. Guards: the median window must not straddle a long
    sampling gap, and the departure must stay above the threshold for
    the following readings, so a recurring level briefly poking above
    it does not count. The search is confined to +/-21 days of the
    fitted onset; if no crossing is found the fitted onset stands."""
    mm = len(tx)
    n20 = max(6, mm // 5)
    late = med(lx[-n20:])
    d = late - base
    if d <= 0.0:
        return fitted
    pre = lx[:n20]
    pm = med(pre)
    mad = med([abs(y - pm) for y in pre]) or 1e-9
    diffs = []
    for i in range(mm - 1):
        if 0.0 < tx[i + 1] - tx[i] <= 2.0:
            diffs.append(lx[i + 1] - lx[i])
    if len(diffs) >= 5:
        md = med(diffs)
        mad_d = med([abs(v - md) for v in diffs]) / math.sqrt(2.0)
        if mad_d > mad:
            mad = mad_d
    thr = base + max(0.05 * d, 2.5 * mad)
    win = 21.0
    cross = None
    for j in range(2, mm - 2):
        if tx[j] < fitted - win or tx[j] > fitted + win:
            continue
        if tx[j + 2] - tx[j - 2] > 7.0:
            continue
        if rm[j] > thr and rm[j + 1] > thr and rm[j + 2] > thr:
            tail = rm[j:min(j + 7, mm)]
            if len(tail) >= 3 and med(tail) > thr:
                # Back-date to the first exceedance: the rolling
                # median at j already reflects readings j-2..j+2, so
                # the departure began before the first confirmed j.
                # The guards above confirm it is real; the walk back
                # only rewinds while the median stays above thr.
                while (j > 2 and rm[j - 1] > thr
                       and tx[j - 1] >= fitted - win
                       and tx[j + 1] - tx[j - 3] <= 7.0):
                    j -= 1
                cross = 0.5 * (tx[j - 1] + tx[j])
                break
    if cross is None:
        return fitted
    if abs(fitted - cross) <= 6.0:
        return 0.5 * (fitted + cross)
    return cross


def fit_step(tx, w, kmin=6, kpost=7, pre_span=10.0, post_span=14.0):
    """Best two-constant split of values w. Returns (k, sse) or None."""
    m = len(tx)
    S, Q, _T, _TT, _TL = _prefix(tx, w)
    t0 = tx[0]
    tE = tx[-1]
    best = None
    for k in range(kmin, m - kpost + 1):
        if tx[k - 1] - t0 < pre_span:
            continue
        if tE - tx[k] < post_span:
            continue
        e = (Q[k] - S[k] * S[k] / k
             + (Q[m] - Q[k]) - (S[m] - S[k]) ** 2 / (m - k))
        if best is None or e < best[1]:
            best = (k, e)
    return best


def fit_line(tx, w, kmin=6, kpost=7, pre_span=10.0, post_span=14.0):
    """Best continuous 'constant then linear' split of values w.

    The post segment is a line through (tx[k], pre_mean): continuity
    forces k to where a gradual departure actually starts.
    Returns (k, sse) or None.
    """
    m = len(tx)
    S, Q, T, TT, TL = _prefix(tx, w)
    t0 = tx[0]
    tE = tx[-1]
    best = None
    for k in range(kmin, m - kpost + 1):
        if tx[k - 1] - t0 < pre_span:
            continue
        if tE - tx[k] < post_span:
            continue
        n1 = k
        a = S[k] / n1
        pre_e = Q[k] - S[k] * S[k] / n1
        n2 = m - k
        tk = tx[k]
        su = (T[m] - T[k]) - n2 * tk
        suu = (TT[m] - TT[k]) - 2.0 * tk * (T[m] - T[k]) + n2 * tk * tk
        sul = (TL[m] - TL[k]) - tk * (S[m] - S[k]) - a * su
        sq = (Q[m] - Q[k]) - 2.0 * a * (S[m] - S[k]) + n2 * a * a
        if suu > 1e-12:
            post_e = sq - sul * sul / suu
        else:
            post_e = sq
        e = pre_e + (post_e if post_e > 0.0 else 0.0)
        if best is None or e < best[1]:
            best = (k, e)
    return best


def tstat(lw, k):
    pre = lw[:k]
    post = lw[k:]
    n1 = len(pre)
    n2 = len(post)
    if n1 < 2 or n2 < 2:
        return 0.0
    mp = sum(pre) / n1
    mq = sum(post) / n2
    sp = sum((x - mp) ** 2 for x in pre)
    sq = sum((x - mq) ** 2 for x in post)
    df = n1 + n2 - 2
    if df <= 0:
        return 0.0
    var = (sp + sq) / df
    if var <= 0.0:
        return 0.0
    return (mq - mp) / math.sqrt(var * (1.0 / n1 + 1.0 / n2))


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None

    # ---- floor detection: largest multiplicative gap in lower values ----
    sv = sorted(v)
    lim = min(max(1, int(0.6 * n)), n - 1)
    cands = []
    for i in range(lim):
        a, b = sv[i], sv[i + 1]
        if a > 0.0 and b > a * 1.4:
            cands.append((b / a, a, b))
    cands.sort(key=lambda c: -c[0])
    floor = None
    for r, a, b in cands[:10]:
        thr = math.sqrt(a * b)
        li = [i for i in range(n) if v[i] < thr]
        hi = [i for i in range(n) if v[i] >= thr]
        if not li or not hi:
            continue
        if r >= 8.0:
            floor = thr
            break
        lt = [t[i] for i in li]
        ht = [t[i] for i in hi]
        inter = min(ht) < max(lt) - 7.0 and max(ht) > min(lt) + 7.0
        if inter or (max(ht) - min(ht)) < 14.0 or len(hi) < 15:
            floor = thr
            break
    low = [x < floor for x in v] if floor is not None else [False] * n

    # ---- active timestamps (isolated lows count as glitch timestamps) ----
    ats = []
    av = []
    i = 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            if j - i == 1:
                ats.append(t[i])
            i = j
        else:
            ats.append(t[i])
            av.append((t[i], v[i]))
            i += 1

    # ---- rules A / B ----
    if len(ats) < 15 or ats[-1] - ats[0] < 14.0:
        return "insufficient_data", None

    # ---- glitch values: far from both neighbouring medians ----
    m = len(av)
    xs = [p[1] for p in av]
    keep = [True] * m
    for i in range(m):
        lft = xs[max(0, i - 4):i]
        rgt = xs[i + 1:min(m, i + 5)]
        if len(lft) >= 3 and len(rgt) >= 3:
            lm, rm = med(lft), med(rgt)
            if lm > 0.0 and rm > 0.0:
                if xs[i] > 3.0 * lm and xs[i] > 3.0 * rm:
                    keep[i] = False
                elif xs[i] < lm / 3.0 and xs[i] < rm / 3.0:
                    keep[i] = False
    tx = [av[i][0] for i in range(m) if keep[i]]
    xv = [av[i][1] for i in range(m) if keep[i]]
    if len(tx) < 15:
        return "insufficient_data", None

    lx = [LOG(x) for x in xv]
    ml = med(lx)
    mad = med([abs(y - ml) for y in lx]) or 1e-9
    lo_c, hi_c = ml - 5.0 * mad, ml + 5.0 * mad
    lw = [min(max(y, lo_c), hi_c) for y in lx]
    mm = len(tx)
    rm = roll_med(lx, 5)

    # ---- spike_recovery: one elevated block, back near baseline ----
    n20 = max(6, mm // 5)
    base = med(lx[:n20])
    late = med(lx[-n20:])
    lo_i = mm // 10
    hi_i = mm - mm // 10
    pk = max(range(lo_i, hi_i), key=lambda j: rm[j])
    peak = rm[pk]
    if peak - base > LOG(1.45) and late - base < LOG(1.5):
        thr_e = base + LOG(1.4)
        # contiguous elevated run containing the peak
        a = pk
        while a > 0 and rm[a - 1] > thr_e:
            a -= 1
        c = pk
        while c < mm - 1 and rm[c + 1] > thr_e:
            c += 1
        # no second long elevated run elsewhere (recurring levels);
        # a second run only counts if it spans days as well as
        # readings, so a burst of near-simultaneous readings at the
        # end (e.g. a dense re-log after a long gap) is not one.
        other = False
        j = 0
        while j < mm:
            if rm[j] > thr_e and not (a <= j <= c):
                k2 = j
                while k2 < mm and rm[k2] > thr_e:
                    k2 += 1
                if k2 - j >= 3 and tx[k2 - 1] - tx[j] >= 2.0:
                    other = True
                j = k2
            else:
                j += 1
        rec = med(lx[c + 1:]) if c + 1 < mm else base
        if (not other and c - a + 1 >= 4 and tx[c] - tx[a] >= 2.0
                and mm - c - 1 >= 4 and tx[-1] - tx[a] >= 14.0
                and peak - rec > LOG(1.5) and rec - base < LOG(1.35)):
            thr = base + LOG(1.3)
            onset = None
            for j in range(2, c - 1):
                if rm[j] > thr and rm[j + 1] > thr and rm[j + 2] > thr:
                    onset = 0.5 * (tx[j - 1] + tx[j])
                    break
            if onset is None:
                onset = 0.5 * (tx[a - 1] + tx[a]) if a > 0 else tx[0]
            return "spike_recovery", onset

    # ---- main change fit: two competing shapes, lower SSE wins ----
    # Winsorise the original-scale values so heavy tails cannot
    # dominate the shape comparison.
    mx = med(xv)
    wv = [min(max(x, mx / 10.0), mx * 10.0) for x in xv]
    fs = fit_step(tx, wv)
    fl = fit_line(tx, wv)
    cands_fit = [c for c in (fs, fl) if c is not None]
    if cands_fit:
        k = min(cands_fit, key=lambda c: c[1])[0]
        pre = med(lx[:k])
        post = lx[k:]
        d = med(post[-max(6, len(post) // 5):]) - pre
        ts = tstat(lw, k)
        change = False
        if d >= 0.20 and ts > 5.0:
            change = True
        elif 0.17 <= d < 0.20 and ts > 5.0:
            post7 = [lw[j] for j in range(k, mm) if tx[j] <= tx[k] + 7.0]
            if post7 and med(post7) - pre >= 0.7 * d:
                change = True
        if change:
            onset = 0.5 * (tx[k - 1] + tx[k])
            onset = _refine_onset(tx, lx, rm, onset, base)
            t0p, tEp = tx[k], tx[-1]
            tmid = 0.5 * (t0p + tEp)
            h1 = med([xv[j] for j in range(k, mm) if tx[j] <= tmid])
            h2 = med([xv[j] for j in range(k, mm) if tx[j] > tmid])
            ratio = (h2 / h1) if h1 > 0.0 else 1.0
            if ratio > 1.25:
                return "sustained_rise", onset
            if ratio < 1.15:
                return "step_stable", onset
            thr = pre + 0.9 * d
            frac = 1.0
            for j, r in enumerate(rm[k:]):
                if r >= thr:
                    frac = (tx[k + j] - t0p) / max(1e-9, tEp - t0p)
                    break
            return ("sustained_rise" if frac > 0.4 else "step_stable"), onset

    # ---- rule C: short elevated tail, no confirmed change ----
    base_v = med(xv[:-10]) if mm > 20 else med(xv)
    r = 0
    i = mm - 1
    while i >= 0 and xv[i] > 1.5 * base_v:
        r += 1
        i -= 1
    if 2 <= r <= 5:
        j = mm - r
        if j >= 1:
            mid = 0.5 * (tx[j - 1] + tx[j])
            if ats[-1] - mid < 7.0 and tx[j] - tx[j - 1] <= 7.0:
                tail_med = med(xv[j:])
                earlier = False
                for s0 in range(0, max(1, j - 9)):
                    w = lx[s0:s0 + 10]
                    if len(w) >= 6 and abs(med(w) - LOG(tail_med)) < LOG(1.2):
                        earlier = True
                        break
                if not earlier:
                    return "insufficient_data", None

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    for name in names:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "no_change", None
        out = {"label": label,
               "onset_time": (round(onset, 4) if onset is not None else None)}
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
