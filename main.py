#!/usr/bin/env python3
"""Undervisited Radar forecaster.

Pipeline: damped log-trend projection of the next 30 days, logistic
calibration on log(projection / visits still needed) with week-type
intercepts, week-type posterior from platform drift, and deterministic
Monte Carlo choice of list length against the scoring bars.
Python standard library only.
"""
import json
import math
import os
import random
import sys

# Fitted on the 12 practice snapshots (see analysis notes in the repo
# history); replaced by the final fit before submission.
ALPHA = 0.35
PHI = 0.85
DELTA = 0.08
SHRINK = True
CAL_A = 1.60
CAL_C = {"quiet": -3.4, "normal": -2.9, "viral": -2.2, "none": -4.2}
TYPES = ("quiet", "normal", "viral", "none")
RANGE = {"quiet": (2, 4), "normal": (4, 8), "viral": (11, 18), "none": (0, 0)}
HIDDEN_COUNT = {"quiet": 6, "normal": 3, "viral": 6, "none": 2}
SNAP_FEATS = ("drift", "total_growth", "est_slope_med", "elig_slope_med", "strong_share")
TYPE_MUS = {
    "quiet": [-0.004, -0.05, -0.004, -0.002, 0.08],
    "normal": [0.0, 0.0, 0.0, 0.001, 0.12],
    "viral": [0.006, 0.09, 0.005, 0.004, 0.20],
    "none": [-0.008, -0.11, -0.007, -0.004, 0.05],
}
TYPE_VAR = [0.00008, 0.02, 0.00008, 0.00008, 0.01]
W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
WSUM = [0.0]
for _w in W:
    WSUM.append(WSUM[-1] + _w)
MC_SIMS = 2200
MC_SEED = 20261204


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def lin_slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = mean(ys)
    den = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den if den else 0.0


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def segment(game):
    daily = [max(0, int(v)) for v in game.get("daily_visits", [])]
    age = int(game.get("days_since_release", len(daily) or 1))
    if 0 < age <= len(daily):
        return daily[len(daily) - age:]
    return daily


def seg_slope(seg, last=None):
    d = seg[-last:] if last else seg
    if len(d) < 3:
        return 0.0
    return lin_slope([math.log1p(v) for v in d])


def ewma_level(seg, alpha):
    if not seg:
        return 0.0
    lv = math.log1p(seg[0])
    for v in seg[1:]:
        lv = alpha * math.log1p(v) + (1.0 - alpha) * lv
    return lv


def durability01(game):
    visits = max(1, int(game.get("visits", 0)))
    fav = float(game.get("favorites", 0)) / visits
    ses = float(game.get("avg_session_min", 0.0))
    return max(0.0, min(1.0, (min(fav / 0.12, 1.5) + min(ses / 15.0, 1.5)) / 3.0))


def snap_features(games):
    n = max((len(g.get("daily_visits", [])) for g in games), default=0)
    totals = [0.0] * n
    for g in games:
        d = g.get("daily_visits", [])
        off = n - len(d)
        for i, v in enumerate(d):
            totals[off + i] += max(0, int(v))
    drift = lin_slope([math.log1p(v) for v in totals]) if n >= 3 else 0.0
    half = max(1, n // 2)
    total_growth = math.log((sum(totals[-half:]) + 1.0) / (sum(totals[:half]) + 1.0)) if n >= 2 else 0.0
    est, eli, strong, elig_n = [], [], 0, 0
    for g in games:
        seg = segment(g)
        if sum(seg) <= 0:
            continue
        s = seg_slope(seg)
        if int(g.get("visits", 0)) >= 25000:
            est.append(s)
        else:
            elig_n += 1
            eli.append(s)
            h = max(1, len(seg) // 2)
            if sum(seg[-h:]) > 1.6 * (sum(seg[:h]) + 1) and mean(seg[-3:]) >= 80:
                strong += 1
    return {
        "drift": drift,
        "total_growth": total_growth,
        "est_slope_med": median(est),
        "elig_slope_med": median(eli),
        "strong_share": strong / elig_n if elig_n else 0.0,
    }


def type_posterior(ctx):
    logs = {}
    for t in TYPES:
        ll = math.log(HIDDEN_COUNT[t] / 17.0)
        for j, k in enumerate(SNAP_FEATS):
            var = TYPE_VAR[j]
            ll += -0.5 * ((ctx[k] - TYPE_MUS[t][j]) ** 2 / var + math.log(var))
        logs[t] = ll
    mx = max(logs.values())
    ex = {t: math.exp(v - mx) for t, v in logs.items()}
    s = sum(ex.values())
    return {t: v / s for t, v in ex.items()}


def project30(game, ctx):
    seg = segment(game)
    if not seg:
        return 0.0
    level = ewma_level(seg, ALPHA)
    b_all = seg_slope(seg)
    b7 = seg_slope(seg, last=7)
    b = 0.5 * b_all + 0.5 * b7 if len(seg) >= 7 else b_all
    if SHRINK:
        w = len(seg) / (len(seg) + 4.0)
        b = w * b + (1.0 - w) * ctx["drift"]
    b = max(-0.20, min(0.35, b))
    phi_i = max(0.50, min(0.97, PHI + DELTA * (durability01(game) - 0.5)))
    total = 0.0
    s = 0.0
    ph = 1.0
    for _h in range(1, 31):
        ph *= phi_i
        s += ph
        total += math.expm1(max(-3.0, min(12.0, level + b * s)))
    return max(0.0, total)


def breakout_probs(games, ctx, post):
    ids = []
    probs = []
    for game in games:
        visits = int(game.get("visits", 0))
        if visits >= 25000:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        need = max(1, 100000 - visits)
        logr = math.log((project30(game, ctx) + 1.0) / need)
        p = sum(post[t] * sigmoid(CAL_A * logr + CAL_C[t]) for t in TYPES)
        ids.append(gid)
        probs.append(p)
    order = sorted(range(len(ids)), key=lambda i: (-probs[i], ids[i]))
    return [ids[i] for i in order], [probs[i] for i in order]


def mc_choose_L(probs_sorted, post):
    rng = random.Random(MC_SEED)
    cum = []
    s = 0.0
    for t in TYPES:
        s += post[t]
        cum.append(s)
    pts = [0.0] * 11
    accepted = 0
    attempts = 0
    max_attempts = MC_SIMS * 12
    rand = rng.random
    while accepted < MC_SIMS and attempts < max_attempts:
        attempts += 1
        u = rand()
        ti = 0
        while ti < 3 and u > cum[ti]:
            ti += 1
        lo, hi = RANGE[TYPES[ti]]
        b_total = 0
        top_hits = []
        for i, p in enumerate(probs_sorted):
            hit = 1 if rand() < p else 0
            b_total += hit
            if i < 10:
                top_hits.append(hit)
        if b_total < lo or b_total > hi:
            continue
        accepted += 1
        if b_total == 0:
            pts[0] += 5.0
            continue
        num = 0.0
        den_base = min(b_total, 10)
        for L in range(11):
            if L > 0:
                num += top_hits[L - 1] * W[L - 1]
            den = WSUM[max(L, den_base)]
            score = num / den if den else 0.0
            passed = (score >= 0.2) + (score >= 0.4) + (score >= 0.6)
            pts[L] += 2.0 * passed
    if accepted < 200:
        return None
    return max(range(11), key=lambda L: (pts[L], -L))


def expected_choose_L(probs_sorted):
    b_hat = sum(probs_sorted)
    if b_hat < 0.55:
        return 0
    best_L, best_val, num = 0, -1.0, 0.0
    for L in range(11):
        if L > 0:
            num += probs_sorted[L - 1] * W[L - 1]
        den = WSUM[max(L, min(10, int(math.ceil(b_hat))))]
        val = num / den if den else 0.0
        if val > best_val + 1e-12:
            best_val, best_L = val, L
    return best_L


def predict(games):
    if not games:
        return []
    ctx = snap_features(games)
    post = type_posterior(ctx)
    ids, probs = breakout_probs(games, ctx, post)
    if not ids:
        return []
    if len(games) < 50:
        picks = [g for g, p in zip(ids, probs) if p >= 0.35][:10]
        if not picks and probs and probs[0] >= 0.5:
            picks = ids[:1]
        return picks
    L = mc_choose_L(probs, post)
    if L is None:
        L = expected_choose_L(probs)
    return ids[:L]


def process_file(inp, outp):
    try:
        with open(inp, encoding="utf-8-sig") as f:
            snap = json.load(f)
        games = snap.get("games", []) if isinstance(snap, dict) else []
        ranked = predict(games)
    except Exception:
        ranked = []
    seen = set()
    clean = []
    for gid in ranked:
        if gid not in seen:
            seen.add(gid)
            clean.append(gid)
    parent = os.path.dirname(outp)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": clean[:10]}, separators=(",", ":")) + "\n")


def main():
    if len(sys.argv) >= 3:
        process_file(sys.argv[1], sys.argv[2])
        return
    try:
        names = sorted(os.listdir("/input"))
    except OSError:
        return
    for name in names:
        if name.endswith(".in"):
            process_file(os.path.join("/input", name),
                         os.path.join("/output", name[:-3] + ".out"))


if __name__ == "__main__":
    main()
