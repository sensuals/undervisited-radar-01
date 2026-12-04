#!/usr/bin/env python3
"""Undervisited Radar forecaster.

Model fitted on the 12 practice snapshots with leave-one-snapshot-out
validation: a damped log-trend projection of the next 30 days feeds a
ridge-logistic ensemble (growth, spike, launch and durability features,
seed-averaged, Platt-calibrated per week type). The week type comes
from a Gaussian posterior over platform drift features, and the list
length maximises expected contest points by exact enumeration of the
breakout-count distribution. Python standard library only.
"""
import json
import math
import os
import sys

ALPHA = 0.35
PHI = 0.85
DELTA = 0.08
TYPES = ("quiet", "normal", "viral", "none")
RANGE = {"quiet": (2, 4), "normal": (4, 8), "viral": (11, 18), "none": (0, 0)}
HIDDEN_COUNT = {"quiet": 6, "normal": 3, "viral": 6, "none": 2}
SNAP_FEATS = ("drift", "total_growth", "est_slope_med", "elig_slope_med", "strong_share")
TYPE_MUS = {
    "quiet": [0.02000761, 0.16216541, -0.00837427, -0.00525678, 0.15174224],
    "normal": [0.02773447, 0.19794647, 0.00099923, 0.00349924, 0.19756552],
    "viral": [0.05600355, 0.41479892, 0.02652108, 0.02881334, 0.25177037],
    "none": [0.00081399, 0.0236796, -0.02316345, -0.01450555, 0.0945882],
}
TYPE_VAR = [0.00046807591, 0.025704482, 0.00033125922, 0.00026861243, 0.0038897156]
FEATS = ["logr", "slope7", "accel", "up_frac", "log_spike", "spike_drop",
         "days_since_max", "plateau", "log_level_need", "fav_ratio", "sess_z",
         "log_age", "launch", "slope_rel", "slope_x_dur", "log_visits",
         "log_recent3", "log_ratio_w", "zero_prefix", "recent7_share",
         "max_share", "post_viral", "post_none", "launch_level", "launch_dur",
         "last3_min_log", "seg_minmax", "dur_x_level", "age1_level"]
MU = [-3.2859355, 0.014250968, 0.0099251213, 0.45568235, 0.66731061, 0.32872226,
      5.4627957, 0.70683038, -3.295542, 0.05246721, 0.11067331, 3.651685,
      0.26795699, -0.011699204, 0.0070652964, 8.0602906, 4.7502428, 0.17738542,
      2.0683871, 0.63262685, 0.20543718, 0.25168174, 0.1793963, 0.96428815,
      0.070398079, 4.5082669, 0.42053932, 2.0866513, 0.32459113]
SD = [1.6773281, 0.14197414, 0.15189048, 0.19391497, 0.8017761, 0.22324742,
      4.7121911, 0.20835736, 1.5913197, 0.029846975, 1.0007408, 1.4809065,
      0.44289507, 0.13991387, 0.069879542, 1.3149902, 1.5601697, 0.6667394,
      4.0277599, 0.21533868, 0.18262542, 0.41281813, 0.26896465, 2.2073139,
      0.17823727, 1.5042035, 0.21978557, 1.224068, 1.3508413]
ENSEMBLES = [
    {"platt": {"quiet": (1.02418727, -0.17158257), "normal": (0.87163665, -0.12806427),
               "viral": (0.87421862, -0.14609695), "none": (0.94297075, -0.10995649)},
     "models": [
         (-7.2930856, [0.69540021, 0.26481875, -0.67093191, 0.25138747, -0.9402936, -0.54800155, 0.12433598, 0.44121984, 0.2101421, 0.053579127, -0.26481308, -0.3694314, -0.47419128, 0.29658896, -0.13950893, 0.012178742, 0.25139068, 0.64681128, -0.012672261, -0.14592299, 0.63375237, 0.54412606, -1.0740558, -0.47536561, 0.065150428, 0.7848401, -0.48721129, 0.71163468, -0.27236084]),
         (-7.2963518, [0.64284075, 0.34149947, -0.55410173, 0.29888727, -0.875852, -0.4135845, 0.1484289, 0.27280426, 0.15765741, 0.22000017, -0.090955351, -0.4178594, -0.377356, 0.36930692, 0.082678669, -0.12739177, 0.20486481, 0.7031483, 0.1245937, -0.037385821, 0.46172921, 0.48259795, -1.0364949, -0.25190429, 0.31933981, 0.69988637, -0.58357659, 0.78385836, -0.37089338]),
         (-7.1865326, [0.68759649, 0.015898823, -0.7931222, 0.40989038, -1.190007, -0.63674285, 0.091156748, 0.4702184, 0.22831608, 0.10008424, -0.083611288, -0.44004457, -0.46534222, 0.034704382, -0.40341518, -0.024579698, 0.26678128, 0.56437892, 0.11163879, -0.095284113, 0.44936647, 0.47756877, -1.1301674, -0.33791499, 0.28013933, 0.83575941, -0.44445223, 0.81506309, -0.087900338]),
         (-7.2260047, [0.60960856, 0.057695818, -0.71890465, 0.054567103, -1.1693306, -0.63066786, 0.13782478, 0.48278863, 0.1674353, 0.0030795904, -0.080294741, -0.38937545, -0.38834293, 0.047059761, -0.3760848, -0.087383073, 0.20880124, 0.50422385, 0.11307599, -0.11171444, 0.60360556, 0.59625438, -1.033187, -0.19620808, 0.21645191, 0.71882191, -0.36890802, 0.67597845, -0.11153517]),
         (-7.0929988, [0.72195852, 0.027102204, -0.82646984, 0.19230246, -1.2147363, -0.71129976, -0.03663105, 0.58621123, 0.26137716, 0.048844662, -0.16529616, -0.54947779, -0.34188838, 0.05590724, -0.37638041, -0.099045174, 0.30498934, 0.53613387, 0.21776126, 0.0075883059, 0.65037375, 0.41169586, -1.0676907, -0.14614811, 0.46118706, 0.8524756, -0.27472063, 0.78974397, -0.064394856]),
     ]},
    {"platt": {"quiet": (0.92606792, -0.30663767), "normal": (0.77628528, -0.2999404),
               "viral": (0.77696661, -0.28521499), "none": (0.84631182, -0.22288479)},
     "models": [
         (-7.9484368, [0.96265689, 0.26072099, -0.64522028, 0.33631573, -1.6195509, -0.45901695, 0.21637683, 0.39272193, -0.042083286, -0.065748985, -0.41120265, -0.46276582, -0.56721619, 0.55068446, -0.38500776, -5.519192e-06, 0.073973311, 0.98643799, 0.076863006, -0.26317563, 1.0171057, 0.54621531, -1.5314598, -0.6416058, 0.16072715, 1.0147702, -0.57845286, 1.0394976, -0.41386649]),
         (-7.9619802, [0.91463809, 0.32427991, -0.51171317, 0.33291992, -1.5324657, -0.29976255, 0.27459645, 0.18579062, -0.095088179, 0.085334909, -0.20208416, -0.48678843, -0.50166449, 0.59724018, -0.13538301, -0.13340856, 0.019264899, 1.0322743, 0.23850855, -0.20376208, 0.82014448, 0.52476571, -1.5409784, -0.40157991, 0.37503874, 0.90937928, -0.72664096, 1.1167405, -0.49787545]),
         (-7.8532317, [0.97270683, -0.016758153, -0.78347111, 0.44461608, -1.874828, -0.54237065, 0.2288524, 0.41908143, -0.021195392, -0.047532222, -0.19520703, -0.50761175, -0.58771389, 0.27862486, -0.64257318, -0.012441512, 0.083748522, 0.89320432, 0.20440322, -0.23602818, 0.83030076, 0.51429524, -1.6281588, -0.51677211, 0.3429047, 1.0729532, -0.56359075, 1.1541272, -0.26264279]),
         (-7.9015978, [0.88489129, 0.052198337, -0.6849692, 0.15000805, -1.8619501, -0.53696559, 0.23858674, 0.40726352, -0.083016023, -0.1355485, -0.17744313, -0.49681229, -0.48813563, 0.29830009, -0.58972249, 0.1107223, 0.01821226, 0.84817425, 0.19659416, -0.26123451, 1.0097211, 0.61769257, -1.5761309, -0.32890995, 0.30928032, 0.94445982, -0.48091689, 1.0105263, -0.28854434]),
         (-7.7514392, [0.99732758, 0.0047402238, -0.81787182, 0.21302006, -1.8749802, -0.60475846, 0.07792863, 0.52138172, -0.0044586486, -0.084505168, -0.32632167, -0.64390983, -0.4468729, 0.32778176, -0.58392594, -0.098740109, 0.10808412, 0.84781487, 0.28637896, -0.13987738, 1.0118989, 0.45773504, -1.5844741, -0.34943396, 0.537321, 1.0873989, -0.4295365, 1.1605123, -0.25709123]),
     ]},
]
W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
WSUM = [0.0]
for _w in W:
    WSUM.append(WSUM[-1] + _w)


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
    sess = []
    for g in games:
        seg = segment(g)
        if int(g.get("visits", 0)) < 25000:
            sess.append(float(g.get("avg_session_min", 0.0)))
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
    if len(sess) > 1:
        sm = mean(sess)
        sd = math.sqrt(mean([(x - sm) ** 2 for x in sess])) or 1.0
    else:
        sd = 1.0
    return {
        "drift": drift,
        "total_growth": total_growth,
        "est_slope_med": median(est),
        "elig_slope_med": median(eli),
        "strong_share": strong / elig_n if elig_n else 0.0,
        "sess_med": median(sess),
        "sess_sd": sd,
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
    w = len(seg) / (len(seg) + 4.0)
    b = w * b + (1.0 - w) * ctx["drift"]
    b = max(-0.20, min(0.35, b))
    phi_i = max(0.50, min(0.97, PHI + DELTA * (durability01(game) - 0.5)))
    total = 0.0
    s = 0.0
    ph = 1.0
    for _h in range(30):
        ph *= phi_i
        s += ph
        total += math.expm1(max(-3.0, min(12.0, level + b * s)))
    return max(0.0, total)


def game_features(game, ctx, post, logr):
    seg = segment(game)
    visits = int(game.get("visits", 0))
    need = max(1, 100000 - visits)
    slope7 = seg_slope(seg, last=7)
    if len(seg) >= 6:
        h = len(seg) // 2
        accel = seg_slope(seg[-h:]) - seg_slope(seg[:h])
    else:
        accel = 0.0
    ups = trans = 0
    for i in range(1, len(seg)):
        if seg[i] > 0 or seg[i - 1] > 0:
            trans += 1
            ups += 1 if seg[i] > seg[i - 1] else 0
    mx = max(seg) if seg else 0
    med = median(seg) if seg else 0.0
    imax = seg.index(mx) if seg else 0
    recent3 = mean(seg[-3:]) if seg else 0.0
    after = seg[imax + 1:]
    plateau = (mean(after) / (mx + 1.0)) if after else 1.0
    fav = float(game.get("favorites", 0)) / max(1, visits)
    ses = float(game.get("avg_session_min", 0.0))
    age = int(game.get("days_since_release", 1))
    dur = durability01(game)
    daily = [max(0, int(v)) for v in game.get("daily_visits", [])]
    zp = 0
    for v in daily:
        if v == 0:
            zp += 1
        else:
            break
    h2 = max(1, len(seg) // 2)
    launch7 = 1.0 if age <= 7 else 0.0
    return {
        "logr": logr,
        "slope7": slope7,
        "accel": accel,
        "up_frac": ups / trans if trans else 0.0,
        "log_spike": math.log((mx + 1.0) / (med + 1.0)),
        "spike_drop": (mx - recent3) / (mx + 1.0) if mx else 0.0,
        "days_since_max": float(len(seg) - 1 - imax) if seg else 0.0,
        "plateau": plateau,
        "log_level_need": math.log((recent3 + 1.0) / (need / 30.0)),
        "fav_ratio": fav,
        "sess_z": (ses - ctx["sess_med"]) / ctx["sess_sd"],
        "log_age": math.log1p(age),
        "launch": 1.0 if age <= 14 else 0.0,
        "slope_rel": slope7 - ctx["drift"],
        "slope_x_dur": slope7 * dur,
        "log_visits": math.log1p(visits),
        "log_recent3": math.log1p(recent3),
        "log_ratio_w": math.log((sum(seg[-h2:]) + 1.0) / (sum(seg[:h2]) + 1.0)) if seg else 0.0,
        "zero_prefix": float(zp),
        "recent7_share": (sum(seg[-7:]) / (sum(seg) + 1.0)) if seg else 0.0,
        "max_share": (mx / (sum(seg) + 1.0)) if seg else 0.0,
        "post_viral": post["viral"],
        "post_none": post["none"],
        "launch_level": math.log1p(recent3) * launch7,
        "launch_dur": launch7 * dur,
        "last3_min_log": math.log1p(min(seg[-3:])) if seg else 0.0,
        "seg_minmax": (min(seg) / (mx + 1.0)) if seg else 0.0,
        "dur_x_level": dur * math.log1p(recent3),
        "age1_level": math.log1p(seg[-1]) if (seg and age <= 2) else 0.0,
    }


def breakout_probs(games, ctx, post):
    ids, probs, ratios = [], [], []
    for game in games:
        try:
            visits = int(game.get("visits", 0))
            gid = game.get("id")
            if visits >= 25000 or not isinstance(gid, str):
                continue
            need = max(1, 100000 - visits)
            p30 = project30(game, ctx)
            logr = math.log((p30 + 1.0) / need)
            feats = game_features(game, ctx, post, logr)
            z = [(feats[k] - MU[j]) / SD[j] for j, k in enumerate(FEATS)]
            p_ens = []
            for ens in ENSEMBLES:
                raw = mean([sigmoid(b + sum(wj * zj for wj, zj in zip(w, z)))
                            for b, w in ens["models"]])
                pc = max(1e-9, min(1.0 - 1e-9, raw))
                x = math.log(pc / (1.0 - pc))
                p_ens.append(sum(post[t] * sigmoid(ens["platt"][t][0] * x + ens["platt"][t][1])
                                 for t in TYPES))
            ids.append(gid)
            probs.append(mean(p_ens))
            ratios.append(p30 / need)
        except Exception:
            continue
    order = sorted(range(len(ids)), key=lambda i: (-probs[i], ids[i]))
    return ([ids[i] for i in order], [probs[i] for i in order],
            [ratios[i] for i in order])


def enum_choose_L(probs_sorted, post):
    top = probs_sorted[:10]
    rest = probs_sorted[10:]
    cap = 19
    dp = [0.0] * (cap + 1)
    dp[0] = 1.0
    for p in rest:
        ndp = [0.0] * (cap + 1)
        for k in range(cap + 1):
            if dp[k] == 0.0:
                continue
            ndp[k] += dp[k] * (1.0 - p)
            ndp[min(cap, k + 1)] += dp[k] * p
        dp = ndp
    masks = []
    for mask in range(1 << len(top)):
        prob = 1.0
        b_top = 0
        nums = [0.0] * 11
        run = 0.0
        for i, p in enumerate(top):
            hit = (mask >> i) & 1
            prob *= p if hit else (1.0 - p)
            b_top += hit
            if hit:
                run += W[i]
            nums[i + 1] = run
        masks.append((prob, b_top, nums))
    exp_pts = [0.0] * 11
    for t in TYPES:
        lo, hi = RANGE[t]
        denom_p = 0.0
        acc = [0.0] * 11
        for prob, b_top, nums in masks:
            for k in range(cap + 1):
                if dp[k] == 0.0:
                    continue
                b_tot = b_top + k
                if b_tot < lo or b_tot > hi:
                    continue
                pr = prob * dp[k]
                denom_p += pr
                if b_tot == 0:
                    acc[0] += pr * 5.0
                    continue
                den_base = min(b_tot, 10)
                for L in range(11):
                    den = WSUM[max(L, den_base)]
                    score = nums[L] / den if den else 0.0
                    passed = (score >= 0.2) + (score >= 0.4) + (score >= 0.6)
                    acc[L] += pr * 2.0 * passed
        if denom_p > 1e-12:
            for L in range(11):
                exp_pts[L] += post[t] * acc[L] / denom_p
    return max(range(11), key=lambda L: (exp_pts[L], -L))


def predict(games):
    if not games:
        return []
    ctx = snap_features(games)
    post = type_posterior(ctx)
    ids, probs, ratios = breakout_probs(games, ctx, post)
    if not ids:
        return []
    if len(games) < 50:
        picks = [g for g, r in zip(ids, ratios) if r >= 0.4][:10]
        if not picks:
            best = max(range(len(ids)), key=lambda i: ratios[i])
            if ratios[best] >= 0.25:
                picks = [ids[best]]
        return picks
    if sum(probs) < 0.5 and max(probs) < 0.25:
        return []
    L = enum_choose_L(probs, post)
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
