#!/usr/bin/env python3
"""Undervisited Radar forecaster (baseline version).

Reads a snapshot of game records and ranks eligible games by a damped
growth projection against the visits still needed to break out.
"""
import json
import math
import os
import sys


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def segment(game):
    daily = [max(0, int(v)) for v in game.get("daily_visits", [])]
    age = int(game.get("days_since_release", len(daily) or 1))
    if 0 < age <= len(daily):
        return daily[len(daily) - age:]
    return daily


def log_slope(seg):
    n = len(seg)
    if n < 3:
        return 0.0
    ys = [math.log1p(v) for v in seg]
    mx = (n - 1) / 2.0
    my = mean(ys)
    den = sum((i - mx) ** 2 for i in range(n))
    if not den:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def durability01(game):
    visits = max(1, int(game.get("visits", 0)))
    fav = float(game.get("favorites", 0)) / visits
    ses = float(game.get("avg_session_min", 0.0))
    return max(0.0, min(1.0, (min(fav / 0.12, 1.5) + min(ses / 15.0, 1.5)) / 3.0))


def project30(game):
    seg = segment(game)
    if not seg:
        return 0.0
    level = mean(seg[-3:])
    if level <= 0:
        level = mean(seg)
    b = max(-0.12, min(0.35, log_slope(seg)))
    tau = 5.0 + 25.0 * durability01(game)
    total = 0.0
    expo = 0.0
    for t in range(1, 31):
        expo += b * math.exp(-t / tau)
        total += level * math.exp(max(-3.0, min(5.0, expo)))
    return total


def predict(games):
    scored = []
    for game in games:
        visits = int(game.get("visits", 0))
        if visits >= 25000:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        need = max(1, 100000 - visits)
        ratio = project30(game) / need
        seg = segment(game)
        mx = max(seg) if seg else 0
        med = sorted(seg)[len(seg) // 2] if seg else 0
        spike = math.log((mx + 1.0) / (med + 1.0)) if seg else 0.0
        score = math.log(ratio + 1e-9) + 0.3 * durability01(game) - 0.15 * spike
        scored.append((score, ratio, gid))
    scored.sort(key=lambda x: (-x[0], x[2]))
    picks = [gid for _s, ratio, gid in scored if ratio >= 0.6][:10]
    return picks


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
    in_dir = "/input"
    out_dir = "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if name.endswith(".in"):
            process_file(os.path.join(in_dir, name),
                         os.path.join(out_dir, name[:-3] + ".out"))


if __name__ == "__main__":
    main()
