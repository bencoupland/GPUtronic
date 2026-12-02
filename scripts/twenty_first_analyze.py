#!/usr/bin/env python3
"""Figures for the twenty-first pass. Definitions are fixed here.

Fixed-count scatter. The rate state is restarted at the end of calibration,
and the smoke at 500 us showed z_raw at the ceiling for the first few
milliseconds. Scored samples are those with t_ms >= 100. The population
standard deviation is quoted for that span, and again on every
non-overlapping 500 ms block inside it. The whole-file SD, including the
restart, is recorded and is not the band test. "Inside the 0.08 band" on
one hold means at least 95% of scored samples satisfy
|z_raw - median(z_raw)| <= 0.08. A window is inside the band only if every
hold at that window meets it.

Autocorrelation. z_raw is taken to a 4 ms grid (last sample in each bin,
gaps hold the previous value). The coefficient at lag k samples is
sum((x[i]-mean)*(x[i+k]-mean)) / sum((x[i]-mean)^2), lags 50 ms through
400 ms in steps of 4 ms. The quoted lag is the maximum. A 136 ms or 48 ms
wave is present when that lag is a local peak against the points 8 ms away
and the coefficient is at least 0.20. 136 ms is lag 34. 48 ms is lag 12.

Held-count delay, rising 1.0 to 1.2 step only. The event is schedule time
15000 ms. The pre-step z_raw is the last sample at or before that time.
The first Z change is the next sample whose z_raw differs by at least
5e-6, matching the fourteenth-pass threshold. Half the change is the first
sample in the next 80 ms that reaches halfway from that pre-step value to
the maximum z_raw in that 80 ms. If Z does not rise, or the halfway value
is not reached, the half-change is absent. "In windows" divides the delay
by the median gap between rate_ema changes on that run.

The fourteenth-pass half-change, halfway to the extreme z_raw in the next
80 ms, is recorded as half_ms. On a short window that extreme is a noise
spike, so the frame test does not use it. The settled half-change is
halfway from the median z_raw in the last 3 s before the step to the
median in the 20–40 s load hold. A window is fast enough for a 16.7 ms
frame when that settled median, across the five repeats, is under 16.7 ms.

The recommended period is the shortest window that is inside the band and
fast enough. If none is, the result is that statement, not a number.
Clusters: sort rate_ref, and split at the largest gap if that gap is wider
than 0.5 million pulses/s and both sides are non-empty. Otherwise one cluster.
"""

import csv
import math
import os
import statistics
import sys
from collections import defaultdict


STEP_T = 15000.0
HALF_WINDOW_MS = 80.0
BAND = 0.08
INSIDE_FRAC = 0.95
FRAME_MS = 16.7
WAVE_AC = 0.20
WINDOWS = (500, 1000, 2000, 4000, 8000)


def pstdev(xs):
    if len(xs) < 2:
        return float("nan")
    return statistics.pstdev(xs)


def load_trace(path):
    rows = []
    with open(path, newline="") as f:
        for rec in csv.DictReader(f):
            rows.append({
                "t": float(rec["t_ms"]),
                "scale": float(rec["scale"]),
                "z": float(rec["z_raw"]),
                "sms": int(float(rec["active_sms"])),
                "ema": float(rec["rate_ema"]),
            })
    return rows


def parse_stdout(path):
    rate_ref = None
    n_ff = None
    hold_n = None
    rate_line = ""
    with open(path, errors="replace") as f:
        for line in f:
            if "[CAL] rate_ref=" in line and "tensor" not in line:
                rate_ref = float(line.split("rate_ref=")[1].split()[0])
            if "[CAL]" in line and "n_ff=" in line and "cuda" in line:
                n_ff = float(line.split("n_ff=")[1].split()[0])
            if line.startswith("[HOLD]"):
                hold_n = int(line.split("rounded n_ff", 1)[1].split()[0])
            if "[RATE]" in line:
                rate_line = line.strip()
    return rate_ref, n_ff, hold_n, rate_line


def downsample(rows, bin_ms=4.0):
    if not rows:
        return []
    t0 = rows[0]["t"]
    last_z = {}
    for rec in rows:
        k = int((rec["t"] - t0) / bin_ms)
        last_z[k] = rec["z"]
    n = max(last_z) + 1 if last_z else 0
    out = []
    z = rows[0]["z"]
    for k in range(n):
        if k in last_z:
            z = last_z[k]
        out.append(z)
    return out


def autocorr(zs):
    n = len(zs)
    if n < 10:
        return {}
    mean = sum(zs) / n
    den = sum((z - mean) ** 2 for z in zs)
    if den <= 0:
        return {}
    out = {}
    # 50..400 ms on a 4 ms grid: samples 12..100, but 48 ms is sample 12
    # and we also want 48, so start at 40 ms (sample 10) through 400.
    for lag_ms in range(40, 404, 4):
        k = lag_ms // 4
        if k >= n:
            break
        num = 0.0
        for i in range(n - k):
            num += (zs[i] - mean) * (zs[i + k] - mean)
        out[lag_ms] = num / den
    return out


def local_peak(ac, lag):
    if lag not in ac or lag - 8 not in ac or lag + 8 not in ac:
        return False
    return ac[lag] >= WAVE_AC and ac[lag] > ac[lag - 8] and ac[lag] > ac[lag + 8]


def block_sds(rows, block=500.0):
    if not rows:
        return []
    t0 = rows[0]["t"]
    t1 = rows[-1]["t"]
    sds = []
    t = t0
    while t + block <= t1 + 1e-9:
        zs = [rec["z"] for rec in rows if t <= rec["t"] < t + block]
        if len(zs) >= 10:
            sds.append(pstdev(zs))
        t += block
    return sds


def ema_gap(rows):
    gaps = []
    prev_t = None
    prev = None
    for rec in rows:
        if prev is None or rec["ema"] != prev:
            if prev_t is not None:
                gaps.append(rec["t"] - prev_t)
            prev = rec["ema"]
            prev_t = rec["t"]
    if not gaps:
        return float("nan")
    return statistics.median(gaps)


def inside_frac(zs):
    if not zs:
        return float("nan")
    med = statistics.median(zs)
    return sum(1 for z in zs if abs(z - med) <= BAND) / len(zs)


def analyze_hold(rows):
    zs = [rec["z"] for rec in rows]
    counts = sorted(set(rec["sms"] for rec in rows))
    ac = autocorr(downsample(rows))
    strongest = None
    if ac:
        # Quote the strongest lag from 50 to 400 ms. 40 and 48 stay available.
        candidates = {k: v for k, v in ac.items() if 50 <= k <= 400}
        if candidates:
            strongest = max(candidates, key=candidates.get)
    sds = block_sds(rows)
    return {
        "n": len(rows),
        "span_ms": (rows[-1]["t"] - rows[0]["t"]) if rows else 0.0,
        "counts": counts,
        "sd": pstdev(zs),
        "sd500_median": statistics.median(sds) if sds else float("nan"),
        "sd500_min": min(sds) if sds else float("nan"),
        "sd500_max": max(sds) if sds else float("nan"),
        "sd500_n": len(sds),
        "inside": inside_frac(zs),
        "ac": ac,
        "lag": strongest,
        "ac_lag": ac.get(strongest) if strongest is not None else float("nan"),
        "ac48": ac.get(48, float("nan")),
        "ac136": ac.get(136, float("nan")),
        "ac272": ac.get(272, float("nan")),
        "wave48": local_peak(ac, 48),
        "wave136": local_peak(ac, 136),
        "win_ms": ema_gap(rows),
    }


def analyze_step(rows):
    pre = None
    for rec in rows:
        if rec["t"] <= STEP_T:
            pre = rec["z"]
    if pre is None:
        return None
    first = None
    for rec in rows:
        if rec["t"] <= STEP_T:
            continue
        if abs(rec["z"] - pre) >= 5e-6:
            first = rec["t"] - STEP_T
            break
    post = [rec for rec in rows if STEP_T < rec["t"] <= STEP_T + HALF_WINDOW_MS]
    extreme = max((rec["z"] for rec in post), default=None)
    half = None
    if extreme is not None and extreme > pre:
        level = pre + 0.5 * (extreme - pre)
        for rec in post:
            if rec["z"] >= level:
                half = rec["t"] - STEP_T
                break
    counts = sorted(set(rec["sms"] for rec in rows))
    win = ema_gap(rows)
    # Settled levels. The extreme inside 80 ms is a noise spike when the
    # window is short (z_raw reached 4 on a 500 us run). The load level is
    # the median from 20 s to 40 s, inside the 15–45 s scale 1.2 hold and
    # after the step has had time to fill. The pre-step level is the median
    # from 12 s to 15 s. Half the change is the first time a 4-sample median
    # reaches the midpoint. That is the delay quoted for the frame. The
    # extreme-based half above stays in the table so it can be set beside
    # the fourteenth pass.
    pre_zs = [rec["z"] for rec in rows if 12000.0 <= rec["t"] < STEP_T]
    post_zs = [rec["z"] for rec in rows if 20000.0 <= rec["t"] < 40000.0]
    pre_med = statistics.median(pre_zs) if pre_zs else float("nan")
    post_med = statistics.median(post_zs) if post_zs else float("nan")
    settled_half = None
    if pre_zs and post_zs and post_med > pre_med:
        level = pre_med + 0.5 * (post_med - pre_med)
        buf = []
        for rec in rows:
            if rec["t"] <= STEP_T:
                continue
            buf.append(rec["z"])
            if len(buf) > 4:
                buf.pop(0)
            if statistics.median(buf) >= level:
                settled_half = rec["t"] - STEP_T
                break
    return {
        "pre": pre,
        "first_ms": first,
        "half_ms": half,
        "extreme": extreme,
        "pre_med": pre_med,
        "post_med": post_med,
        "settled_half_ms": settled_half if settled_half is not None else float("nan"),
        "counts": counts,
        "win_ms": win,
        "first_win": (first / win) if first is not None and win and win > 0 else float("nan"),
        "half_win": (half / win) if half is not None and win and win > 0 else float("nan"),
        "settled_half_win": (settled_half / win) if settled_half is not None and win and win > 0 else float("nan"),
    }


def clusters(values):
    pts = sorted(v for v in values if v is not None)
    if len(pts) < 2:
        return [("one", pts)]
    gap_i = max(range(len(pts) - 1), key=lambda i: pts[i + 1] - pts[i])
    gap = pts[gap_i + 1] - pts[gap_i]
    if gap <= 0.5e6:
        return [("one", pts)]
    low, high = pts[: gap_i + 1], pts[gap_i + 1 :]
    if not low or not high:
        return [("one", pts)]
    return [("low", low), ("high", high)]


def cluster_of(rate, groups):
    if rate is None or len(groups) == 1:
        return groups[0][0]
    # Assign by nearest side median.
    best = None
    best_d = None
    for name, pts in groups:
        med = statistics.median(pts)
        d = abs(rate - med)
        if best_d is None or d < best_d:
            best, best_d = name, d
    return best


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "/media/dad/1TB HDD/GPUtronic-logs/2026-12-01_twenty-first-pass"
    holds = []
    steps = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        trace = os.path.join(d, "trace.csv")
        stdout = os.path.join(d, "stdout.txt")
        if not (os.path.isdir(d) and os.path.isfile(trace) and os.path.isfile(stdout)):
            continue
        rate_ref, n_ff, hold_n, rate_line = parse_stdout(stdout)
        rows = load_trace(trace)
        if name.startswith("hold-"):
            # hold-r0-w0500-nff or hold-r0-w0500-82
            parts = name.split("-")
            scored = [rec for rec in rows if rec["t"] >= 100.0]
            fig = analyze_hold(scored if scored else rows)
            fig["whole_sd"] = pstdev([rec["z"] for rec in rows])
            fig["whole_n"] = len(rows)
            fig.update({
                "name": name,
                "repeat": int(parts[1][1:]),
                "window": int(parts[2][1:]),
                "count_kind": parts[3],
                "rate_ref": rate_ref,
                "n_ff": n_ff,
                "hold_n": hold_n,
                "rate_line": rate_line,
            })
            holds.append(fig)
        elif name.startswith("step-"):
            parts = name.split("-")
            fig = analyze_step(rows)
            if fig is None:
                continue
            fig.update({
                "name": name,
                "repeat": int(parts[1][1:]),
                "window": int(parts[2][1:]),
                "rate_ref": rate_ref,
                "n_ff": n_ff,
                "hold_n": hold_n,
                "rate_line": rate_line,
            })
            steps.append(fig)

    groups = clusters([h["rate_ref"] for h in holds] + [s["rate_ref"] for s in steps])
    for rec in holds + steps:
        rec["cluster"] = cluster_of(rec["rate_ref"], groups)

    hold_path = os.path.join(root, "hold-figures.csv")
    with open(hold_path, "w", newline="") as f:
        fields = ["name", "repeat", "window", "count_kind", "cluster", "rate_ref", "n_ff",
                  "hold_n", "counts", "n", "span_ms", "sd", "whole_n", "whole_sd",
                  "sd500_n", "sd500_median", "sd500_min", "sd500_max", "inside", "lag",
                  "ac_lag", "ac48", "ac136", "ac272", "wave48", "wave136", "win_ms"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for h in holds:
            row = dict(h)
            row["counts"] = " ".join(str(c) for c in h["counts"])
            for k in ("sd", "whole_sd", "sd500_median", "sd500_min", "sd500_max", "inside",
                      "ac_lag", "ac48", "ac136", "ac272", "win_ms"):
                row[k] = fmt(h[k])
            row["rate_ref"] = fmt(h["rate_ref"], 1)
            row["n_ff"] = fmt(h["n_ff"], 1)
            w.writerow({k: row[k] for k in fields})

    step_path = os.path.join(root, "step-figures.csv")
    with open(step_path, "w", newline="") as f:
        fields = ["name", "repeat", "window", "cluster", "rate_ref", "n_ff", "hold_n",
                  "counts", "pre", "extreme", "first_ms", "half_ms", "first_win",
                  "half_win", "pre_med", "post_med", "settled_half_ms",
                  "settled_half_win", "win_ms"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in steps:
            row = dict(s)
            row["counts"] = " ".join(str(c) for c in s["counts"])
            for k in ("pre", "extreme", "first_ms", "half_ms", "first_win", "half_win",
                      "pre_med", "post_med", "settled_half_ms", "settled_half_win", "win_ms"):
                row[k] = fmt(s[k])
            row["rate_ref"] = fmt(s["rate_ref"], 1)
            row["n_ff"] = fmt(s["n_ff"], 1)
            w.writerow({k: row[k] for k in fields})

    print(f"holds {len(holds)} steps {len(steps)}")
    print("clusters:")
    for name, pts in groups:
        if not pts:
            continue
        print(f"  {name} n={len(pts)} min={min(pts):.0f} median={statistics.median(pts):.0f} max={max(pts):.0f}")

    print("\nwindow count inside_runs sd_median sd500_median lag wave136 wave48")
    by = defaultdict(list)
    for h in holds:
        by[(h["window"], h["count_kind"])].append(h)
    for win in WINDOWS:
        for kind in ("nff", "82"):
            hs = by.get((win, kind), [])
            if not hs:
                continue
            inside_n = sum(1 for h in hs if h["inside"] >= INSIDE_FRAC)
            sds = [h["sd"] for h in hs if not math.isnan(h["sd"])]
            sd500 = [h["sd500_median"] for h in hs if not math.isnan(h["sd500_median"])]
            lags = [h["lag"] for h in hs if h["lag"] is not None]
            print(f"{win:5d} {kind:3s} {inside_n}/{len(hs)} "
                  f"sd={statistics.median(sds):.4f} sd500={statistics.median(sd500):.4f} "
                  f"lag={statistics.median(lags) if lags else float('nan'):.0f} "
                  f"w136={sum(h['wave136'] for h in hs)}/{len(hs)} "
                  f"w48={sum(h['wave48'] for h in hs)}/{len(hs)}")

    print("\nwindow half_median first_median reached fast inside")
    recommend = None
    for win in WINDOWS:
        hs = [h for h in holds if h["window"] == win]
        ss = [s for s in steps if s["window"] == win]
        inside = bool(hs) and all(h["inside"] >= INSIDE_FRAC for h in hs)
        halves = [s["half_ms"] for s in ss if s["half_ms"] is not None and not math.isnan(s["half_ms"])]
        settled = [s["settled_half_ms"] for s in ss if s["settled_half_ms"] is not None and not math.isnan(s["settled_half_ms"])]
        firsts = [s["first_ms"] for s in ss if s["first_ms"] is not None]
        reached = len(halves)
        half_med = statistics.median(halves) if halves else float("nan")
        settled_med = statistics.median(settled) if settled else float("nan")
        first_med = statistics.median(firsts) if firsts else float("nan")
        fast = len(settled) >= 4 and settled_med < FRAME_MS
        print(f"{win:5d} extreme_half={fmt(half_med, 2)} settled_half={fmt(settled_med, 2)} "
              f"first={fmt(first_med, 2)} reached={reached}/{len(ss)} fast={fast} inside={inside}")
        if recommend is None and inside and fast:
            recommend = win
    if recommend is None:
        print("VERDICT none: scatter reaches the 0.08 band before the window is fast enough, or a window is missing")
    else:
        print(f"VERDICT recommend {recommend} us")
    print("caveat: pulse batch and control cache are 1 ms, so a 500 us window is not a 500 us publish")


if __name__ == "__main__":
    main()
