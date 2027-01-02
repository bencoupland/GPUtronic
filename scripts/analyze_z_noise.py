#!/usr/bin/env python3
"""Score hold CSVs for Z placement and desktop-noise rhythm. No numpy.

Usage:
  python3 scripts/analyze_z_noise.py OUT.txt HOLD.csv [HOLD.csv ...]

Each CSV is a Gold tick file with columns time_s, z_raw, z_hat, ..., rate_ema.
The score window is 8 s to 300 s. The script prints the same lines it writes.
"""
import math
import os
import sys

T0 = 8.0
T1 = 300.0
BIN = 0.010  # 10 ms


def fft(a):
    n = len(a)
    if n == 1:
        return a
    even = fft(a[0::2])
    odd = fft(a[1::2])
    out = [0] * n
    for k in range(n // 2):
        ang = -2.0 * math.pi * k / n
        w = complex(math.cos(ang), math.sin(ang)) * odd[k]
        out[k] = even[k] + w
        out[k + n // 2] = even[k] - w
    return out


def next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def analyze(path):
    n = 0
    zsum = 0.0
    z2 = 0.0
    rsum = 0.0
    isum = 0.0
    csum = 0.0
    below = inside = above = 0
    # histogram of Z in 0.01 bins from 1.20 to 1.80
    hist = [0] * 61
    # 10 ms bins
    bins_z = []
    bins_r = []
    b_n = 0
    b_z = 0.0
    b_r = 0.0
    b_end = T0 + BIN
    zmin = 9.0
    zmax = 0.0
    with open(path) as f:
        header = f.readline()
        for line in f:
            # time_s,z_raw,z_hat,dzdt,rate_ema,active_sms,error,integral,...
            p = line.split(",")
            t = float(p[0])
            if t < T0:
                continue
            if t > T1:
                break
            z = float(p[2])
            rate = float(p[4])
            sms = float(p[5])
            integ = float(p[7])
            n += 1
            zsum += z
            z2 += z * z
            rsum += rate
            isum += integ
            csum += sms
            if z < zmin:
                zmin = z
            if z > zmax:
                zmax = z
            if abs(z - 1.5) <= 0.08:
                inside += 1
            elif z < 1.42:
                below += 1
            else:
                above += 1
            bi = int((z - 1.20) / 0.01)
            if 0 <= bi < len(hist):
                hist[bi] += 1
            while t >= b_end and b_end <= T1 + 1e-9:
                if b_n:
                    bins_z.append(b_z / b_n)
                    bins_r.append(b_r / b_n)
                else:
                    bins_z.append(bins_z[-1] if bins_z else z)
                    bins_r.append(bins_r[-1] if bins_r else rate)
                b_n = 0
                b_z = 0.0
                b_r = 0.0
                b_end += BIN
            b_n += 1
            b_z += z
            b_r += rate
    mean = zsum / n
    var = max(0.0, z2 / n - mean * mean)
    # median from histogram
    half = n / 2.0
    acc = 0
    median = None
    for i, c in enumerate(hist):
        acc += c
        if acc >= half:
            median = 1.20 + (i + 0.5) * 0.01
            break
    # peak histogram bin
    peak_i = max(range(len(hist)), key=lambda i: hist[i])
    peak_z = 1.20 + (peak_i + 0.5) * 0.01
    peak_share = 100.0 * hist[peak_i] / n

    # autocorrelation of demeaned 10 ms Z, lags in bins
    m = len(bins_z)
    mu = sum(bins_z) / m
    x = [v - mu for v in bins_z]
    denom = sum(v * v for v in x) or 1.0
    def ac(lag):
        if lag <= 0 or lag >= m:
            return 0.0
        s = 0.0
        for i in range(m - lag):
            s += x[i] * x[i + lag]
        return s / denom

    lags = {
        "10ms": 1,
        "16.7ms": 2,   # nearest 10 ms bin to 60 Hz; also report 20 ms
        "20ms": 2,
        "50ms": 5,
        "100ms": 10,
        "136ms": 14,
        "250ms": 25,
        "500ms": 50,
        "1s": 100,
    }
    # better 60 Hz: interpolate? keep 10 ms and also compute lag 2 (20 ms) and a 1-bin note
    acs = {k: ac(v) for k, v in lags.items()}
    # search strongest lag from 1 to 200 bins (2 s), excluding lag 0
    best_lag = 1
    best_ac = -2.0
    ac_curve = []
    for lag in range(1, 201):
        a = ac(lag)
        ac_curve.append(a)
        if a > best_ac:
            best_ac = a
            best_lag = lag

    # spectrum of demeaned 10 ms Z
    nfft = next_pow2(m)
    seq = [complex(v, 0.0) for v in x] + [0j] * (nfft - m)
    spec = fft(seq)
    # power, skip DC
    freqs = []
    powers = []
    # 10 ms bin -> fs=100 Hz, Nyquist 50 Hz
    fs = 1.0 / BIN
    half_n = nfft // 2
    for k in range(1, half_n):
        pwr = (spec[k].real ** 2 + spec[k].imag ** 2) / nfft
        freqs.append(k * fs / nfft)
        powers.append(pwr)
    # top 5 peaks, requiring local max and freq>=0.2 Hz
    peaks = []
    for i in range(1, len(powers) - 1):
        if freqs[i] < 0.2:
            continue
        if powers[i] >= powers[i - 1] and powers[i] >= powers[i + 1]:
            peaks.append((powers[i], freqs[i]))
    peaks.sort(reverse=True)
    top = peaks[:6]
    # power near 60 Hz is above Nyquist; 60 Hz aliases. Report power near 1, 2, 5, 10, 30 Hz
    def band_power(f0, df=0.3):
        s = 0.0
        c = 0
        for f, pwr in zip(freqs, powers):
            if abs(f - f0) <= df:
                s += pwr
                c += 1
        return s / c if c else 0.0

    total_p = sum(powers) or 1.0
    return {
        "n": n,
        "mean_z": mean,
        "std_z": math.sqrt(var),
        "median_z": median,
        "min_z": zmin,
        "max_z": zmax,
        "in_band": 100.0 * inside / n,
        "below": 100.0 * below / n,
        "above": 100.0 * above / n,
        "mean_rate": rsum / n,
        "mean_i": isum / n,
        "mean_n": csum / n,
        "peak_z": peak_z,
        "peak_share": peak_share,
        "bins": m,
        "ac": acs,
        "best_lag_s": best_lag * BIN,
        "best_ac": best_ac,
        "top_peaks": top,
        "p_1hz": band_power(1.0),
        "p_2hz": band_power(2.0),
        "p_5hz": band_power(5.0),
        "p_10hz": band_power(10.0),
        "p_30hz": band_power(30.0),
        "total_p": total_p,
        "hist": hist,
    }


def main():
    if len(sys.argv) < 3:
        print("usage: python3 scripts/analyze_z_noise.py OUT.txt HOLD.csv [HOLD.csv ...]", file=sys.stderr)
        return 1
    out_path = sys.argv[1]
    lines = []
    for path in sys.argv[2:]:
        name = os.path.basename(path)
        print(f"analyze {name}", flush=True)
        r = analyze(path)
        lines.append(f"RUN {name}")
        lines.append(
            f"  n={r['n']} meanZ={r['mean_z']:.4f} medianZ={r['median_z']:.3f} "
            f"stdZ={r['std_z']:.4f} minZ={r['min_z']:.3f} maxZ={r['max_z']:.3f} "
            f"in_band={r['in_band']:.1f} below={r['below']:.1f} above={r['above']:.1f}"
        )
        lines.append(
            f"  mean_rate={r['mean_rate']:.1f} mean_i={r['mean_i']:.4f} mean_n={r['mean_n']:.2f} "
            f"hist_peak_z={r['peak_z']:.3f} hist_peak_share={r['peak_share']:.1f}"
        )
        ac = r["ac"]
        lines.append(
            "  ac "
            + " ".join(f"{k}={ac[k]:.3f}" for k in ["10ms", "20ms", "50ms", "100ms", "136ms", "250ms", "500ms", "1s"])
        )
        lines.append(f"  best_ac lag_s={r['best_lag_s']:.2f} ac={r['best_ac']:.3f}")
        peak_s = ", ".join(f"{f:.2f}Hz:{p:.4g}" for p, f in r["top_peaks"])
        lines.append(f"  spectrum_peaks {peak_s}")
        lines.append(
            f"  band_power 1Hz={r['p_1hz']:.4g} 2Hz={r['p_2hz']:.4g} 5Hz={r['p_5hz']:.4g} "
            f"10Hz={r['p_10hz']:.4g} 30Hz={r['p_30hz']:.4g} total={r['total_p']:.4g}"
        )
        # compact histogram shares for 1.40-1.60
        shares = []
        for i, c in enumerate(r["hist"]):
            z = 1.20 + (i + 0.5) * 0.01
            if 1.40 <= z <= 1.60:
                shares.append(f"{z:.2f}:{100.0 * c / r['n']:.1f}")
        lines.append("  hist " + " ".join(shares))
        print("\n".join(lines[-8:]), flush=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
