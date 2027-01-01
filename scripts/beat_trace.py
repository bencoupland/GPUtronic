#!/usr/bin/env python3
"""Host tracer for the 31.25 s control-tick beat.

Off unless a campaign starts it. Gold prints the control-thread tid only
when GPUTRONIC_BEAT_TRACE=1.

The tracer uses CLOCK_MONOTONIC, the same clock Gold uses for tick gaps.
It records CLOCK_REALTIME beside it so a stall can be placed on the
journal clock. ftrace and perf are not used: this seat cannot open them.

Usage:
  python3 scripts/beat_trace.py self-test
  python3 scripts/beat_trace.py run --pid PID --gold-log PATH --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import deque
from pathlib import Path

BEAT_S = 31.25
WINDOW_S = 2.0
HOLD_S = 300.0
SAMPLE_S = 0.002
IRQ_SAMPLE_S = 0.010
PROC_SAMPLE_S = 0.020
ROLL_S = 4.0
ON_GRID_S = 2.0
STALL_RE = re.compile(
    r"\[STALL\] wall=([0-9.]+) mono=([0-9.]+) gap_us=([0-9.]+)"
)
BEAT_RE = re.compile(r"\[BEAT\] tid=(\d+) pid=(\d+)")
CLOCK_RE = re.compile(
    r"\[CLOCK\] when=(\w+) realtime=([0-9.]+) monotonic=([0-9.]+) offset_s=([0-9.\-]+)"
)

GPU_BDF = "0000:05:00.0"
ROOT_BDF = "0000:00:03.0"
AUDIO_BDF = "0000:05:00.1"


def clocks():
    wall = time.clock_gettime(time.CLOCK_REALTIME)
    mono = time.clock_gettime(time.CLOCK_MONOTONIC)
    return wall, mono, wall - mono


def predicted_beats(hold_s=HOLD_S, beat_s=BEAT_S):
    beats = []
    k = 1
    while True:
        t = k * beat_s
        if t - WINDOW_S >= hold_s:
            break
        if t + WINDOW_S > 0:
            beats.append(t)
        k += 1
        if k > 100:
            break
    return beats


def nearest_beat(t, beat_s=BEAT_S):
    if t < 0:
        return 0.0, abs(t)
    k = round(t / beat_s)
    centre = k * beat_s
    return centre, abs(t - centre)


def on_grid(t, beat_s=BEAT_S, window_s=ON_GRID_S):
    _, dist = nearest_beat(t, beat_s)
    return dist <= window_s


def halfway_times(hold_s=HOLD_S, beat_s=BEAT_S):
    out = []
    k = 1
    while True:
        t = (k + 0.5) * beat_s
        if t >= hold_s - 1.0:
            break
        out.append(t)
        k += 1
    return out


def read_text(path):
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def parse_interrupts(text):
    lines = text.splitlines()
    if not lines:
        return {}
    header = lines[0].split()
    ncpu = len(header)
    out = {}
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < ncpu + 2:
            continue
        irq = parts[0].rstrip(":")
        try:
            counts = [int(x) for x in parts[1 : 1 + ncpu]]
        except ValueError:
            continue
        name = " ".join(parts[1 + ncpu :])
        out[irq] = {"counts": counts, "name": name, "sum": sum(counts)}
    return out


def irq_delta(before, after, pred):
    rows = []
    for irq, rec in after.items():
        name = rec["name"]
        if not pred(name):
            continue
        prev = before.get(irq, {"counts": [0] * len(rec["counts"]), "sum": 0})
        delta = rec["sum"] - prev["sum"]
        cpu_delta = []
        for i, c in enumerate(rec["counts"]):
            d = c - (prev["counts"][i] if i < len(prev["counts"]) else 0)
            if d:
                cpu_delta.append((i, d))
        rows.append({"irq": irq, "name": name, "delta": delta, "cpus": cpu_delta})
    return rows


def parse_softirqs(text):
    lines = text.splitlines()
    if not lines:
        return {}
    out = {}
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0].rstrip(":")
        try:
            counts = [int(x) for x in parts[1:]]
        except ValueError:
            continue
        out[name] = counts
    return out


def parse_aer(text):
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return out


def aer_snapshot():
    snap = {}
    for label, bdf in (("gpu", GPU_BDF), ("root", ROOT_BDF), ("audio", AUDIO_BDF)):
        base = f"/sys/bus/pci/devices/{bdf}"
        snap[label] = {
            "correctable": parse_aer(read_text(f"{base}/aer_dev_correctable")),
            "fatal": parse_aer(read_text(f"{base}/aer_dev_fatal")),
            "nonfatal": parse_aer(read_text(f"{base}/aer_dev_nonfatal")),
            "link_speed": read_text(f"{base}/current_link_speed").strip(),
            "link_width": read_text(f"{base}/current_link_width").strip(),
        }
    return snap


def parse_diskstats(text, names=("sda", "nvme0n1")):
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 14:
            continue
        name = parts[2]
        if name not in names:
            continue
        out[name] = {
            "reads": int(parts[3]),
            "writes": int(parts[7]),
            "read_sectors": int(parts[5]),
            "write_sectors": int(parts[9]),
            "io_ms": int(parts[12]),
        }
    return out


def cpu_freq_idle(cpus):
    freq = {}
    idle = {}
    for cpu in cpus:
        freq[cpu] = read_text(
            f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq"
        ).strip()
        states = {}
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpuidle")
        if base.is_dir():
            for st in sorted(base.glob("state*")):
                states[st.name] = {
                    "name": read_text(st / "name").strip(),
                    "usage": read_text(st / "usage").strip(),
                    "time": read_text(st / "time").strip(),
                }
        idle[cpu] = states
    return freq, idle


def list_pids():
    pids = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        cmd = read_text(f"/proc/{pid}/cmdline").replace("\x00", " ").strip()
        stat = read_text(f"/proc/{pid}/stat")
        ppid = None
        comm = ""
        if stat:
            rparen = stat.rfind(")")
            comm = stat[stat.find("(") + 1 : rparen]
            rest = stat[rparen + 2 :].split()
            if len(rest) > 1:
                try:
                    ppid = int(rest[1])
                except ValueError:
                    ppid = None
        pids[pid] = {"comm": comm, "cmd": cmd[:160], "ppid": ppid}
    return pids


def thread_sample(pid, tid):
    stat = read_text(f"/proc/{pid}/task/{tid}/stat")
    status = read_text(f"/proc/{pid}/task/{tid}/status")
    if not stat:
        return None
    rparen = stat.rfind(")")
    rest = stat[rparen + 2 :].split()
    # after comm: state, ppid, ... utime at index 11, stime 12, processor 36
    try:
        state = rest[0]
        utime = int(rest[11])
        stime = int(rest[12])
        cpu = int(rest[36])
    except (IndexError, ValueError):
        return None
    nvcsw = nivcsw = None
    for line in status.splitlines():
        if line.startswith("voluntary_ctxt_switches:"):
            nvcsw = int(line.split()[1])
        elif line.startswith("nonvoluntary_ctxt_switches:"):
            nivcsw = int(line.split()[1])
    wchan = read_text(f"/proc/{pid}/task/{tid}/wchan").strip()
    return {
        "state": state,
        "cpu": cpu,
        "utime": utime,
        "stime": stime,
        "nvcsw": nvcsw,
        "nivcsw": nivcsw,
        "wchan": wchan,
    }


def gold_threads(pid):
    base = Path(f"/proc/{pid}/task")
    if not base.is_dir():
        return []
    out = []
    for ent in base.iterdir():
        if ent.name.isdigit():
            out.append(int(ent.name))
    return out


def find_beat_tid(gold_log):
    text = read_text(gold_log)
    m = BEAT_RE.search(text)
    if not m:
        return None
    return int(m.group(1))


def find_clock_start(gold_log):
    text = read_text(gold_log)
    for m in CLOCK_RE.finditer(text):
        if m.group(1) == "start":
            return {
                "realtime": float(m.group(2)),
                "monotonic": float(m.group(3)),
                "offset_s": float(m.group(4)),
            }
    return None


def parse_stalls(gold_log):
    stalls = []
    for m in STALL_RE.finditer(read_text(gold_log)):
        stalls.append(
            {
                "wall": float(m.group(1)),
                "mono": float(m.group(2)),
                "gap_us": float(m.group(3)),
            }
        )
    return stalls


class Window:
    def __init__(self, kind, centre, t0, t1):
        self.kind = kind
        self.centre = centre
        self.t0 = t0
        self.t1 = t1
        self.samples = []
        self.irq_samples = []
        self.procs = []
        self.edge_start = None
        self.edge_end = None
        self.kept = False
        self.reason = ""

    def to_dict(self):
        return {
            "kind": self.kind,
            "centre": self.centre,
            "t0": self.t0,
            "t1": self.t1,
            "kept": self.kept,
            "reason": self.reason,
            "n_samples": len(self.samples),
            "edge_start": self.edge_start,
            "edge_end": self.edge_end,
            "procs": self.procs,
            "samples": self.samples,
            "irq_samples": self.irq_samples,
        }


def edge_snapshot(ctrl_cpu):
    wall, mono, offset = clocks()
    cpus = list(range(os.cpu_count() or 1))
    focus = sorted({c for c in [ctrl_cpu, 7, 9, 18, 47, 48, 49] if c is not None and c >= 0})
    freq, idle = cpu_freq_idle(focus if focus else cpus[:1])
    return {
        "wall": wall,
        "mono": mono,
        "offset_s": offset,
        "interrupts": parse_interrupts(read_text("/proc/interrupts")),
        "softirqs": parse_softirqs(read_text("/proc/softirqs")),
        "aer": aer_snapshot(),
        "disk": parse_diskstats(read_text("/proc/diskstats")),
        "freq": freq,
        "idle": idle,
        "loadavg": read_text("/proc/loadavg").strip(),
    }


def classify_stall(samples, stall_mono, origin_mono):
    """Say whether the control thread was waiting, blocked, or running."""
    if not samples:
        return {"class": "no-samples"}
    before = [s for s in samples if s["mono"] <= stall_mono]
    window = [s for s in samples if stall_mono - 0.25 <= s["mono"] <= stall_mono + 0.05]
    use = window or before[-8:]
    if not use:
        return {"class": "no-samples"}
    states = [s["ctrl"]["state"] for s in use if s.get("ctrl")]
    cpus = [s["ctrl"]["cpu"] for s in use if s.get("ctrl")]
    cpu_adv = 0
    if len(use) >= 2 and use[0].get("ctrl") and use[-1].get("ctrl"):
        a, b = use[0]["ctrl"], use[-1]["ctrl"]
        cpu_adv = (b["utime"] + b["stime"]) - (a["utime"] + a["stime"])
    running = sum(1 for st in states if st == "R")
    sleeping = sum(1 for st in states if st in ("S", "D", "T"))
    klass = "unknown"
    if sleeping and not running:
        klass = "blocked"
    elif running and cpu_adv == 0:
        klass = "waiting-or-stuck"
    elif running and cpu_adv > 0:
        klass = "running"
    elif sleeping and running:
        klass = "mixed"
    return {
        "class": klass,
        "states": states,
        "cpus": cpus,
        "cpu_ticks_advanced": cpu_adv,
        "n": len(use),
        "hold_t": stall_mono - origin_mono,
    }


def run_trace(pid, gold_log, out_dir, hold_s=HOLD_S):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wall0, mono0, off0 = clocks()
    meta = {
        "pid": pid,
        "gold_log": str(gold_log),
        "beat_s": BEAT_S,
        "window_s": WINDOW_S,
        "sample_s": SAMPLE_S,
        "clock_start": {"wall": wall0, "mono": mono0, "offset_s": off0},
        "skipped": [
            "ftrace: /sys/kernel/tracing is root-only",
            "perf: perf_event_paranoid=4",
            "timer_list and sched_debug: root-only",
            "sched_switch / sched_wakeup: need ftrace or perf",
            "hrtimer and workqueue events: need ftrace",
        ],
        "reference": (
            "Hold time is CLOCK_MONOTONIC minus Gold [CLOCK] when=start monotonic. "
            "Predicted beats are k * 31.25 s on that clock. CSV time_s is scored after the hold."
        ),
    }
    (out / "trace-meta-start.json").write_text(json.dumps(meta, indent=2) + "\n")

    origin = None
    ctrl_tid = None
    seen_stalls = 0
    windows = []
    for centre in predicted_beats(hold_s):
        windows.append(Window("beat", centre, centre - WINDOW_S, centre + WINDOW_S))
    halves = halfway_times(hold_s)
    # Keep two halfway windows: early and late.
    for centre in (halves[1], halves[len(halves) // 2] if halves else None):
        if centre is None:
            continue
        windows.append(Window("halfway", centre, centre - 1.0, centre + 1.0))

    roll = deque()
    last_irq = 0.0
    last_proc = 0.0
    known_pids = list_pids()
    active = None
    kept = []
    tracer_samples = 0
    t_loop0 = time.clock_gettime(time.CLOCK_MONOTONIC)
    cpu0 = os.times()

    def hold_t(mono):
        return mono - origin

    while True:
        alive = Path(f"/proc/{pid}").exists()
        wall, mono, offset = clocks()
        if origin is None:
            clk = find_clock_start(gold_log)
            if clk:
                origin = clk["monotonic"]
                meta["gold_clock_start"] = clk
        if ctrl_tid is None:
            ctrl_tid = find_beat_tid(gold_log)
            if ctrl_tid is not None:
                meta["ctrl_tid"] = ctrl_tid

        if origin is not None:
            ht = hold_t(mono)
            # Open or close predicted windows.
            if active is None:
                for w in windows:
                    if (not w.kept) and w.t0 <= ht <= w.t1 and w.edge_start is None:
                        active = w
                        cpu = None
                        if ctrl_tid is not None:
                            ts = thread_sample(pid, ctrl_tid)
                            cpu = ts["cpu"] if ts else None
                        w.edge_start = edge_snapshot(cpu)
                        w.reason = "predicted"
                        break
            elif ht > active.t1:
                cpu = None
                if ctrl_tid is not None:
                    ts = thread_sample(pid, ctrl_tid)
                    cpu = ts["cpu"] if ts else None
                active.edge_end = edge_snapshot(cpu)
                active.kept = True
                kept.append(active)
                active = None

            sample = {
                "wall": wall,
                "mono": mono,
                "hold_t": ht,
                "ctrl": thread_sample(pid, ctrl_tid) if ctrl_tid is not None else None,
            }
            # Other gold threads, cheaper: only state and cpu.
            others = []
            for tid in gold_threads(pid):
                if tid == ctrl_tid:
                    continue
                ts = thread_sample(pid, tid)
                if ts:
                    others.append({"tid": tid, "state": ts["state"], "cpu": ts["cpu"]})
            sample["others"] = others
            roll.append(sample)
            while roll and ht - roll[0]["hold_t"] > ROLL_S:
                roll.popleft()
            if active is not None:
                active.samples.append(sample)
            tracer_samples += 1

            if mono - last_irq >= IRQ_SAMPLE_S and active is not None:
                active.irq_samples.append(
                    {
                        "hold_t": ht,
                        "mono": mono,
                        "nvidia_aer": irq_delta(
                            {},
                            parse_interrupts(read_text("/proc/interrupts")),
                            lambda n: "nvidia" in n.lower()
                            or "aer" in n.lower()
                            or "0000:05:00" in n
                            or "0000:00:03" in n,
                        ),
                    }
                )
                last_irq = mono

            if mono - last_proc >= PROC_SAMPLE_S:
                now_pids = list_pids()
                new = []
                for p, rec in now_pids.items():
                    if p not in known_pids:
                        new.append({"pid": p, **rec, "hold_t": ht, "mono": mono})
                if new and active is not None:
                    active.procs.extend(new)
                elif new:
                    # Keep process starts that land outside a window in the roll log.
                    with (out / "proc-starts.jsonl").open("a") as f:
                        for rec in new:
                            f.write(json.dumps(rec) + "\n")
                known_pids = now_pids
                last_proc = mono

            stalls = parse_stalls(gold_log)
            if len(stalls) > seen_stalls:
                for st in stalls[seen_stalls:]:
                    start_mono = st["mono"] - st["gap_us"] * 1e-6
                    start_hold = start_mono - origin
                    grid = on_grid(start_hold)
                    rec = {
                        "stall": st,
                        "start_hold_t": start_hold,
                        "on_grid": grid,
                    }
                    # Snapshot the rolling buffer for every stall.
                    snap = {
                        **rec,
                        "roll": list(roll),
                        "class": classify_stall(list(roll), start_mono, origin),
                    }
                    kept_name = f"stall-{len(kept):02d}-{start_hold:.3f}.json"
                    (out / kept_name).write_text(json.dumps(snap) + "\n")
                    if not grid:
                        w = Window(
                            "offgrid",
                            start_hold,
                            start_hold - WINDOW_S,
                            start_hold + 0.5,
                        )
                        w.samples = list(roll)
                        w.kept = True
                        w.reason = "off-grid stall"
                        kept.append(w)
                seen_stalls = len(stalls)

            if ht > hold_s + 8.0:
                break
        if not alive:
            # Drain a last stall parse, then stop.
            time.sleep(0.05)
            stalls = parse_stalls(gold_log)
            if origin is not None and len(stalls) > seen_stalls:
                continue
            break
        time.sleep(SAMPLE_S)

    if active is not None:
        active.edge_end = edge_snapshot(None)
        active.kept = True
        kept.append(active)

    cpu1 = os.times()
    wall1, mono1, off1 = clocks()
    meta["clock_end"] = {"wall": wall1, "mono": mono1, "offset_s": off1}
    meta["ctrl_tid"] = ctrl_tid
    meta["tracer_samples"] = tracer_samples
    meta["tracer_cpu_s"] = (cpu1.user + cpu1.system) - (cpu0.user + cpu0.system)
    meta["tracer_wall_s"] = mono1 - t_loop0
    meta["kept_windows"] = len(kept)
    meta["stalls"] = parse_stalls(gold_log)

    summary = []
    for i, w in enumerate(kept):
        path = out / f"window-{i:02d}-{w.kind}-{w.centre:.3f}.json"
        path.write_text(json.dumps(w.to_dict()) + "\n")
        summary.append(
            {
                "file": path.name,
                "kind": w.kind,
                "centre": w.centre,
                "n_samples": len(w.samples),
                "n_procs": len(w.procs),
                "reason": w.reason,
            }
        )
    (out / "trace-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "trace-meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"beat-trace done samples={tracer_samples} windows={len(kept)} "
        f"cpu_s={meta['tracer_cpu_s']:.3f} tid={ctrl_tid}"
    )
    return 0


def self_test():
    beats = predicted_beats()
    assert beats[0] == 31.25, beats[0]
    assert 62.5 in beats
    assert all(on_grid(t) for t in beats)
    assert on_grid(63.415)
    assert on_grid(31.187)
    assert not on_grid(20.166)
    centre, dist = nearest_beat(20.166)
    assert centre == 31.25
    assert dist > 2.0
    halves = halfway_times()
    assert abs(halves[0] - 46.875) < 1e-9
    text = (
        "           CPU0       CPU1\n"
        "  91:          1          2   IR-PCI-MSIX-0000:05:00.0    0-edge      nvidia\n"
    )
    parsed = parse_interrupts(text)
    assert parsed["91"]["sum"] == 3
    print("beat-trace self-test PASS")
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "self-test"))
    ap.add_argument("--pid", type=int)
    ap.add_argument("--gold-log")
    ap.add_argument("--out")
    ap.add_argument("--hold-s", type=float, default=HOLD_S)
    args = ap.parse_args(argv)
    if args.cmd == "self-test":
        return self_test()
    if not args.pid or not args.gold_log or not args.out:
        ap.error("run needs --pid --gold-log --out")
    return run_trace(args.pid, args.gold_log, args.out, args.hold_s)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
