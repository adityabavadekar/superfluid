"""Offline report for scripts/bench.sh. Run with uv run scripts/compare.py."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--transport",
    action="store_true",
    help="Compare v0.1 and v0.2 in scratch/transport",
)
transport = parser.parse_args().transport
ROOT = Path("scratch/transport" if transport else "scratch/bench")
OUT = Path("benchmarks/transport" if transport else "benchmarks")
OUT.mkdir(exist_ok=True)


def read(path):
    """Keep independent samples by stage, matching delivery times by frame."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1]["event"] == "STOP" and rows[0]["seconds"] == 10
    values = defaultdict(list)
    counts = Counter()
    frames = {}
    for r in rows:
        event, frame, ns = r["event"], r["frame"], r["ns"]
        counts[event] += 1
        if event == "CONNECTED":
            values["Connection setup"].append(ns - rows[0]["ns"])
        elif event == "CAPTURE":
            assert r["resolution"] == [1920, 1080]
            frames[frame] = ns
        elif event == "ENCODED":
            values["Queue + resize"].append(r["capture_ns"])
            if "resize_ns" in r:
                values["Resize only"].append(r["resize_ns"])
                values["Queue only"].append(r["queue_ns"])
            values["JPEG encode"].append(r["encode_ns"])
            values["JPEG bytes"].append(r["size"])
            if transport and "pack_ns" not in r:
                frames[("bytes", frame)] = r["size"] + 24
        elif transport and event == "CLIENT_SEND":
            values["Application bytes"].append(
                r.get("wire_bytes", frames[("bytes", frame)])
            )
            if "pack_ns" in r:
                values["Pack"].append(r["pack_ns"])
        elif event == "SERVER_RECEIVE":
            values["WebRTC uplink"].append(r["uplink_ns"])
            values["Frame to server"].append(ns - frames[frame])
        elif event == "ACK":
            values["Frame to ACK"].append(ns - frames[frame])
        elif event == "CLIENT_RECEIVE":
            values["Action downlink"].append(r["downlink_ns"])
        elif event == "ACTION_DONE":
            values["Frame to action done"].append(r["total_ns"])
        elif event == "DROP":
            counts[r["reason"]] += 1
    assert counts["ACTION_DONE"] and not counts["ERROR"]
    return values, counts


def quantiles(values):
    """Nearest-rank P50 and P95, including cold frames."""
    ordered = sorted(values)
    return [ordered[ceil(len(ordered) * p) - 1] for p in (0.5, 0.95)]


with (
    (OUT / "latency.csv").open("w", newline="") as metrics,
    (OUT / "counts.csv").open("w", newline="") as totals,
):
    writer, counter = csv.writer(metrics), csv.writer(totals)
    writer.writerow(["build", "run", "stage", "unit", "samples", "p50", "p95"])
    stages = [
        "CAPTURE",
        "ENCODED",
        "SERVER_RECEIVE",
        "ACK",
        "ACTION_DONE",
        "encoder_busy",
        "transport_busy",
        "oversize",
        "server_busy",
        "executor_busy",
        "SOURCE_GAP",
    ]
    counter.writerow(["build", "run", *stages])
    for name in ("before", "after"):
        pool, counts = defaultdict(list), Counter()
        for run in (1, 2, 3, "all"):
            if run == "all":
                values, n = pool, counts
            else:
                values, n = read(ROOT / name / f"{run}.jsonl")
                counts.update(n)
                for key, vals in values.items():
                    pool[key].extend(vals)
            counter.writerow([name, run, *(n[k] for k in stages)])
            for key, vals in values.items():
                size = key.endswith("bytes")
                writer.writerow(
                    [
                        name,
                        run,
                        key,
                        "bytes" if size else "ms",
                        len(vals),
                        *(round(v if size else v / 1e6, 3) for v in quantiles(vals)),
                    ]
                )
