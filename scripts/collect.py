"""Summarize logs/*_raw.csv into logs/summary.csv and a markdown table."""

import csv
import glob
import os
import statistics
import sys
from collections import defaultdict

CONFIG_KEYS = ("B", "H", "L_max", "D", "seed")


def read_runs(log_dir):
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(log_dir, "*_raw.csv"))):
        source = os.path.basename(path).replace("_raw.csv", "")
        with open(path) as f:
            for row in csv.DictReader(f):
                config = tuple(int(row[k]) for k in CONFIG_KEYS)
                runs[(source, config, row["version"], row["phase"])].append(float(row["ms"]))
    return runs


def summarize(times):
    times = sorted(times)
    quartiles = statistics.quantiles(times, n=4) if len(times) > 1 else [times[0]] * 3
    return {
        "median_ms": statistics.median(times),
        "min_ms": times[0],
        "max_ms": times[-1],
        "iqr_ms": quartiles[2] - quartiles[0],
        "reps": len(times),
    }


def build_rows(runs):
    stats = {key: summarize(times) for key, times in runs.items()}
    rows = []
    for (source, config, version, phase), s in sorted(stats.items()):
        v1 = stats.get((source, config, "v1", "kernels"))
        cpu = stats.get((source, config, "v0", "cpu_ref"))
        row = {"source": source, **dict(zip(CONFIG_KEYS, config)), "version": version, "phase": phase, **s}
        row["speedup_vs_v1"] = v1["median_ms"] / s["median_ms"] if v1 else ""
        row["speedup_vs_cpu"] = cpu["median_ms"] / s["median_ms"] if cpu else ""
        rows.append(row)
    return rows


def fmt(value):
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(v) for k, v in row.items()})


def print_markdown(rows):
    columns = ["source", "B", "H", "L_max", "D", "seed", "version", "phase",
               "median_ms", "iqr_ms", "speedup_vs_v1", "speedup_vs_cpu"]
    print("| " + " | ".join(columns) + " |")
    print("|" + "---|" * len(columns))
    for row in rows:
        print("| " + " | ".join(fmt(row[c]) for c in columns) + " |")


def main():
    log_dir = sys.argv[1] if len(sys.argv) > 1 else "logs"
    runs = read_runs(log_dir)
    if not runs:
        sys.exit(f"no *_raw.csv files in {log_dir}")

    rows = build_rows(runs)
    out_path = os.path.join(log_dir, "summary.csv")
    write_csv(rows, out_path)
    print_markdown(rows)
    print(f"\nwrote {len(rows)} rows to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
