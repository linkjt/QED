import csv
import json
import math
import sys
import numpy as np


def load_csv(path):
    rows = []
    with open(path, "r", newline="") as f:
        for r in csv.DictReader(f):
            pvals_dict = json.loads(r["suite_pvalues_json"]) if r.get("suite_pvalues_json") else {}
            all_ps = [
                float(v)
                for vals in pvals_dict.values()
                for v in vals
                if v is not None and math.isfinite(float(v))
            ]
            suite_min_p = (
                float(r["suite_min_p"])
                if r.get("suite_min_p") not in (None, "", "None")
                else (min(all_ps) if all_ps else None)
            )
            rows.append({
                "source": r["source"],
                "mode": r["mode"],
                "trial": int(r["trial"]),
                "window_start_bit": int(r["window_start_bit"]),
                "window_end_bit": int(r["window_end_bit"]),
                "fault_start_bit": int(r["fault_start_bit"]) if r["fault_start_bit"] not in ("", "None") else None,
                "rct_first_failure_bit": int(r["rct_first_failure_bit"]) if r["rct_first_failure_bit"] not in ("", "None") else None,
                "rct_latency": int(r["rct_post_fault_latency_bits"]) if r["rct_post_fault_latency_bits"] not in ("", "None") else None,
                "apt_first_failure_bit": int(r["apt_first_failure_bit"]) if r["apt_first_failure_bit"] not in ("", "None") else None,
                "apt_latency": int(r["apt_post_fault_latency_bits"]) if r["apt_post_fault_latency_bits"] not in ("", "None") else None,
                "suite_min_p": suite_min_p,
                "runtime_sec": float(r["suite_runtime_seconds"]) if r.get("suite_runtime_seconds") not in (None, "", "None") else None,
            })
    return rows


def summarize(rows, target_far=0.05, bitrate_bps=48000):
    clean_ps = [r["suite_min_p"] for r in rows if r["mode"] == "clean" and r["suite_min_p"] is not None]
    p_thresh = float(np.quantile(clean_ps, target_far)) if clean_ps else 0.01

    runtimes = [r["runtime_sec"] for r in rows if r["runtime_sec"] is not None]
    mean_rt = float(np.mean(runtimes)) if runtimes else 0.0

    trials = {}
    for r in rows:
        trials.setdefault((r["mode"], r["trial"]), []).append(r)

    print(f"Calibrated min-p threshold (target FAR={target_far}): {p_thresh:.6g}")
    print(f"Mean SP 800-22 runtime per window: {mean_rt:.2f}s (at {bitrate_bps} bps, 1M-bit window = {1_000_000/bitrate_bps:.2f}s capture)\n")

    for mode in sorted({m for m, _ in trials}):
        keys = sorted(k for k in trials if k[0] == mode)
        n = len(keys)
        rct_hits = apt_hits = suite_hits = 0
        rct_lats, apt_lats, suite_lats = [], [], []

        for k in keys:
            t_rows = sorted(trials[k], key=lambda x: x["window_start_bit"])
            f_start = t_rows[0]["fault_start_bit"]

            if mode == "clean":
                rct_hits += int(t_rows[0]["rct_first_failure_bit"] is not None)
                apt_hits += int(t_rows[0]["apt_first_failure_bit"] is not None)
                suite_hits += int(any(r["suite_min_p"] is not None and r["suite_min_p"] < p_thresh for r in t_rows))
            else:
                if t_rows[0]["rct_latency"] is not None:
                    rct_hits += 1
                    rct_lats.append(t_rows[0]["rct_latency"])
                if t_rows[0]["apt_latency"] is not None:
                    apt_hits += 1
                    apt_lats.append(t_rows[0]["apt_latency"])
                for r in t_rows:
                    if r["suite_min_p"] is not None and r["suite_min_p"] < p_thresh and r["window_end_bit"] > f_start:
                        suite_hits += 1
                        suite_lats.append(max(1, r["window_end_bit"] - f_start))
                        break

        if mode == "clean":
            print(f"[{mode}] trials={n} | FAR -> RCT: {rct_hits/n:.3f}, APT: {apt_hits/n:.3f}, Suite: {suite_hits/n:.3f}")
        else:
            def fmt_lat(lats):
                if not lats:
                    return "N/A"
                mean_b = np.mean(lats)
                return f"{mean_b:.1f} bits ({mean_b/bitrate_bps*1000:.2f} ms)"

            print(
                f"[{mode}] trials={n} | MDR -> RCT: {1 - rct_hits/n:.3f}, APT: {1 - apt_hits/n:.3f}, Suite: {1 - suite_hits/n:.3f} | "
                f"Mean Latency -> RCT: {fmt_lat(rct_lats)}, APT: {fmt_lat(apt_lats)}, Suite: {fmt_lat(suite_lats)}"
            )


if __name__ == "__main__":
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "evaluation.csv"
    summarize(load_csv(csv_file))