import csv
import json
import math
import secrets
import time

import numpy as np
from scipy.special import gammaincc as gammaincc  # noqa: F401
from scipy.stats import binom

try:
    import sounddevice as sd
except ImportError:  # Allows running CSPRNG/synthetic tests even if sounddevice isn't installed
    sd = None

from ApproximateEntropy import ApproximateEntropy
from Complexity import ComplexityTest
from CumulativeSum import CumulativeSums
from FrequencyTest import FrequencyTest  # noqa: F401
from Matrix import Matrix
from RandomExcursions import RandomExcursions
from RunTest import RunTest
from Serial import Serial
from TemplateMatching import TemplateMatching
from Universal import Universal

WINDOW_BITS = 1_000_000

H_MIN_BITS_PER_SAMPLE = 0.6
ALPHA = 2 ** -20

# Keep TRIALS and POST_FAULT_WINDOWS small while iterating; full 1-million-bit
# NIST SP 800-22 runs across many windows can take several minutes.
TRIALS = 5
DELAY_BITS = WINDOW_BITS
POST_FAULT_WINDOWS = 1

# Default suite p-value alarm threshold (can be overridden by clean-data calibration)
DEFAULT_P_THRESHOLD = 0.01

_BIT_LUT = np.array([ord("0"), ord("1")], dtype=np.uint8)


def bits_to_str(bits):
    """Fast conversion of a 1-D 0/1 NumPy array to a '0'/'1' ASCII string."""
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.ndim != 1 or np.any(arr > 1):
        raise ValueError("bits must be a 1-D array containing only 0 and 1")
    return _BIT_LUT[arr].tobytes().decode("ascii")


def get_local_bits(nbits):
    """OS-CSPRNG output, represented as a NumPy array of 0/1 bits."""
    raw = secrets.token_bytes((nbits + 7) // 8)
    return np.unpackbits(
        np.frombuffer(raw, dtype=np.uint8),
        bitorder="big",
    )[:nbits]


def get_mic_bits(nbits, samplerate=48000, lsb_count=1, device=None):
    """Capture raw PCM audio from a USB mic and extract LSBs as a uint8 0/1 array."""
    if sd is None:
        raise RuntimeError("sounddevice is not installed. Install with: pip install sounddevice")
    if not 1 <= lsb_count <= 16:
        raise ValueError("lsb_count must be between 1 and 16")

    samples_needed = (nbits + lsb_count - 1) // lsb_count
    audio = sd.rec(
        samples_needed + 1024,
        samplerate=samplerate,
        channels=1,
        dtype="int16",
        device=device,
        blocking=True,
    ).reshape(-1)

    if np.ptp(audio) == 0:
        raise RuntimeError("Microphone returned constant samples; check device/gain.")

    mask = (1 << lsb_count) - 1
    low_bits = np.bitwise_and(audio[:samples_needed].astype(np.uint16), mask)

    bit_planes = [((low_bits >> b) & 1).astype(np.uint8) for b in range(lsb_count)]
    return np.stack(bit_planes, axis=1).reshape(-1)[:nbits]


def get_source_bits(nbits, source="csprng", **source_kwargs):
    """Dispatch bit capture to 'csprng' or 'mic'."""
    if source == "csprng":
        return get_local_bits(nbits)
    if source == "mic":
        return get_mic_bits(nbits, **source_kwargs)
    raise ValueError(f"Unknown entropy source: {source}")


def health_test_cutoffs(h_min, alpha=ALPHA, binary=True):
    """Compute NIST SP 800-90B RCT and APT cutoffs."""
    if not 0 < h_min <= 1:
        raise ValueError("For binary samples, h_min must be in (0, 1].")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    rct_cutoff = 1 + math.ceil(-math.log2(alpha) / h_min)
    apt_window = 1024 if binary else 512
    p_max = 2.0 ** (-h_min)
    apt_cutoff = int(binom.ppf(1 - alpha, apt_window, p_max)) + 1

    if not 1 <= apt_cutoff <= apt_window:
        raise ValueError(
            "APT cutoff is outside the window; check H, alpha, and sample type."
        )

    return rct_cutoff, apt_window, apt_cutoff


def first_rct_failure(bits, cutoff):
    """Return zero-based bit index of the first RCT failure, or None."""
    bits = np.asarray(bits, dtype=np.uint8)
    if len(bits) == 0:
        return None

    change_points = np.flatnonzero(bits[1:] != bits[:-1]) + 1
    boundaries = np.concatenate(([0], change_points, [len(bits)]))
    run_lengths = np.diff(boundaries)

    failed_runs = np.flatnonzero(run_lengths >= cutoff)
    if len(failed_runs) == 0:
        return None

    run_start = boundaries[failed_runs[0]]
    return int(run_start + cutoff - 1)


def first_apt_failure(bits, window, cutoff):
    """Return zero-based bit index of the first APT failure, or None."""
    bits = np.asarray(bits, dtype=np.uint8)
    n_windows = len(bits) // window
    if n_windows == 0:
        return None

    windows = bits[: n_windows * window].reshape(n_windows, window)
    matches = windows == windows[:, :1]
    counts = matches.sum(axis=1)

    failed_windows = np.flatnonzero(counts >= cutoff)
    if len(failed_windows) == 0:
        return None

    row = int(failed_windows[0])
    matching_positions = np.flatnonzero(matches[row])
    return int(row * window + matching_positions[cutoff - 1])


def first_failure_latency(failure_index, fault_start):
    """Return detection latency in bits (>= 1), or None if not detected post-fault."""
    if failure_index is None or fault_start is None or failure_index < fault_start:
        return None
    return int(failure_index - fault_start + 1)


def inject_fault(
    bits,
    mode,
    *,
    start=0,
    length=None,
    target=1,
    rate=0.05,
    source_start=None,
    pattern=(0, 1),
    burst_start=None,
    burst_length=4096,
    seed=1234,
):
    """Inject a test fault into a copy of a 1-D array of 0/1 bits."""
    original = np.asarray(bits, dtype=np.uint8)
    if original.ndim != 1 or np.any(original > 1):
        raise ValueError("bits must be a 1-D array containing only 0 and 1")

    out = original.copy()
    n = len(out)
    if length is None:
        length = n - start
    if start < 0 or length < 0 or start + length > n:
        raise ValueError("start/length are outside the bitstream")

    end = start + length
    rng = np.random.default_rng(seed)

    if mode == "bias":
        if target not in (0, 1) or not 0 <= rate <= 1:
            raise ValueError("target must be 0/1 and rate must be between 0 and 1")
        region = out[start:end]
        change = (region != target) & (rng.random(length) < rate)
        region[change] = target

    elif mode == "stuck":
        if target not in (0, 1):
            raise ValueError("target must be 0 or 1")
        out[start:end] = target

    elif mode == "burst":
        if target not in (0, 1):
            raise ValueError("target must be 0 or 1")
        if not 0 <= burst_length <= length:
            raise ValueError("burst_length must be between 0 and length")
        if burst_start is None:
            max_offset = length - burst_length
            offset = int(rng.integers(0, max_offset + 1)) if max_offset > 0 else 0
            b_start = start + offset
        else:
            b_start = burst_start
        b_end = b_start + burst_length
        if b_start < start or b_end > end:
            raise ValueError("burst range must lie within [start, start + length)")
        out[b_start:b_end] = target

    elif mode == "repeat":
        if source_start is None:
            raise ValueError("repeat mode requires source_start")
        if source_start < 0 or source_start + length > n:
            raise ValueError("source block is outside the bitstream")
        out[start:end] = original[source_start : source_start + length]

    elif mode == "periodic":
        pat = np.asarray(pattern, dtype=np.uint8)
        if pat.ndim != 1 or len(pat) == 0 or np.any(pat > 1):
            raise ValueError("pattern must be a nonempty sequence of 0/1 values")
        out[start:end] = np.resize(pat, length)

    else:
        raise ValueError("mode must be bias, stuck, burst, repeat, or periodic")

    return out


def extract_pvalues(raw_results):
    """Extract p-values from NIST SP 800-22 module outputs, keeping both Serial p-values."""
    return {
        "Runs": raw_results["Runs"][0],
        "Matrix": raw_results["Matrix"][0],
        "NonOverlappingTemplate": raw_results["NonOverlappingTemplate"][0],
        "OverlappingTemplate": raw_results["OverlappingTemplate"][0],
        "Universal": raw_results["Universal"][0],
        "LinearComplexity": raw_results["LinearComplexity"][0],
        "Serial": [
            float(raw_results["Serial"][0][0]),
            float(raw_results["Serial"][1][0]),
        ],
        "ApproximateEntropy": raw_results["ApproximateEntropy"][0],
        "CumulativeSums": raw_results["CumulativeSums"][0],
        "RandomExcursions": [
            row[3] for row in raw_results["RandomExcursions"]
        ],
        "RandomExcursionsVariant": [
            row[3] for row in raw_results["RandomExcursionsVariant"]
        ],
    }


def run_suite(window_bits):
    """Run NIST SP 800-22 tests on a single window of bits."""
    binary_data = bits_to_str(window_bits)

    raw_results = {
        "Runs": RunTest.run_test(binary_data, verbose=False),
        "Matrix": Matrix.binary_matrix_rank_text(binary_data, verbose=False),
        "NonOverlappingTemplate": TemplateMatching.non_overlapping_test(
            binary_data, verbose=False
        ),
        "OverlappingTemplate": TemplateMatching.overlapping_patterns(
            binary_data, verbose=False
        ),
        "Universal": Universal.statistical_test(binary_data, verbose=False),
        "LinearComplexity": ComplexityTest.linear_complexity_test(
            binary_data, verbose=False
        ),
        "Serial": Serial.serial_test(binary_data, verbose=False),
        "ApproximateEntropy": ApproximateEntropy.approximate_entropy_test(
            binary_data, verbose=False
        ),
        "CumulativeSums": CumulativeSums.cumulative_sums_test(
            binary_data, verbose=False
        ),
        "RandomExcursions": RandomExcursions.random_excursions_test(
            binary_data, verbose=False
        ),
        "RandomExcursionsVariant": RandomExcursions.variant_test(
            binary_data, verbose=False
        ),
    }

    return extract_pvalues(raw_results)


def normalize_suite_pvalues(result):
    """Convert run_suite output into JSON-safe test_name -> list[float|None]."""
    normalized = {}
    for name, value in result.items():
        values = np.atleast_1d(value).astype(float)
        normalized[str(name)] = [
            float(v) if np.isfinite(v) else None for v in values
        ]
    return normalized


def min_p_value(suite_results):
    """Return the minimum finite p-value across all tests in a window, or None."""
    pvals = [
        v
        for vals in suite_results.values()
        for v in vals
        if v is not None and math.isfinite(v)
    ]
    return min(pvals) if pvals else None


def calibrate_p_threshold(clean_rows, target_far=0.05, fallback=DEFAULT_P_THRESHOLD):
    clean_min_ps = [
        row["suite_min_p"]
        for row in clean_rows
        if row["mode"] == "clean" and row["suite_min_p"] is not None
    ]
    if not clean_min_ps:
        return fallback
    return max(1e-12, float(np.quantile(clean_min_ps, target_far)))


def compute_metrics(rows, p_threshold=None):
    """Compute FAR, MDR, and mean/median post-fault latency for RCT, APT, and suite."""
    clean_rows = [r for r in rows if r["mode"] == "clean"]
    if p_threshold is None:
        p_threshold = calibrate_p_threshold(clean_rows)

    # Group rows by (mode, trial)
    trials = {}
    for r in rows:
        key = (r["mode"], r["trial"])
        trials.setdefault(key, []).append(r)

    summary = {}
    modes = sorted({k[0] for k in trials})

    for mode in modes:
        mode_keys = sorted(k for k in trials if k[0] == mode)
        n_trials = len(mode_keys)

        rct_alarms = 0
        apt_alarms = 0
        suite_alarms = 0

        rct_latencies = []
        apt_latencies = []
        suite_latencies = []

        for key in mode_keys:
            t_rows = sorted(trials[key], key=lambda x: x["window_start_bit"])
            fault_start = t_rows[0]["fault_start_bit"]

            if mode == "clean":
                if t_rows[0]["rct_first_failure_bit"] is not None:
                    rct_alarms += 1
                if t_rows[0]["apt_first_failure_bit"] is not None:
                    apt_alarms += 1
                if any(
                    r["suite_min_p"] is not None and r["suite_min_p"] <= p_threshold
                    for r in t_rows
                ):
                    suite_alarms += 1
            else:
                rct_lat = t_rows[0]["rct_post_fault_latency_bits"]
                apt_lat = t_rows[0]["apt_post_fault_latency_bits"]
                if rct_lat is not None:
                    rct_alarms += 1
                    rct_latencies.append(rct_lat)
                if apt_lat is not None:
                    apt_alarms += 1
                    apt_latencies.append(apt_lat)

                # First window starting at/after fault_start (or overlapping it) that alarms
                s_lat = None
                for r in t_rows:
                    if (
                        r["suite_min_p"] is not None
                        and r["suite_min_p"] < p_threshold
                        and r["window_end_bit"] > fault_start
                    ):
                        # Conservative latency from fault_start to end of alarming window
                        s_lat = max(1, int(r["window_end_bit"] - fault_start))
                        break
                if s_lat is not None:
                    suite_alarms += 1
                    suite_latencies.append(s_lat)

        if mode == "clean":
            summary[mode] = {
                "trials": n_trials,
                "p_threshold": p_threshold,
                "rct_far": rct_alarms / n_trials,
                "apt_far": apt_alarms / n_trials,
                "suite_far": suite_alarms / n_trials,
            }
        else:
            summary[mode] = {
                "trials": n_trials,
                "p_threshold": p_threshold,
                "rct_mdr": 1.0 - (rct_alarms / n_trials),
                "apt_mdr": 1.0 - (apt_alarms / n_trials),
                "suite_mdr": 1.0 - (suite_alarms / n_trials),
                "rct_mean_latency_bits": float(np.mean(rct_latencies)) if rct_latencies else None,
                "apt_mean_latency_bits": float(np.mean(apt_latencies)) if apt_latencies else None,
                "suite_mean_latency_bits": float(np.mean(suite_latencies)) if suite_latencies else None,
            }

    return p_threshold, summary


def run_experiment(
    run_suite=None,
    csv_path="evaluation.csv",
    source="csprng",
    source_kwargs=None,
    trials=TRIALS,
    delay_bits=DELAY_BITS,
    post_fault_windows=POST_FAULT_WINDOWS,
    window_bits=WINDOW_BITS,
):
    """Run clean and fault-injected experiments across trials and write results to CSV."""
    source_kwargs = source_kwargs or {}
    rct_cutoff, apt_window, apt_cutoff = health_test_cutoffs(
        H_MIN_BITS_PER_SAMPLE, ALPHA, binary=True
    )
    csv_path = source+"_"+csv_path
    post_bits = post_fault_windows * window_bits
    total_bits = delay_bits + post_bits

    scenarios = [
        ("clean", {}),
        ("bias", {"target": 1, "rate": 0.02}),
        ("stuck", {"target": 0}),
        ("burst", {"target": 1, "burst_length": 4096}),
        ("periodic", {"pattern": (0, 1)}),
        ("repeat", {"source_start": 0}),
    ]

    rows = []

    for mode, fault_kwargs in scenarios:
        for trial in range(trials):
            original = get_source_bits(total_bits, source=source, **source_kwargs)
            # Inside run_experiment(), replace the RCT/APT block with:
            if mode == "clean":
                tested = original.copy()
                fault_start = None
                rct_index = first_rct_failure(tested, rct_cutoff)
                apt_index = first_apt_failure(tested, apt_window, apt_cutoff)
                rct_latency = None
                apt_latency = None
            else:
                fault_start = delay_bits
                tested = inject_fault(
                    original,
                    mode,
                    start=fault_start,
                    length=post_bits,
                    seed=trial,
                    **fault_kwargs,
                )
                post_slice = tested[fault_start:]
                rct_rel = first_rct_failure(post_slice, rct_cutoff)
                apt_rel = first_apt_failure(post_slice, apt_window, apt_cutoff)

                rct_index = (fault_start + rct_rel) if rct_rel is not None else None
                apt_index = (fault_start + apt_rel) if apt_rel is not None else None
                rct_latency = (rct_rel + 1) if rct_rel is not None else None
                apt_latency = (apt_rel + 1) if apt_rel is not None else None
                

            for start in range(0, len(tested) - window_bits + 1, window_bits):
                end = start + window_bits
                window = tested[start:end]

                suite_results = {}
                suite_seconds = None
                suite_min = None

                if run_suite is not None:
                    t0 = time.perf_counter()
                    suite_results = normalize_suite_pvalues(run_suite(window))
                    suite_seconds = time.perf_counter() - t0
                    suite_min = min_p_value(suite_results)

                rows.append({
                    "source": source,
                    "mode": mode,
                    "trial": trial,
                    "window_start_bit": start,
                    "window_end_bit": end,
                    "fault_start_bit": fault_start,
                    "rct_cutoff": rct_cutoff,
                    "rct_first_failure_bit": rct_index,
                    "rct_post_fault_latency_bits": rct_latency,
                    "apt_window": apt_window,
                    "apt_cutoff": apt_cutoff,
                    "apt_first_failure_bit": apt_index,
                    "apt_post_fault_latency_bits": apt_latency,
                    "suite_min_p": suite_min,
                    "suite_pvalues_json": json.dumps(suite_results),
                    "suite_runtime_seconds": suite_seconds,
                })

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    calibrated_p, metrics = compute_metrics(rows)
    print(f"Saved {len(rows)} window records to {csv_path}")
    print(f"Calibrated min-p threshold: {calibrated_p:.6g}")
    print("Metrics summary:", json.dumps(metrics, indent=2))
    return rows


if __name__ == "__main__":
    # Verify your USB headset mic device index (e.g., 27 for WASAPI or 3 for MME)
    # and run a single window check before launching multi-trial runs:
    mic_kwargs = {"samplerate": 48000, "lsb_count": 1, "device": 27}
    bits = get_mic_bits(WINDOW_BITS, **mic_kwargs)
    t_start = time.perf_counter()
    suite_out = run_suite(bits)
    print(f"One-window suite time: {time.perf_counter() - t_start:.2f}s")
    print("Min p-value:", min_p_value(normalize_suite_pvalues(suite_out)))

    run_experiment(
        run_suite=run_suite,
        source="mic",
        source_kwargs=mic_kwargs,
    )