"""Helper functions for DIHC_CSDFeatureExtractor."""

import numpy as np
from scipy import signal, stats

EPS = np.finfo(float).eps


def _as_1d(data):
    x = np.asarray(data, dtype=float).reshape(-1)
    if x.size < 4:
        raise ValueError("A segment must contain at least four samples.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Segment contains non-finite values.")
    return x


def _safe_div(num, den):
    if not np.isfinite(den) or abs(den) <= EPS:
        return np.nan
    return float(num / den)


def _linear_crossing(x0, y0, x1, y1, level):
    if y1 == y0:
        return float(x1)
    return float(x0 + (level - y0) * (x1 - x0) / (y1 - y0))


def normalized_acf(x, max_lag_samples):
    x = _as_1d(x)
    x0 = x - np.mean(x)
    n = len(x0)
    variance = float(np.mean(x0 * x0))
    max_lag_samples = int(min(max(max_lag_samples, 1), n - 1))

    if variance <= EPS:
        return np.full(max_lag_samples + 1, np.nan, dtype=float)

    corr = signal.correlate(x0, x0, mode="full", method="fft")
    positive = corr[n - 1:n + max_lag_samples]
    return positive / (n * variance)


def acf_width_features(x, fs=256, max_lag_seconds=1.0, acf_half_height=0.5, fixed_lags_seconds=(0.025, 0.050, 0.100)):
    max_lag_samples = int(round(max_lag_seconds * fs))
    acf = normalized_acf(x, max_lag_samples)
    features = {}

    if len(acf) < 2 or not np.isfinite(acf[0]):
        half_samples = np.nan
        full_samples = np.nan
    else:
        threshold = acf_half_height * acf[0]
        crossings = np.where(acf[1:] <= threshold)[0]
        if len(crossings) == 0:
            half_samples = np.nan
            full_samples = np.nan
        else:
            k1 = int(crossings[0] + 1)
            k0 = k1 - 1
            half_samples = _linear_crossing(float(k0), float(acf[k0]), float(k1), float(acf[k1]), float(threshold))
            full_samples = 2.0 * half_samples

    features["acf_width_halfmax_samples"] = float(full_samples) if np.isfinite(full_samples) else np.nan
    features["acf_width_halfmax_seconds"] = float(full_samples / fs) if np.isfinite(full_samples) else np.nan
    features["acf_halfwidth_halfmax_samples"] = float(half_samples) if np.isfinite(half_samples) else np.nan
    features["acf_halfwidth_halfmax_seconds"] = float(half_samples / fs) if np.isfinite(half_samples) else np.nan
    features["acf_lag1"] = float(acf[1]) if len(acf) > 1 else np.nan

    for lag_sec in fixed_lags_seconds:
        lag_samples = int(round(lag_sec * fs))
        key = f"acf_lag_{int(round(lag_sec * 1000))}ms"
        features[key] = float(acf[lag_samples]) if lag_samples < len(acf) else np.nan

    positive_values = []
    if len(acf) > 1 and np.isfinite(acf[0]):
        for value in acf[1:]:
            if not np.isfinite(value) or value <= 0:
                break
            positive_values.append(float(value))
    features["acf_integrated_time_seconds"] = float((1.0 + 2.0 * np.sum(positive_values)) / fs) if len(acf) > 1 else np.nan

    if len(acf) > 1 and np.isfinite(acf[0]):
        zero_crossings = np.where(acf[1:] <= 0)[0]
        if len(zero_crossings):
            k1 = int(zero_crossings[0] + 1)
            k0 = k1 - 1
            zero_samples = _linear_crossing(float(k0), float(acf[k0]), float(k1), float(acf[k1]), 0.0)
        else:
            zero_samples = np.nan
    else:
        zero_samples = np.nan

    features["acf_first_zero_samples"] = float(zero_samples) if np.isfinite(zero_samples) else np.nan
    features["acf_first_zero_seconds"] = float(zero_samples / fs) if np.isfinite(zero_samples) else np.nan

    tau = np.nan
    r2 = np.nan
    if len(acf) > 4 and np.isfinite(acf[0]):
        end = len(acf)
        non_positive = np.where(acf[1:] <= 0)[0]
        if len(non_positive):
            end = int(non_positive[0] + 1)
        idx = np.arange(1, end)
        vals = acf[1:end]
        mask = np.isfinite(vals) & (vals > 0) & (vals < 1)
        if np.sum(mask) >= 3:
            times = idx[mask] / fs
            log_vals = np.log(vals[mask])
            fit = stats.linregress(times, log_vals)
            r2 = fit.rvalue ** 2 if np.isfinite(fit.rvalue) else np.nan
            if np.isfinite(fit.slope) and fit.slope < 0:
                tau = -1.0 / fit.slope

    features["acf_decay_tau_seconds"] = float(tau) if np.isfinite(tau) else np.nan
    features["acf_decay_fit_r2"] = float(r2) if np.isfinite(r2) else np.nan

    return features


def ar1_features(x, fs=256):
    x = _as_1d(x)
    x0 = x - np.mean(x)
    previous = x0[:-1]
    current = x0[1:]
    denom = float(np.dot(previous, previous))
    if denom <= EPS:
        phi = np.nan
        residual_variance = np.nan
    else:
        phi = float(np.dot(previous, current) / denom)
        residual = current - phi * previous
        residual_variance = float(np.mean(residual * residual))

    if np.isfinite(phi) and phi > 0:
        return_rate = -np.log(phi) * fs
    else:
        return_rate = np.nan

    return {
        "ar1_phi": phi,
        "ar1_distance_to_instability": float(1.0 - phi) if np.isfinite(phi) else np.nan,
        "return_rate_per_second": float(return_rate) if np.isfinite(return_rate) else np.nan,
        "ar1_residual_variance": residual_variance,
    }


def onset_support_features(x):
    x = _as_1d(x)
    rms = float(np.sqrt(np.mean(x * x)))
    signal_energy = float(np.sum(x * x))
    signal_power = float(np.mean(x * x))
    line_length = float(np.sum(np.abs(np.diff(x))))

    if len(x) >= 3:
        tke = x[1:-1] * x[1:-1] - x[:-2] * x[2:]
        tke_mean = float(np.mean(tke))
        tke_abs_mean = float(np.mean(np.abs(tke)))
    else:
        tke_mean = np.nan
        tke_abs_mean = np.nan

    return {
        "rms": rms,
        "signal_energy_total": signal_energy,
        "signal_power_mean": signal_power,
        "line_length": line_length,
        "teager_kaiser_energy_mean": tke_mean,
        "teager_kaiser_energy_abs_mean": tke_abs_mean,
    }


def _band_power(freq, psd, lo, hi):
    mask = (freq >= lo) & (freq < hi)
    if np.sum(mask) < 2:
        return np.nan
    return float(np.trapz(psd[mask], freq[mask]))


def _spectral_quantile(freq, psd, q):
    if len(freq) < 2:
        return np.nan
    df = np.diff(freq)
    interval_power = 0.5 * (psd[:-1] + psd[1:]) * df
    csum = np.concatenate([[0.0], np.cumsum(interval_power)])
    total = float(csum[-1])
    if total <= EPS:
        return np.nan
    return float(np.interp(q * total, csum, freq))


def spectral_features(
    x,
    fs=256,
    welch_window_seconds=2.0,
    welch_overlap_fraction=0.5,
    spectral_range_hz=(0.5, 45.0),
    aperiodic_fit_range_hz=(1.0, 40.0),
    exclude_line_noise_hz=None,
    bands_hz=None,
):
    x = _as_1d(x)
    if bands_hz is None:
        bands_hz = {
            "delta": (0.5, 4.0),
            "theta": (4.0, 8.0),
            "alpha": (8.0, 13.0),
            "beta": (13.0, 30.0),
            "gamma": (30.0, 45.0),
        }

    nperseg = int(round(welch_window_seconds * fs))
    nperseg = max(8, min(nperseg, len(x)))
    noverlap = int(round(nperseg * welch_overlap_fraction))
    noverlap = min(max(noverlap, 0), nperseg - 1)

    freq, psd = signal.welch(
        x, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap,
        detrend="constant", scaling="density"
    )
    mask = (freq >= spectral_range_hz[0]) & (freq <= spectral_range_hz[1]) & np.isfinite(psd)
    f = freq[mask]
    p = psd[mask]

    if len(f) < 2 or np.sum(p) <= EPS:
        features = {
            "spectral_centroid_hz": np.nan,
            "median_frequency_hz": np.nan,
            "spectral_edge_90_hz": np.nan,
            "spectral_edge_95_hz": np.nan,
            "peak_frequency_hz": np.nan,
            "aperiodic_slope": np.nan,
            "aperiodic_intercept": np.nan,
            "aperiodic_fit_r2": np.nan,
        }
        for band in bands_hz:
            features[f"relative_power_{band}"] = np.nan
        features.update({"slow_fast_power_ratio": np.nan, "delta_beta_ratio": np.nan, "theta_beta_ratio": np.nan})
        return features

    centroid = _safe_div(float(np.sum(f * p)), float(np.sum(p)))
    median = _spectral_quantile(f, p, 0.50)
    sef90 = _spectral_quantile(f, p, 0.90)
    sef95 = _spectral_quantile(f, p, 0.95)
    peak = float(f[int(np.argmax(p))])

    fit_mask = (
        (freq >= aperiodic_fit_range_hz[0]) &
        (freq <= aperiodic_fit_range_hz[1]) &
        (freq > 0) & (psd > 0) & np.isfinite(psd)
    )
    if exclude_line_noise_hz is not None:
        lo, hi = exclude_line_noise_hz
        fit_mask = fit_mask & ~((freq >= lo) & (freq <= hi))

    slope = intercept = fit_r2 = np.nan
    if np.sum(fit_mask) >= 5:
        fit = stats.linregress(np.log10(freq[fit_mask]), np.log10(psd[fit_mask]))
        slope = float(fit.slope)
        intercept = float(fit.intercept)
        fit_r2 = float(fit.rvalue ** 2) if np.isfinite(fit.rvalue) else np.nan

    band_power = {name: _band_power(freq, psd, lim[0], lim[1]) for name, lim in bands_hz.items()}
    total_band_power = float(np.nansum(list(band_power.values())))

    features = {
        "spectral_centroid_hz": centroid,
        "median_frequency_hz": median,
        "spectral_edge_90_hz": sef90,
        "spectral_edge_95_hz": sef95,
        "peak_frequency_hz": peak,
        "aperiodic_slope": slope,
        "aperiodic_intercept": intercept,
        "aperiodic_fit_r2": fit_r2,
    }

    for name, power in band_power.items():
        features[f"relative_power_{name}"] = _safe_div(power, total_band_power)

    delta = band_power.get("delta", np.nan)
    theta = band_power.get("theta", np.nan)
    alpha = band_power.get("alpha", np.nan)
    beta = band_power.get("beta", np.nan)
    gamma = band_power.get("gamma", np.nan)

    features["slow_fast_power_ratio"] = _safe_div(delta + theta, alpha + beta + gamma)
    features["delta_beta_ratio"] = _safe_div(delta, beta)
    features["theta_beta_ratio"] = _safe_div(theta, beta)

    return features
