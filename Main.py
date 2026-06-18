"""Main.py demonstration for DIHC_CSDFeatureManager."""

from pathlib import Path
import numpy as np

from DIHC_CSDFeatureManager import DIHC_CSDFeatureManager


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "validation_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def make_demo_signal(fs=256, duration_seconds=30):
    rng = np.random.default_rng(20260619)
    t = np.arange(duration_seconds * fs) / fs
    x = (
        0.40 * np.sin(2 * np.pi * 3 * t)
        + 0.25 * np.sin(2 * np.pi * 10 * t)
        + 0.10 * rng.normal(size=t.size)
    )
    return x


def main():
    fs = 256
    signal_data = make_demo_signal(fs=fs, duration_seconds=30)

    manager = DIHC_CSDFeatureManager(
        signal_frequency=fs,
        segment_length=5,
        segment_overlap=0,
        max_acf_lag_seconds=1.0,
        fixed_acf_lags_seconds=(0.025, 0.050, 0.100),
        acf_half_height=0.5,
        include_quality_features=True,
        varbose_progress=False,
    )

    print("CSD feature names:")
    print(manager.get_csd_feature_names())

    print("\nExtracting features from continuous data with internal segmentation...")
    feature_df = manager.extract_features_from_data(
        signal_data,
        segment_length=5,
        segment_overlap=0,
        signal_frequency=fs,
    )

    print(feature_df.head())
    print("Feature table shape:", feature_df.shape)

    out_file = OUTPUT_DIR / "main_demo_csd_features.csv"
    feature_df.to_csv(out_file, index=False)
    print("Saved:", out_file)

    segments = manager.get_segments_for_data(
        signal_data,
        segment_length=5,
        segment_overlap=0,
        signal_frequency=fs,
    )
    segment_feature_df = manager.extract_features_from_segments(
        segments,
        signal_frequency=fs,
    )
    out_file_2 = OUTPUT_DIR / "main_demo_csd_features_from_segments.csv"
    segment_feature_df.to_csv(out_file_2, index=False)
    print("Saved:", out_file_2)

    assert feature_df.shape[0] == 6
    assert "acf_width_halfmax_seconds" in feature_df.columns
    assert "ar1_phi" in feature_df.columns
    assert "line_length" in feature_df.columns
    assert "spectral_centroid_hz" in feature_df.columns

    print("\nAll demonstration checks passed.")


if __name__ == "__main__":
    main()
