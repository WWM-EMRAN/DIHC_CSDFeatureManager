import numpy as np
from DIHC_CSDFeatureManager import DIHC_CSDFeatureManager


def test_internal_segmentation_returns_expected_rows():
    fs = 256
    x = np.random.default_rng(1).normal(size=30 * fs)
    manager = DIHC_CSDFeatureManager(signal_frequency=fs, segment_length=5, segment_overlap=0)
    df = manager.extract_features_from_data(x, segment_length=5, segment_overlap=0, signal_frequency=fs)
    assert df.shape[0] == 6
    assert "acf_width_halfmax_seconds" in df.columns
    assert "ar1_phi" in df.columns


def test_segments_extraction_returns_expected_rows():
    fs = 256
    x = np.random.default_rng(2).normal(size=(4, 5 * fs))
    manager = DIHC_CSDFeatureManager(signal_frequency=fs)
    df = manager.extract_features_from_segments(x, signal_frequency=fs)
    assert df.shape[0] == 4
    assert list(df["Segment_No"]) == [1, 2, 3, 4]


def test_selected_csd_features_only():
    fs = 256
    x = np.random.default_rng(3).normal(size=10 * fs)
    manager = DIHC_CSDFeatureManager(signal_frequency=fs)
    names = manager.get_csd_feature_names()
    df = manager.extract_features_from_data(
        x,
        feature_names=names,
        segment_length=5,
        segment_overlap=0,
        signal_frequency=fs,
    )
    assert df.shape[0] == 2
    assert "acf_lag1" in df.columns
    assert "line_length" not in df.columns


def test_ten_hz_peak_frequency():
    fs = 256
    t = np.arange(5 * fs) / fs
    x = np.sin(2 * np.pi * 10 * t).reshape(1, -1)
    manager = DIHC_CSDFeatureManager(signal_frequency=fs)
    df = manager.extract_features_from_segments(x, signal_frequency=fs)
    assert abs(float(df.loc[0, "peak_frequency_hz"]) - 10.0) <= 0.6
