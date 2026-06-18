"""Feature extractor for one single-channel EEG segment."""

import numpy as np
import pandas as pd

from .DIHC_CSDFeatureDetails import DIHC_CSDFeatureDetails
from .DIHC_CSDFeatureExtractor_Helper import (
    _as_1d,
    acf_width_features,
    ar1_features,
    onset_support_features,
    spectral_features,
)


class DIHC_CSDFeatureExtractor:
    def __init__(
        self,
        manage_exceptional_data=0,
        signal_frequency=256,
        sample_per_second=None,
        max_acf_lag_seconds=1.0,
        fixed_acf_lags_seconds=(0.025, 0.050, 0.100),
        acf_half_height=0.5,
        welch_window_seconds=2.0,
        welch_overlap_fraction=0.5,
        spectral_range_hz=(0.5, 45.0),
        aperiodic_fit_range_hz=(1.0, 40.0),
        exclude_line_noise_hz=None,
        bands_hz=None,
        include_quality_features=True,
        varbose_progress=False,
    ):
        self.manage_exceptional_data = manage_exceptional_data
        self.signal_frequency = signal_frequency
        self.sample_per_second = sample_per_second
        self.max_acf_lag_seconds = max_acf_lag_seconds
        self.fixed_acf_lags_seconds = fixed_acf_lags_seconds
        self.acf_half_height = acf_half_height
        self.welch_window_seconds = welch_window_seconds
        self.welch_overlap_fraction = welch_overlap_fraction
        self.spectral_range_hz = spectral_range_hz
        self.aperiodic_fit_range_hz = aperiodic_fit_range_hz
        self.exclude_line_noise_hz = exclude_line_noise_hz
        self.bands_hz = bands_hz
        self.include_quality_features = include_quality_features
        self.varbose_progress = varbose_progress

        self.feature_details = DIHC_CSDFeatureDetails()
        self.all_feature_names = self.feature_details.get_feature_names()

    def _nan_feature_row(self):
        return {name: np.nan for name in self.all_feature_names}

    def extract_all_features(self, data):
        x = _as_1d(data)
        fs = self.signal_frequency

        features = {}
        features.update(
            acf_width_features(
                x,
                fs=fs,
                max_lag_seconds=self.max_acf_lag_seconds,
                acf_half_height=self.acf_half_height,
                fixed_lags_seconds=self.fixed_acf_lags_seconds,
            )
        )
        features.update(ar1_features(x, fs=fs))
        features.update(onset_support_features(x))
        features.update(
            spectral_features(
                x,
                fs=fs,
                welch_window_seconds=self.welch_window_seconds,
                welch_overlap_fraction=self.welch_overlap_fraction,
                spectral_range_hz=self.spectral_range_hz,
                aperiodic_fit_range_hz=self.aperiodic_fit_range_hz,
                exclude_line_noise_hz=self.exclude_line_noise_hz,
                bands_hz=self.bands_hz,
            )
        )

        if not self.include_quality_features:
            for key in ["acf_decay_fit_r2", "aperiodic_fit_r2"]:
                features.pop(key, None)

        return features

    def generate_features(self, seg_num, data, feature_names=None):
        if feature_names is None or len(feature_names) == 0:
            selected_feature_names = [
                name for name in self.all_feature_names
                if self.include_quality_features or name not in ["acf_decay_fit_r2", "aperiodic_fit_r2"]
            ]
        else:
            selected_feature_names = list(feature_names)

        try:
            features = self.extract_all_features(data)
        except Exception:
            if self.manage_exceptional_data == 0:
                raise
            features = self._nan_feature_row()

        row = {"Segment_No": seg_num}
        for name in selected_feature_names:
            row[name] = features.get(name, np.nan)
        return pd.DataFrame([row])
