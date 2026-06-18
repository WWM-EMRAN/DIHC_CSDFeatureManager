"""High-level CSD feature manager similar to the earlier DIHC_FeatureManager."""

import sys
import numpy as np
import pandas as pd

try:
    if "ipykernel" in sys.modules:
        from tqdm.notebook import tqdm
    else:
        from tqdm import tqdm
except ImportError:
    tqdm = None

from .DIHC_CSDDataSegmenter import DIHC_CSDDataSegmenter
from .DIHC_CSDFeatureExtractor import DIHC_CSDFeatureExtractor
from .DIHC_CSDFeatureDetails import DIHC_CSDFeatureDetails


class DIHC_CSDFeatureManager:
    def __init__(
        self,
        varbose_progress=False,
        signal_frequency=256,
        segment_length=5,
        segment_overlap=0,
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
        drop_last_incomplete_segment=True,
    ):
        self.varbose_progress = varbose_progress
        self.signal_frequency = signal_frequency
        self.segment_length = segment_length
        self.segment_overlap = segment_overlap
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
        self.drop_last_incomplete_segment = drop_last_incomplete_segment
        self.data_segmenter = None
        self.feat_extractor = None
        self.prog_bar = None

    def get_feature_details(self):
        return DIHC_CSDFeatureDetails().get_feature_details()

    def get_feature_names(self):
        return DIHC_CSDFeatureDetails().get_feature_names()

    def get_csd_feature_names(self):
        return DIHC_CSDFeatureDetails().get_csd_feature_names()

    def get_segment_metadata(self, data=None, segment_length=None, segment_overlap=None, signal_frequency=None):
        if data is None:
            data = getattr(self, "data", [])
        data = np.asarray(data).reshape(-1)
        segment_length = self.segment_length if segment_length is None else segment_length
        segment_overlap = self.segment_overlap if segment_overlap is None else segment_overlap
        signal_frequency = self.signal_frequency if signal_frequency is None else signal_frequency
        segmenter = DIHC_CSDDataSegmenter(
            data,
            segment_length=segment_length,
            segment_overlap=segment_overlap,
            signal_frequency=signal_frequency,
            varbose_progress=False,
            drop_last_incomplete_segment=self.drop_last_incomplete_segment,
        )
        return segmenter.seg_len, segmenter.seg_mov, segmenter.num_segs

    def _make_extractor(self, signal_frequency, manage_exceptional_data=0):
        return DIHC_CSDFeatureExtractor(
            manage_exceptional_data=manage_exceptional_data,
            signal_frequency=signal_frequency,
            max_acf_lag_seconds=self.max_acf_lag_seconds,
            fixed_acf_lags_seconds=self.fixed_acf_lags_seconds,
            acf_half_height=self.acf_half_height,
            welch_window_seconds=self.welch_window_seconds,
            welch_overlap_fraction=self.welch_overlap_fraction,
            spectral_range_hz=self.spectral_range_hz,
            aperiodic_fit_range_hz=self.aperiodic_fit_range_hz,
            exclude_line_noise_hz=self.exclude_line_noise_hz,
            bands_hz=self.bands_hz,
            include_quality_features=self.include_quality_features,
            varbose_progress=self.varbose_progress,
        )

    def get_segments_for_data(
        self,
        data,
        segment_length=None,
        segment_overlap=None,
        signal_frequency=None,
        return_metadata=False,
    ):
        data = np.asarray(data, dtype=float).reshape(-1)
        segment_length = self.segment_length if segment_length is None else segment_length
        segment_overlap = self.segment_overlap if segment_overlap is None else segment_overlap
        signal_frequency = self.signal_frequency if signal_frequency is None else signal_frequency
        self.data = data
        self.segment_length = segment_length
        self.segment_overlap = segment_overlap
        self.signal_frequency = signal_frequency

        self.data_segmenter = DIHC_CSDDataSegmenter(
            data,
            segment_length=segment_length,
            segment_overlap=segment_overlap,
            signal_frequency=signal_frequency,
            varbose_progress=self.varbose_progress,
            drop_last_incomplete_segment=self.drop_last_incomplete_segment,
        )
        if return_metadata:
            rows = []
            for seg_no, start, end, segment in self.data_segmenter.generate_segments(return_metadata=True):
                rows.append({
                    "Segment_No": seg_no,
                    "Start_Sample": start,
                    "End_Sample": end,
                    "Start_Time": start / signal_frequency if signal_frequency else np.nan,
                    "End_Time": end / signal_frequency if signal_frequency else np.nan,
                    "Segment_Data": segment,
                })
            return pd.DataFrame(rows)
        return self.data_segmenter.get_all_segments()

    def extract_features_from_data(
        self,
        data,
        feature_names=None,
        segment_length=None,
        segment_overlap=None,
        signal_frequency=None,
        manage_exceptional_data=0,
        include_segment_metadata=True,
    ):
        if feature_names is None:
            feature_names = []
        data = np.asarray(data, dtype=float).reshape(-1)
        segment_length = self.segment_length if segment_length is None else segment_length
        segment_overlap = self.segment_overlap if segment_overlap is None else segment_overlap
        signal_frequency = self.signal_frequency if signal_frequency is None else signal_frequency

        self.data = data
        self.segment_length = segment_length
        self.segment_overlap = segment_overlap
        self.signal_frequency = signal_frequency

        self.data_segmenter = DIHC_CSDDataSegmenter(
            data,
            segment_length=segment_length,
            segment_overlap=segment_overlap,
            signal_frequency=signal_frequency,
            varbose_progress=False,
            drop_last_incomplete_segment=self.drop_last_incomplete_segment,
        )
        self.feat_extractor = self._make_extractor(signal_frequency, manage_exceptional_data)
        iterator = list(self.data_segmenter.generate_segments(return_metadata=True))
        progress_iterator = iterator
        if self.varbose_progress and tqdm is not None:
            progress_iterator = tqdm(iterator, desc="Extracting CSD features", file=sys.stdout)

        all_feat_df = pd.DataFrame()
        for seg_no, start, end, seg_data in progress_iterator:
            feat_df = self.feat_extractor.generate_features(seg_no, seg_data, feature_names)
            if include_segment_metadata:
                feat_df.insert(1, "Start_Sample", start)
                feat_df.insert(2, "End_Sample", end)
                feat_df.insert(3, "Start_Time", start / signal_frequency if signal_frequency else np.nan)
                feat_df.insert(4, "End_Time", end / signal_frequency if signal_frequency else np.nan)
            all_feat_df = pd.concat([all_feat_df, feat_df], ignore_index=True)
        return all_feat_df

    def validate_segment_data_for_signal_frequency(self, data, signal_frequency):
        arr = np.asarray(data)
        if arr.ndim != 2:
            return False
        if signal_frequency is None:
            return True
        first_len = arr.shape[1]
        return all(len(row) == first_len for row in arr)

    def extract_features_from_segments(
        self,
        data,
        feature_names=None,
        signal_frequency=None,
        manage_exceptional_data=0,
        include_segment_metadata=True,
    ):
        if feature_names is None:
            feature_names = []
        arr = np.asarray(data, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError("data must be a 1-D segment or a 2-D array with shape (n_segments, n_samples).")

        signal_frequency = self.signal_frequency if signal_frequency is None else signal_frequency
        if not self.validate_segment_data_for_signal_frequency(arr, signal_frequency):
            raise ValueError("The segment array is not valid.")

        self.feat_extractor = self._make_extractor(signal_frequency, manage_exceptional_data)
        all_feat_df = pd.DataFrame()
        iterator = enumerate(arr, start=1)
        if self.varbose_progress and tqdm is not None:
            iterator = tqdm(list(iterator), desc="Extracting CSD features from segments", file=sys.stdout)

        for seg_no, seg_data in iterator:
            feat_df = self.feat_extractor.generate_features(seg_no, seg_data, feature_names)
            if include_segment_metadata:
                start = int((seg_no - 1) * len(seg_data))
                end = int(seg_no * len(seg_data))
                feat_df.insert(1, "Start_Sample", start)
                feat_df.insert(2, "End_Sample", end)
                feat_df.insert(3, "Start_Time", start / signal_frequency if signal_frequency else np.nan)
                feat_df.insert(4, "End_Time", end / signal_frequency if signal_frequency else np.nan)
            all_feat_df = pd.concat([all_feat_df, feat_df], ignore_index=True)
        return all_feat_df

    def extract_features(self, data, **kwargs):
        arr = np.asarray(data, dtype=float)
        if arr.ndim == 1:
            return self.extract_features_from_data(arr, **kwargs)
        if arr.ndim == 2:
            return self.extract_features_from_segments(arr, **kwargs)
        raise ValueError("data must be 1-D continuous data or a 2-D segment array.")
