"""Single-channel data segmentation for DIHC_CSDFeatureManager."""

import sys
import numpy as np

try:
    if "ipykernel" in sys.modules:
        from tqdm.notebook import tqdm
    else:
        from tqdm import tqdm
except ImportError:
    tqdm = None


class DIHC_CSDDataSegmenter:
    def __init__(
        self,
        data,
        segment_length=None,
        segment_overlap=0,
        signal_frequency=256,
        varbose_progress=False,
        drop_last_incomplete_segment=True,
    ):
        self.data = np.asarray(data, dtype=float).reshape(-1)
        self.segment_length = segment_length
        self.segment_overlap = segment_overlap
        self.signal_frequency = signal_frequency
        self.varbose_progress = varbose_progress
        self.drop_last_incomplete_segment = drop_last_incomplete_segment
        self.seg_len, self.seg_mov, self.num_segs = self.get_segment_metadata()

    def get_segment_metadata(self):
        if self.segment_length is None:
            return len(self.data), len(self.data), 1

        if self.signal_frequency is None:
            seg_len = int(self.segment_length)
            seg_overlap = int(self.segment_overlap or 0)
        else:
            seg_len = int(round(float(self.segment_length) * float(self.signal_frequency)))
            seg_overlap = int(round(float(self.segment_overlap or 0) * float(self.signal_frequency)))

        seg_mov = int(seg_len - seg_overlap)
        if seg_len <= 0:
            raise ValueError("segment_length must produce a positive segment length.")
        if seg_mov <= 0:
            raise ValueError("segment_overlap must be smaller than segment_length.")

        if len(self.data) < seg_len:
            num_segs = 0 if self.drop_last_incomplete_segment else 1
        else:
            num_segs = int((len(self.data) - seg_len) / seg_mov + 1)

        return seg_len, seg_mov, num_segs

    def generate_segments(self, return_metadata=False):
        if len(self.data) == 0:
            raise ValueError("Data is empty.")

        if self.segment_length is None:
            if return_metadata:
                yield 1, 0, len(self.data), self.data
            else:
                yield self.data
            return

        if self.num_segs == 0:
            return

        iterator = range(self.num_segs)
        if self.varbose_progress and tqdm is not None:
            iterator = tqdm(iterator, desc="Generating segments", file=sys.stdout)

        for index in iterator:
            start = int(index * self.seg_mov)
            end = int(start + self.seg_len)

            if end > len(self.data):
                if self.drop_last_incomplete_segment:
                    continue
                segment = np.full(self.seg_len, np.nan, dtype=float)
                available = self.data[start:]
                segment[:len(available)] = available
            else:
                segment = self.data[start:end]

            if return_metadata:
                yield index + 1, start, end, segment
            else:
                yield segment

    def get_all_segments(self):
        return np.asarray(list(self.generate_segments(return_metadata=False)))
