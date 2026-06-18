# DIHC CSD FeatureManager

A DIHC-style Python feature manager for **new per-channel five-second EEG features**
related to critical slowing down (CSD) and seizure-onset detection.

This package is intentionally similar to the previous `DIHC_FeatureManager`.

## Basic use

```python
from DIHC_CSDFeatureManager import DIHC_CSDFeatureManager

manager = DIHC_CSDFeatureManager(
    signal_frequency=256,
    segment_length=5,
    segment_overlap=0,
)

df = manager.extract_features_from_data(
    data,
    segment_length=5,
    segment_overlap=0,
    signal_frequency=256,
)
```

The library performs segmentation internally and returns a pandas DataFrame.

## Where the CSD features are

The direct CSD markers are:

- **variance** — already available in your previous 92-feature library;
- **autocorrelation features** — newly extracted here:
  - `acf_width_halfmax_seconds`
  - `acf_lag1`
  - `acf_integrated_time_seconds`
  - `acf_decay_tau_seconds`
  - `ar1_phi`
  - `return_rate_per_second`

The remaining features such as line length, RMS, spectral centroid and spectral
edge frequency are onset-supporting features, not direct CSD markers.

## Main methods

```python
segments = manager.get_segments_for_data(data, segment_length=5, segment_overlap=0, signal_frequency=256)

df = manager.extract_features_from_data(data, segment_length=5, segment_overlap=0, signal_frequency=256)

df2 = manager.extract_features_from_segments(segments, signal_frequency=256)
```

## Selected features only

```python
csd_names = manager.get_csd_feature_names()

df_csd = manager.extract_features_from_data(
    data,
    feature_names=csd_names,
    segment_length=5,
    segment_overlap=0,
    signal_frequency=256,
)
```

## Output

The returned DataFrame includes:

- `Segment_No`
- `Start_Sample`
- `End_Sample`
- `Start_Time`
- `End_Time`
- selected new features

## Files included

- `DIHC_CSDFeatureManager/` — source package
- `Main.py` — demonstration script
- `Main.ipynb` — demonstration notebook
- `csd_feature_catalog.csv` — feature list
- `reference_data/eeg_all_features_python.csv` — previous 92-feature reference CSV from the uploaded old library
- `reference_data/eeg_signal_data.csv` — previous demo EEG signal CSV from the uploaded old library
- `validation_outputs/` — generated demo outputs

## Installation

```bash
pip install -e .
```

## Test/demo

```bash
python Main.py
python -m pytest tests -q
```
