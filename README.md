# Molecular subtypes and 12-month survival at incident bone-metastasis onset: a zero-left-truncation cohort study of 4,073 patients

Reproducible cohort-acquisition scripts, zero-left-truncation survival recalibration and transportability models in Python and R, figure-generation code, and frozen aggregate summary results accompanying the study above. All analyses use publicly available cBioPortal clinico-genomic cohorts; no individual-level clinical data are redistributed here.

## Contents

### `code/`
- `code/01_download_full_cohorts.py`
- `code/02_master_analysis_engine.py`
- `code/02b_r_survival_crosscheck.R`
- `code/02c_prediction_time_upgrade.py`
- `code/02d_incident_extended_metrics.py`
- `code/02e_incident_transport_audit.py`
- `code/03_generate_all_figures.py`

### `results/`
- `results/master_results.json`
- `results/prediction_time_partial.json`
- `results/r_crosscheck_results.json`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and R dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify file integrity against `environment/manifest_sha256.json`.
3. Execute the data-acquisition, statistical analysis, cross-verification, and figure-generation scripts in order:

```bash
python3 code/01_download_full_cohorts.py
python3 code/02_master_analysis_engine.py && Rscript code/02b_r_survival_crosscheck.R
python3 code/02c_prediction_time_upgrade.py && python3 code/02d_incident_extended_metrics.py
python3 code/02e_incident_transport_audit.py && python3 code/03_generate_all_figures.py
```

## License

Released under the MIT License. See `LICENSE` for details.
