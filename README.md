# Sleep-stage classification from single-channel EEG, served on AWS

Classifies each 30-second epoch of a night's EEG (Fpz-Cz) into one of five sleep
stages (W, N1, N2, N3, REM), trained on the public
[Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) dataset.
The end goal is a containerised API deployed on AWS with CI/CD. See the [roadmap](#roadmap).

> **Status:** step 1 of 4 is done (data pipeline and models). The API and AWS deployment come next.

## Results

Evaluated on **16 held-out subjects** (38,269 epochs) who were never used in
training or model selection. The split is by subject, not by epoch or night, so
both nights of a person always fall in the same set (`reports/split.json`).

| Model | Accuracy | Cohen's κ | Macro F1 | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM on band-power features | 0.771 | **0.693** | **0.727** | 0.880 | 0.418 | 0.804 | 0.785 | 0.747 |
| 1D-CNN on raw EEG | 0.740 | 0.662 | 0.700 | 0.901 | 0.449 | 0.738 | 0.660 | 0.751 |

These numbers are copied from [`reports/RESULTS.md`](reports/RESULTS.md), which
`python -m sleepstage.report` generates from the metric files the training scripts write.

<p align="center">
  <img src="reports/lgbm_confusion.png" width="45%" alt="LightGBM confusion matrix">
  <img src="reports/cnn_confusion.png" width="45%" alt="1D-CNN confusion matrix">
</p>

**Observations**
- Both models reach a validation κ of about 0.78 but score lower on the test subjects.
  The gap shows how much performance varies between people, which is why the split is by subject.
- N1 is the hardest stage (F1 of about 0.42 to 0.45), as is typical for single-channel staging.
  It is mostly confused with W, N2 and REM.
- The feature-based LightGBM currently beats the small CNN, mainly on N2 and N3.
  The CNN sees only ±1 epoch of context, while the LightGBM features use ±2.

## Method

| | |
|---|---|
| Data | Sleep Cassette (SC) study: 153 nights from 78 healthy subjects, EEG Fpz-Cz at 100 Hz |
| Labels | Rechtschaffen & Kales stages mapped to 5 classes (S3 and S4 → N3). Movement and unscored epochs are dropped. Wake is trimmed to 30 min before and after the sleep period. 195,469 epochs in total |
| Split | 54 / 8 / 16 subjects for train / validation / test, with a fixed seed |
| Features | Welch PSD (4 s windows): absolute and relative power in 7 bands, band ratios, spectral entropy, edge frequencies, Hjorth parameters and amplitude statistics (30 per epoch). These are z-scored within each night and combined with ±2 neighbouring epochs, giving 180 features (the raw values plus 5 z-scored copies) |
| LightGBM | Multiclass, balanced class weights, early stopping on the validation subjects |
| 1D-CNN | 5 conv layers, 230k parameters, input of 3 consecutive epochs (90 s) normalised per night. Weighted cross-entropy, AdamW, early stopping on validation κ. Exported to ONNX for lightweight serving |

## Reproduce

Requires Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[cnn,viz,dev]"
python -m sleepstage.download     # 7.6 GB from PhysioNet's open-data mirror on AWS
python -m sleepstage.data         # 30 s epochs -> data/processed/*.npz
python -m sleepstage.train_lgbm   # about 3 min on 4 CPU cores
python -m sleepstage.train_cnn    # about 1 h on 4 CPU cores
python -m sleepstage.report
pytest
```

## Repository layout

```
src/sleepstage/   download, epoching, features, split, training and evaluation code
models/           deployable artifacts: lgbm.txt, cnn.onnx
reports/          metrics (JSON), confusion matrices, RESULTS.md, split.json
tests/            unit tests (pytest)
```

## Roadmap

1. ✅ Data pipeline, LightGBM baseline and 1D-CNN with subject-wise evaluation
2. FastAPI service (`/predict`, `/health`) in Docker
3. AWS deployment: ECR, Lambda container image behind API Gateway, model artifact in S3,
   least-privilege IAM and a billing alarm
4. GitHub Actions CI/CD with OIDC (no stored AWS keys), plus an architecture diagram and live demo

## Data and citation

Sleep-EDF Expanded is published on PhysioNet under the Open Data Commons Attribution License v1.0.

- B. Kemp, A. H. Zwinderman, B. Tuk, H. A. C. Kamphuisen, J. J. L. Oberyé. Analysis of a
  sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.
  *IEEE Trans. Biomed. Eng.* 47(9):1185–1194, 2000.
- A. L. Goldberger et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215–e220, 2000.
