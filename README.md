# Sleep-stage classification from single-channel EEG, served on AWS

Classifies each 30-second epoch of a night's EEG (Fpz-Cz) into one of five sleep
stages (W, N1, N2, N3, REM), trained on the public
[Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) dataset.
The model is served as a FastAPI service in a Docker container on **AWS Lambda behind
API Gateway**, and every push to `main` is tested and deployed by **GitHub Actions using
OIDC** (no stored AWS keys).

**Live API:** https://t7ivdpm88l.execute-api.ap-southeast-2.amazonaws.com/docs
(interactive docs; throttled to 5 requests/s, so the first call after a quiet period
takes a few seconds while Lambda starts).

## Architecture

```mermaid
flowchart LR
    client["Client<br/>(curl, Python, /docs)"] -->|HTTPS| apigw["API Gateway<br/>HTTP API, throttled"]
    apigw --> lambda["AWS Lambda<br/>container image:<br/>FastAPI + Lambda Web Adapter"]
    lambda -->|"s3:GetObject<br/>(least-privilege role)"| s3[("S3<br/>models/v1/lgbm.txt")]
    lambda --> logs["CloudWatch Logs"]
    subgraph cicd["CI/CD on push to main"]
        gh["GitHub Actions<br/>ruff + pytest"] -->|"OIDC: short-lived credentials"| ecr[("ECR<br/>image tagged with commit SHA")]
        ecr -->|update-function-code| lambda
    end
```

| Component | Why |
|---|---|
| **Lambda (container image)** | Pay per request and nothing when idle, which suits a demo. The [Lambda Web Adapter](https://github.com/aws/aws-lambda-web-adapter) runs the unchanged FastAPI app, so the same image runs locally with `docker run` |
| **API Gateway (HTTP API)** | HTTPS endpoint and request throttling (5 req/s, burst 10) to cap cost |
| **S3** | Model artifacts are versioned separately from code (`models/v1/`). A new model needs no image rebuild |
| **ECR** | Private registry with vulnerability scanning on push |
| **IAM** | Two least-privilege roles, kept as code in [`infra/`](infra/). The Lambda role can only read `models/*` in one bucket and write its own logs. The GitHub deploy role can only push to one ECR repository and update one function, and only from this repo's `main` branch |
| **Budgets** | Monthly cost alert |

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
| 1D-CNN | 5 conv layers, 230k parameters, input of 3 consecutive epochs (90 s) normalised per night. Weighted cross-entropy, AdamW, early stopping on validation κ. Exported to ONNX (not served yet; the API uses LightGBM) |

## Using the API

```bash
URL=https://t7ivdpm88l.execute-api.ap-southeast-2.amazonaws.com

curl "$URL/health"
# {"status":"ok","version":"0.1.0","model_source":"s3://.../models/v1", ...}
```

`POST /predict` takes Fpz-Cz EEG in microvolts and returns one stage per 30-second epoch
(at least 10 epochs; any sampling rate, resampled to 100 Hz):

```bash
curl -X POST "$URL/predict" -H "Content-Type: application/json" \
     -d '{"signal": [ ...at least 30000 values... ], "sfreq": 100}'
# {"model":"lgbm","epoch_sec":30.0,"n_epochs":20,"stages":["W","N2","N2",...]}
```

[`scripts/try_predict.py`](scripts/try_predict.py) sends 10 minutes of a real Sleep-EDF
recording (`API_URL=$URL python scripts/try_predict.py`). `POST /predict/edf` accepts an EDF upload.
On AWS, requests are limited to about 6 MB by Lambda, so whole-night EDF files only work
when running the container locally.

## Run locally

```bash
docker build -t sleepstage-api .
docker run --rm -p 8080:8080 -v "$PWD/models:/app/models" sleepstage-api
# open http://127.0.0.1:8080/docs
```

## Reproduce the models

Requires Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[cnn,viz,dev,api]"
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
api/              FastAPI service (/health, /predict, /predict/edf)
infra/            IAM trust and permission policies (JSON)
.github/workflows CI/CD: lint, test, build, push to ECR, deploy to Lambda, smoke test
models/           deployable artifacts: lgbm.txt, cnn.onnx
reports/          metrics (JSON), confusion matrices, RESULTS.md, split.json
tests/            unit tests (pytest)
```

## Possible next steps

- Upload whole-night EDF files directly to S3 with a pre-signed URL, so they avoid the Lambda request limit
- Serve the 1D-CNN through ONNX Runtime alongside LightGBM
- Sequence models over many epochs, which typically help N1 and N3

## Data and citation

Sleep-EDF Expanded is published on PhysioNet under the Open Data Commons Attribution License v1.0.

- B. Kemp, A. H. Zwinderman, B. Tuk, H. A. C. Kamphuisen, J. J. L. Oberyé. Analysis of a
  sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.
  *IEEE Trans. Biomed. Eng.* 47(9):1185–1194, 2000.
- A. L. Goldberger et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215–e220, 2000.
