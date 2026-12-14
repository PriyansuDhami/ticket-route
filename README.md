# TicketRoute

Calibrated document routing with explicit abstention.

Train-only TF-IDF and logistic regression, separate sigmoid calibration and threshold-selection subsets, then one original-test evaluation. The 4-topic historical document benchmark is a support-routing **proxy**, not real support-ticket data.

Held-out macro-F1: **0.853** on 1,446 cleaned test documents. Validation-selected confidence threshold 0.51 retained **92.46%** test coverage with **10.62%** accepted error, so the 10% validation error budget did not transfer exactly. This is documented rather than concealed. Read [metrics](reports/metrics.json) and [model card](reports/MODEL_CARD.md).

Before training on a clean checkout, run `python download.py` to obtain the official scikit-learn 20 Newsgroups cache. Source: [scikit-learn dataset documentation](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset). Headers, footers and quotes are removed, as are empty/normalized duplicate documents and exact development/test overlap. Raw messages are not redistributed; historical content can be offensive.

After training, run `python -m uvicorn app:app --host 127.0.0.1 --port 8021`. POST `/predict` accepts `{"texts":["A spacecraft orbit question"]}` with up to 32 nonempty documents of at most 8,000 characters each. Rejected confidence returns a null label and `abstained=true`. `/health` reports whether a local artifact is loaded. Cold start without an artifact remains unready and inference returns 503. Load only trusted joblib artifacts.

Local prediction timings exclude HTTP overhead and cold starts. The local API has no authentication or production deployment claim. Calibration is not a confidence guarantee or a formal OOD detector.

## Reproduce locally

Requires Python 3.12 for the tested environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python download.py
.\.venv\Scripts\python train.py
.\.venv\Scripts\python -m pytest -q
```

On Linux/macOS use `.venv/bin/python`. Data downloads require internet; unit/API contract tests use local synthetic fixtures. Generated aggregate reports are committed, while raw data and executable model artifacts are generated locally.

## Verification

The main pipeline and local tests were run on 14 December 2026. The included workflow runs offline tests; its presence alone does not certify a remote CI pass. These are portfolio prototypes, not production deployments. See `reports/environment.json` for the tested runtime.

## Optional container

Train locally first when this project needs an artifact, then `docker build -t ticket-route .` and `docker run --rm -p 127.0.0.1:8020:8000 ticket-route`. The recipe is provided; a container build/run was not verified in this session. Model artifacts are excluded from Git but included in a local build context when present.
