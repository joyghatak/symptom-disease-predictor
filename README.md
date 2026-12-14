# Symptom Disease Predictor

**A Streamlit symptom-to-condition ranking prototype with rule-based red-flag checks and an optional Gemini assistant.**

> **Medical safety notice:** This is an educational software prototype, not a medical device or diagnostic service. It cannot diagnose or rule out a condition. It must not be used to decide treatment or delay urgent care. If symptoms are severe or urgent, contact local emergency services or a qualified healthcare professional.

## Overview

The application lets a user select symptoms and requests a preliminary condition ranking from a saved Bernoulli Naive Bayes model. The code also includes:

- A simple emergency keyword layer for selected red-flag phrases.
- A small rule-based shortcut for a specific symptom combination.
- Feature-column discovery from a remote CSV dataset.
- An optional Gemini conversational assistant with offline fallback guidance.

The app is a lightweight prototype; its rules and predictions should not be interpreted as clinical triage.

## Prediction flow

```text
User-selected symptoms
        |
        v
Emergency keyword checks
        |
        v
Small rule-based shortcut
        |
        v
Symptom feature-vector construction
        |
        v
Saved Bernoulli Naive Bayes model
        |
        v
Condition label + model probability
        |
        +----> Optional Gemini assistant
        |
        v
Streamlit result view
```

The main prediction implementation is in `src/predictor.py`. The model training script in `src/model.py` trains a BernoulliNB classifier with `alpha=0.1` and saves it as `model.joblib`. The optional assistant implementation is in `src/agent.py`.

## Repository contents

```text
symptom-disease-predictor/
├── app.py
├── model.joblib
├── requirements.txt
└── src/
    ├── agent.py
    ├── data_loader.py
    ├── model.py
    ├── predictor.py
    └── preprocess.py
```

The current repository also contains Python bytecode cache files under `src/__pycache__/`. These are generated runtime files and are not needed for normal source control; remove them in a separate cleanup and add `__pycache__/` to `.gitignore`.

## Data and model

The prediction code expects a CSV with a `diseases` target column and symptom feature columns. The training module refers to:

```text
data/Final_Augmented_dataset_Diseases_and_Symptoms.csv
```

The predictor currently downloads the feature schema/data from a Google Drive URL embedded in `src/predictor.py`. The CSV itself is not included in the repository tree. Confirm the dataset's provenance, redistribution terms, version, and availability before retraining or redistributing it.

The committed `model.joblib` is loaded with joblib. Serialized Python model files should only be loaded from trusted sources and may depend on compatible scikit-learn/joblib versions.

The training script uses a random 80/20 train/test split with `random_state=42` and prints accuracy when run. The repository does not include a committed, reproducible evaluation report or dataset/split audit, so this README does not claim a model accuracy.

## Requirements

The committed `requirements.txt` lists:

- Streamlit
- pandas
- scikit-learn
- joblib
- google-genai
- requests
- python-dotenv

A complete lockfile and exact tested Python version are not currently present.

## Installation

```bash
git clone https://github.com/joyghatak/symptom-disease-predictor.git
cd symptom-disease-predictor
python -m venv .venv
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the application

```bash
streamlit run app.py
```

The app runs at the local URL printed by Streamlit, usually `http://localhost:8501`.

The repository includes a saved `model.joblib`; the dataset is not present in the tracked root tree. Runtime feature-schema loading therefore depends on the configured remote CSV remaining accessible.

## Optional Gemini assistant

The application reads the Gemini API key from Streamlit secrets or the `GEMINI_API_KEY` environment variable. Never hardcode a key in Python or commit it to Git.

**PowerShell**

```powershell
$env:GEMINI_API_KEY = "YOUR_API_KEY"
streamlit run app.py
```

**Linux / macOS**

```bash
export GEMINI_API_KEY="YOUR_API_KEY"
streamlit run app.py
```

For Streamlit secrets, create `.streamlit/secrets.toml` locally:

```toml
GEMINI_API_KEY = "YOUR_API_KEY"
```

Keep this file out of Git. The assistant code currently allows the Gemini 2.0 Flash and Gemini 2.5 Flash model identifiers and includes a session-local request counter and timeout handling. Without a key or when the service fails, the code returns an offline fallback message.

Messages sent to Gemini include symptom context and the user's question. Do not submit identifiable or sensitive health information to a third-party model service.

## Security action required

A Gemini credential was present directly in the previously committed `app.py`. The current source has been changed to read the key from secrets/environment configuration, but editing the latest file does **not** invalidate the old credential or erase it from Git history.

**Revoke the exposed key in Google AI Studio and create a replacement.** Review repository history and deployment logs for any other copies. Do not reuse the exposed key.

## Limitations

- The emergency layer is based on a small set of string/keyword checks and cannot safely identify or exclude all emergencies.
- The rule shortcut is simplistic and is not a validated clinical rule.
- The model depends on a remote dataset/schema URL and a separately committed serialized model.
- The training script uses a simple random split; no patient-level, source-level, or time-based split audit is committed.
- No reproducible performance report, class-wise evaluation, calibration study, or external validation is included in the repository.
- The displayed model probability is not a calibrated measure of an individual's disease risk.
- The Gemini assistant can generate inaccurate or incomplete health information.
- Generated or downloaded dataset content may be unavailable or change without notice.

## Screenshots

No committed UI screenshot was identified in the inspected repository. Add genuine screenshots under `docs/images/` after capturing the running application. Do not use mockups as evidence of implemented screens.

## License

No top-level `LICENSE` file was present in the inspected repository. Confirm the rights to the source code, model artefact, and dataset before adding a licence.
