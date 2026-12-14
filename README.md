# Clinical ASR research API (draft)

A separate, local-first research prototype for importing ASR records and
visit-level assessment labels, evaluating transcript baselines, and serving
locally fitted model artifacts.

> **Research prototype only.** It does not diagnose, estimate clinical scores,
> or provide clinical advice. Do not put identifiable or real patient data into
> this prototype. SQLite is unencrypted and the API has no authentication; keep
> it on loopback and use synthetic/de-identified data only.

## Example input formats

`examples/outcomes.csv` follows the supplied research header: `research_ID`,
`pseudo_unq_id`, `dir_name`, `DIAG`, demographics, and the PHQ-9, GAD-7, and
MoCA columns. Each row represents one visit. `research_ID` is the participant
grouping key; `pseudo_unq_id` identifies that visit.

`examples/asr_json/` contains one ASR record per JSON file, named after the
audio (`SYN_D001_V01_Q1.json` through `SYN_D001_V01_Q3.json`). Q1 is a generic
picture description, Q2 is animal naming in one minute, and Q3 is P-word
fluency in one minute. Each visit's three files join to one CSV row through
`dir_name`. All IDs, labels, transcripts, audio paths, and scores are synthetic;
the `.wav` files are not included.

Example synthetic transcripts:

- Q1: `A person is standing beside a table. A small dog is looking at a ball.`
- Q2 (60 seconds): `dog, cat, horse, rabbit, ...`
- Q3 (60 seconds): `paper, picture, people, purple, ...`

MCI response lengths use overlapping ranges with HC; dementia responses are
generated shorter on average. This is a deliberately artificial data pattern,
not a description of how people with those diagnoses actually speak.

The generated example cohort has 52 participants and 94 visits: 10 dementia
(5 with 3 visits and 5 with 2), 20 MCI (10 with 3, 5 with 2, 5 with 1), and 22
HC (20 with 1, 2 with 2). This follows the later exact counts and therefore
does **not** represent “98% with no repeat visit”: 25 of the 52 participants
have one visit. There are 282 Q1-Q3 JSON files; 14 (about 5%) have an empty
transcript. MCI and HC responses are intentionally overlapping, while the
synthetic dementia responses are generally shorter. These artificial patterns
must not be treated as clinical evidence.

Across the 94 visits, the generator makes 75 PHQ-9 scores below 5 and 75 GAD-7
scores from 0 to 5; it includes scores up to 27 and 21 respectively. MoCA has
84 totals above 25 and 10 between 15 and 24. The generated MoCA subscores sum
to the total. Score distributions are synthetic and are not intended to
represent a real cohort; scores are generated independently of diagnosis and
transcript content, so they contain no designed predictive relationship.

Regenerate the deterministic CSV and per-question JSON examples with:

```bash
python examples/generate_synthetic_data.py
```

## Research CSV/TSV and ASR JSON

The importer also accepts the research format:

- `research_ID` maps to `participant_id`
- `pseudo_unq_id` maps to `visit_id`
- `dir_name` links the CSV row to ASR JSON whose `audio_file` starts with that
  directory name, for example `DIRNAME_Q1.wav`; the importer also derives this
  name from the audio filename when the JSON has no `dir_name` field
- `DIAG`, `PHQ-9`, `GAD-7`, age, gender, and MoCA columns are stored with the
  matching visit
- ASR JSON transcript, duration, word count, and word timestamps are stored on
  the response identified from `_Q<number>` in `audio_file`
- up to Q1-Q14 are accepted; empty transcript records are retained for coverage
  counts and excluded from text features
- blank cells and `X`/`XX` (case-insensitive) are treated as missing values;
  required participant/visit identifiers still cannot be missing

CSV and tab-separated TSV are detected automatically. Import outcomes first,
then JSON records:

```bash
python -m clinical_asr_api.import_data \
  --outcomes-csv examples/outcomes.csv \
  --visits-json examples/asr_json
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
uvicorn clinical_asr_api.main:app --app-dir src --host 127.0.0.1 --port 8000
```

By default the database is `data/research.sqlite3`; override it with
`CLINICAL_ASR_DB`. Do not bind to a public or shared network. The database is
created automatically.

```bash
python -m clinical_asr_api.import_data \
  --visits-json examples/asr_json \
  --outcomes-csv examples/outcomes.csv
```

The CLI imports the CSV outcomes/visit links first, then imports the ASR
records by matching their audio filename to `dir_name`. It also retains
compatibility with the earlier participant/visit JSON and outcome CSV format.

```bash
curl -X POST http://127.0.0.1:8000/participants/P001/visits \
  -H 'Content-Type: application/json' \
  -d '{"participant_id":"P001","visit_id":"visit-3","responses":[{"question_id":"Q1","text":"Synthetic answer","timestamp":"2026-07-14T10:00:00Z"}]}'
curl -X POST http://127.0.0.1:8000/participants/P001/visits/visit-1/outcome \
  -H 'Content-Type: application/json' \
  -d '{"gad7_total":5,"moca_subscores":{"attention":4}}'
curl http://127.0.0.1:8000/participants/P001
```

## API draft

- `GET /health`
- `POST /participants/{participant_id}/visits` — create/update a visit and its
  transcripts. Updating replaces that visit's response rows but preserves its
  separately saved outcome.
- `POST /participants/{participant_id}/visits/{visit_id}/outcome` — save
  optional target values for an existing visit.
- `GET /participants/{participant_id}` — retrieve visits, transcript rows, and
  outcomes.
- `POST /predict` — accept one ASR JSON object or a list of question records
  from the same visit and return local model predictions.

The API has a local prediction endpoint for fitted artifacts. Evaluation
metrics and plots are produced offline from labeled holdout/CV data; they
cannot be calculated from one unlabeled session.

## Participant-independent baseline evaluation

After importing data, run both a participant-grouped 80/20 holdout and 5-fold
grouped cross-validation on the remaining 80% training participants, then
refit the selected baseline on all available training data:

```bash
python -m clinical_asr_api.train \
  --database data/research.sqlite3 \
  --output-dir data/evaluation \
  --cv-folds 5 \
  --fit-final \
  --model-dir data/models
```

Diagnosis (`DIAG`) uses TF-IDF plus logistic regression. PHQ-9, GAD-7, MoCA
total, and each available MoCA subscore use TF-IDF plus Ridge regression.
The transcripts from a visit are concatenated with their question IDs (for
example, `Q1: ...` and `Q3: ...`), so one visit-level model can use text from
multiple prompts. Empty questions add no text. Age and gender are not model
features. Missing outcome labels are excluded separately per target, never
imputed as zero.

The splitter groups on `research_ID`; repeat visits cannot appear on both sides
of a fold. The holdout reserves approximately 20% of participant groups and
the 5-fold CV uses only the remaining training participants, so the two
prediction sets do not overlap. CV gives one out-of-fold prediction per
eligible training visit. Continuous scores are stratified using temporary rank
bins for fold balance; the model still predicts the original numeric score.
Metrics are visit-level: participants with more recorded visits contribute
more observations. If the intended result is one estimate per participant,
aggregate predictions by participant before scoring.

The evaluation directory contains:

- `predictions.csv`: actual and predicted values, fold, participant/visit IDs,
  evaluation scope, and class probability JSON where applicable
- `metrics.csv`: holdout and pooled out-of-fold accuracy, balanced accuracy,
  macro F1, macro and per-class sensitivity/specificity, MAE, RMSE, R2, and
  fold mean/SD
- `question_coverage.csv`: nonempty/missing visit transcript count for Q1-Q14
- `summary.md` and PNG plots: confusion matrices and one-vs-rest ROC for
  diagnosis; predicted-vs-actual/error-bar and residual plots for scores; a
  question coverage plot
- `data/models/manifest.json` and one `.joblib` per target when `--fit-final`
  is provided

The classification probabilities are uncalibrated. API score intervals use
the empirical 90th percentile of CV absolute errors; plot error bars use the
corresponding evaluation residuals. Neither is a formal confidence interval.
Fold CV is for evaluation, not a production model:
`--fit-final` refits one final pipeline per target on all eligible labeled
participants after evaluation. Preserve an independent final test set if you
need an unbiased final performance estimate.

### Step-by-step examples

Run commands from the repository root. The examples below use `.venv/bin/...`
so they use the installed project environment even if the virtual environment
has not been activated. On Windows, use the equivalent `.venv\\Scripts\\...`
executables.

#### 1. Install and generate/read the synthetic input

Set up the environment once:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
```

Regenerate the deterministic synthetic cohort if needed:

```bash
.venv/bin/python examples/generate_synthetic_data.py
```

Inspect one source ASR record (this is a JSON file, not an audio file):

```bash
.venv/bin/python -m json.tool examples/asr_json/SYN_D003_V01_Q3.json
```

It contains `audio_file`, `duration`, `transcript`, and word timestamps.
`SYN_D003_V01` matches a row's `dir_name` in `outcomes.csv`; `D003` is the
participant and `D003_visit1` is the visit. The API predicts from transcript
text and does not read or transcribe the WAV file.

#### 2. Import and read the synthetic cohort

Import outcomes first, then the ASR JSON records. Use a separate database and
output directory for this demo so it cannot overwrite another dataset:

```bash
.venv/bin/python -m clinical_asr_api.import_data \
  --database data/synthetic_demo/research.sqlite3 \
  --outcomes-csv examples/outcomes.csv \
  --visits-json examples/asr_json
```

Expected counts are 94 outcome/visit rows and 282 ASR records. To retrieve a
participant and their visits after starting the API in step 4, call:

```bash
curl http://127.0.0.1:8000/participants/D003
```

#### 3. Evaluate, then fit final models

The evaluation always produces a participant-grouped holdout and CV results.
This command uses a 20% holdout and 5 folds over the remaining training
participants. `--fit-final` additionally refits one final model per available
target on all labeled records and saves it for local prediction:

```bash
.venv/bin/python -m clinical_asr_api.train \
  --database data/synthetic_demo/research.sqlite3 \
  --output-dir data/synthetic_demo/evaluation \
  --cv-folds 5 \
  --fit-final \
  --model-dir data/synthetic_demo/models
```

Open `data/synthetic_demo/evaluation/summary.md` for metrics and plot links.
The directory also contains `predictions.csv`, `metrics.csv`,
`question_coverage.csv`, and PNG plots. The model directory contains
`manifest.json` and one `.joblib` per fitted target. The CV/holdout models
measure evaluation performance; the final refit models are separate artifacts
for prediction. Synthetic metrics and models are demonstrations only.

#### 4. Start the local API and request a prediction

In a terminal that stays open, start the API bound to loopback:

```bash
CLINICAL_ASR_DB=data/synthetic_demo/research.sqlite3 \
CLINICAL_ASR_MODEL_DIR=data/synthetic_demo/models \
  .venv/bin/uvicorn clinical_asr_api.main:app --app-dir src \
  --host 127.0.0.1 --port 8000
```

In another terminal, check health, read the imported participant, and submit
the sample Q3 JSON as one same-visit prediction request:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/participants/D003
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @examples/asr_json/SYN_D003_V01_Q3.json
```

To submit all available Q1-Q3 records for one visit as a JSON array:

```bash
.venv/bin/python -c 'import json,pathlib; p=pathlib.Path("examples/asr_json"); print(json.dumps([json.loads(f.read_text()) for f in sorted(p.glob("SYN_D003_V01_Q*.json"))]))' \
  > /tmp/session.json
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @/tmp/session.json
```

The response contains a diagnosis class and uncalibrated class probabilities,
score estimates and empirical error intervals, included transcripts, missing
question IDs, and model-weighted terms by question. These terms are model
associations, not clinical facts. A single unlabeled request cannot produce
evaluation metrics or plots.

#### Use your own research data

Use only data permitted in your institution's approved environment, and
de-identify it first. This prototype's SQLite database is unencrypted and the
API has no authentication; do not import identifiable patient data into it.
Keep the CSV headers described above and ensure each row's `dir_name` uniquely
matches the prefix in its ASR JSON `audio_file` (for example
`DIRNAME_Q1.wav`). Import into a new database:

```bash
.venv/bin/python -m clinical_asr_api.import_data \
  --database data/research_deidentified/research.sqlite3 \
  --outcomes-csv /path/to/deidentified_outcomes.csv \
  --visits-json /path/to/deidentified_asr_json
```

Then evaluate and fit models using separate output locations:

```bash
.venv/bin/python -m clinical_asr_api.train \
  --database data/research_deidentified/research.sqlite3 \
  --output-dir data/research_deidentified/evaluation \
  --cv-folds 5 \
  --fit-final \
  --model-dir data/research_deidentified/models
```

Set `CLINICAL_ASR_DB` and `CLINICAL_ASR_MODEL_DIR` to those same paths when
starting the local API. Keep a genuinely untouched participant-level test
cohort aside if you need an unbiased final performance estimate; the
`--fit-final` models are refit on all eligible labeled data after evaluation.

#### Online/production status

This repository is **not ready to be exposed online or used in production**.
The local API has no authentication or authorization, the database is
unencrypted, and the models are text-only research baselines with no clinical
validation. Do not bind it to `0.0.0.0` or a public/shared network, and do not
use its outputs to make care decisions. A production deployment would first
require an approved privacy/security architecture (including access control,
transport and storage protections, audit/retention policies, and operational
monitoring), plus independent clinical and technical validation. The current
safe example is a loopback-only local demonstration.

The response contains a diagnosis class and uncalibrated class probabilities,
numeric score estimates with empirical error intervals, the question
transcripts used, missing/empty question IDs, and model-weighted terms per
question. Those terms are associations for researcher review, not causal
explanations or clinical facts. An unlabeled request cannot produce
accuracy/fit metrics; use the saved evaluation report and plots for those.

Response shape (values abbreviated):

```json
{
  "question_transcripts": {"Q1": "A person is beside a table.", "Q3": "paper, picture"},
  "questions_missing_or_empty": ["Q2", "Q4"],
  "predictions": {
    "diagnosis": {
      "predicted_class": "MCI",
      "class_probabilities": {"HC": 0.3, "MCI": 0.5, "dementia": 0.2},
      "probabilities_calibrated": false
    },
    "phq9_total": {
      "estimate": 3.4,
      "empirical_90pct_interval": [0.1, 6.7],
      "interval_is_formal_confidence_interval": false
    }
  }
}
```

The numbers above only illustrate the response format; they are not results
from real data.

### Llama, LangGraph, and RAG

They are **not currently integrated**. The score/class predictors are
scikit-learn models, not Llama outputs. Llama could later support optional,
human-reviewed transcript structuring; RAG could retrieve an approved codebook
or protocol with citations. Neither should generate outcome labels or replace
supervised evaluation. LangGraph is useful only if a real multi-step workflow
needs orchestration and audit logging. The actual integrations are pending the
model/runtime and trusted knowledge-source requirements.

The generated cohort is only a software demonstration. Its synthetic
class-dependent response lengths are deliberately artificial, so evaluation
metrics from it are not evidence of clinical performance.

Run tests with `pytest`.
