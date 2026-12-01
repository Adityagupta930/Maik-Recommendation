# Recobee Movie Intelligence Engine — Complete Running Guide

This guide walks you through every step to run the full project locally,
from environment setup to dashboard launch, tests, EDA, and AWS deployment.

---

## Prerequisites

Make sure these are installed on your machine before starting:

| Tool | Version | Download |
|------|---------|----------|
| Python | 3.10 or 3.11 | https://www.python.org/downloads/ |
| MongoDB Community | 6.x or 7.x | https://www.mongodb.com/try/download/community |
| Git | Any | https://git-scm.com/ |
| AWS CLI | 2.x (optional, for AWS steps) | https://aws.amazon.com/cli/ |

Check your Python version:
```bash
python --version
```

---

## Step 1 — Navigate to Project Folder

```bash
cd "E:\github_project\REcommeded for mayank\recobee-movie-intelligence"
```

---

## Step 2 — Create Virtual Environment

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

You will see `(venv)` at the start of your terminal prompt. This means it is active.

---

## Step 3 — Install All Dependencies

```bash
pip install -r requirements.txt
```

This installs: pandas, numpy, scikit-learn, xgboost, pymongo, streamlit, plotly,
matplotlib, seaborn, shap, groq, boto3, pytest, and more.

Takes 2-5 minutes depending on internet speed.

---

## Step 4 — Configure Environment Variables

Copy the example env file:

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Open `.env` in any text editor and fill in your keys:

```
TMDB_API_KEY=ee9f8a7a59d218b507ac0ab3061df694
YOUTUBE_API_KEY=your_youtube_key_here
MONGO_URI=mongodb://localhost:27017
GROQ_API_KEY=your_groq_key_here
BEDROCK_REGION=
```

### Key Details

**TMDB_API_KEY** — Required for data ingestion
- Already provided: `ee9f8a7a59d218b507ac0ab3061df694`
- Get your own free key at: https://www.themoviedb.org/settings/api

**YOUTUBE_API_KEY** — Optional (for trailer view/like enrichment)
- Free at: https://console.cloud.google.com → Enable "YouTube Data API v3" → Create credentials
- If left blank, pipeline runs fine — trailer_count is used as proxy instead

**MONGO_URI** — For MongoDB persistence
- Local MongoDB: `mongodb://localhost:27017` (default)
- MongoDB Atlas free tier: `mongodb+srv://<user>:<pass>@cluster.mongodb.net/`
- If MongoDB is not running, pipeline skips it gracefully — no crash

**GROQ_API_KEY** — For LLM buzz summaries
- Free at: https://console.groq.com → Create API Key
- If left blank, dashboard uses a deterministic mock summary — no crash

**BEDROCK_REGION** — For AWS Bedrock (production LLM)
- Leave blank unless you have AWS Bedrock access
- Mock fallback is used automatically when blank

---

## Step 5 — Start MongoDB (Local)

Open a separate terminal window and run:

```bash
mongod
```

Keep this terminal open while using the project.

If MongoDB is installed as a Windows service, it may already be running.
Check with:

```bash
mongo --eval "db.runCommand({ connectionStatus: 1 })"
```

If you see `"ok" : 1` it is running.

> Note: MongoDB is optional. If it is not running, the pipeline logs a warning
> and continues — all data is still saved to local files.

---

## Step 6 — Run the Full Pipeline

This is the main command that does everything:

```bash
python pipeline.py
```

### What it does (7 steps):

```
Step 1 — Fetch:      Calls TMDB API, fetches ~95 movies (popular + top rated)
Step 2 — Validate:   Checks required fields, removes duplicates, logs failures
Step 3 — MongoDB:    Saves raw records to movies_raw collection (upsert)
Step 4 — Transform:  Flattens TMDB dicts, extracts cast/director/genre
Step 5 — Features:   Engineers buzz_score, star_power, engagement_rate, etc.
Step 6 — MongoDB:    Saves processed records to movies_processed collection
Step 7 — ML Train:   Trains 4 models, saves buzz_model.pkl + model_metrics.json
```

### Expected output:

```
[INFO] Step 1: Fetching movies from TMDB...
[INFO] Fetched 95 movies
[INFO] Step 2: Validating 95 records...
[INFO] Validation: 95 valid, 0 invalid
[INFO] Step 3: Saving raw data to MongoDB...
[INFO] Step 4: Transforming records...
[INFO] Step 5: Engineering features...
[INFO] Feature engineering complete. Shape: (95, 29)
[INFO] Step 6: Saving processed data to MongoDB...
[INFO] Step 7: Training ML models...
[INFO] baseline_majority  AUC=0.5000
[INFO] logistic_regression  AUC=0.7500
[INFO] random_forest  AUC=0.8500
[INFO] xgboost  AUC=0.9091
[INFO] Best model: xgboost (AUC=0.9091)
[INFO] Pipeline complete!
```

### Pipeline flags (optional):

```bash
# Skip TMDB fetch — use existing data/raw/movies_raw.json
python pipeline.py --skip-fetch

# Skip ML training — only fetch + transform + features
python pipeline.py --skip-train

# Skip both fetch and train — only transform + features
python pipeline.py --skip-fetch --skip-train
```

### Output files created:

```
data/
  raw/
    movies_raw.json          <- Raw TMDB records (9 MB)
    watermark.json           <- Tracks processed movie IDs for incremental load
  processed/
    movies_processed.csv     <- Clean feature-engineered dataset (95 rows x 29 cols)
    buzz_model.pkl           <- Trained XGBoost model
    model_metrics.json       <- AUC scores, feature importance, CV results
```

---

## Step 7 — Generate EDA Charts and Insights

```bash
set PYTHONIOENCODING=utf-8 && python notebooks/eda.py
```

On macOS/Linux:
```bash
PYTHONIOENCODING=utf-8 python notebooks/eda.py
```

### What it generates:

```
data/processed/
  viz_buzz_distribution.png    <- Buzz score histogram + High/Low pie chart
  viz_genre_buzz.png           <- Average buzz score by genre (bar chart)
  viz_rating_votes_buzz.png    <- Rating vs buzz + Votes vs buzz scatter plots
  viz_monthly_buzz.png         <- Buzz by release month (holiday windows highlighted)
  viz_star_power_buzz.png      <- Star power vs buzz scatter
  viz_outliers.png             <- IQR outlier detection scatter plot
  viz_budget_buzz.png          <- Budget tier vs buzz bar chart
  eda_insights.txt             <- 7 written business insights (submission document)
```

---

## Step 8 — Generate Architecture Diagram

```bash
python architecture/generate_diagram.py
```

Output: `architecture/architecture_diagram.png`

This is the full AWS production architecture diagram showing all layers
from data sources through to cloud deployment.

---

## Step 9 — Run Tests

```bash
pytest tests/ -v
```

### Expected output:

```
tests/test_pipeline.py::test_validate_valid_record PASSED
tests/test_pipeline.py::test_validate_missing_movie_id PASSED
tests/test_pipeline.py::test_validate_missing_title PASSED
tests/test_pipeline.py::test_validate_duplicate_removal PASSED
tests/test_pipeline.py::test_engagement_rate_normal PASSED
tests/test_pipeline.py::test_engagement_rate_zero_views PASSED
...
20 passed in 2.34s
```

All 20+ tests should pass. If any fail, check that `data/processed/movies_processed.csv`
exists (run pipeline first).

---

## Step 10 — Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

Browser opens automatically at: **http://localhost:8501**

### Dashboard tabs:

| Tab | What it shows |
|-----|--------------|
| Buzz Leaderboard | Top-N movies ranked by buzz score with color-coded tiers |
| EDA and Insights | 4 interactive charts + 7 expandable business insights |
| Genre Analysis | Avg buzz by genre bar chart + holiday vs non-holiday comparison |
| Movie Detail | Select any movie — see all signals, radar chart, AI buzz summary |
| ML Model | Feature importance chart, model comparison table, leakage notes |

### Sidebar filters:
- Filter by Genre, Language, Release Month, Buzz Score range
- Click "Apply Filters" to update all tabs
- Click "Reset Filters" to go back to full dataset

### Generate AI Buzz Summary:
1. Go to "Movie Detail" tab
2. Select any movie from the dropdown
3. Click "Generate Summary"
4. If GROQ_API_KEY is set — real LLM summary from Llama 3.3 70B
5. If no key — deterministic mock summary (still grounded, no hallucination)

---

## Step 11 — AWS Deployment (Optional)

The S3 bucket and Lambda are already deployed and working.
Use these commands to interact with the live deployment.

### Prerequisites for AWS steps:
```bash
aws configure
# Enter your AWS Access Key, Secret Key, region: ap-southeast-2
```

### Test the live Lambda end-to-end:
```bash
set PYTHONIOENCODING=utf-8
python infrastructure/deploy_lambda.py --bucket recobee-data-mayank-2025 --test
```

This uploads `data/raw/movies_raw.json` to S3, waits 15 seconds for Lambda
to execute, then checks that `processed/movies_processed.csv` was written to S3.

### View CloudWatch logs:
```bash
set PYTHONIOENCODING=utf-8
python infrastructure/deploy_lambda.py --bucket recobee-data-mayank-2025 --logs
```

### Redeploy Lambda (if code changes):
```bash
set PYTHONIOENCODING=utf-8
python infrastructure/deploy_lambda.py --bucket recobee-data-mayank-2025 --skip-bucket --deploy
```

### Upload processed data and model to S3:
```bash
python deploy_to_aws.py
```

### Teardown all AWS resources (cleanup):
```bash
set PYTHONIOENCODING=utf-8
python infrastructure/deploy_lambda.py --bucket recobee-data-mayank-2025 --teardown
```

---

## Complete Run Order (Copy-Paste)

Run these commands in order for a full fresh run:

```bash
cd "E:\github_project\REcommeded for mayank\recobee-movie-intelligence"

# 1. Activate environment
venv\Scripts\activate

# 2. Run pipeline (fetch + transform + ML train)
python pipeline.py

# 3. Generate EDA charts and insights
set PYTHONIOENCODING=utf-8 && python notebooks/eda.py

# 4. Generate architecture diagram
python architecture/generate_diagram.py

# 5. Run tests
pytest tests/ -v

# 6. Launch dashboard
streamlit run dashboard/app.py
```

---

## Troubleshooting

### "ModuleNotFoundError" on any import
```bash
# Make sure venv is activated — you should see (venv) in terminal
venv\Scripts\activate
pip install -r requirements.txt
```

### "TMDB API key invalid" or 401 error
- Check `.env` file has `TMDB_API_KEY=ee9f8a7a59d218b507ac0ab3061df694`
- Make sure there are no spaces around the `=` sign
- Try on mobile hotspot if on college/office network (API may be blocked)

### "No processed data found" on dashboard
```bash
# Pipeline has not been run yet — run it first
python pipeline.py
```

### MongoDB connection error
- This is not a crash — pipeline continues without MongoDB
- To fix: start MongoDB with `mongod` in a separate terminal
- Or use Atlas: set `MONGO_URI=mongodb+srv://...` in `.env`

### Dashboard shows 0 movies after applying filters
- Click "Reset Filters" to clear all filters
- The "Apply Filters" button must be clicked after selecting filters

### XGBoost version warning
- Safe to ignore — pipeline has a try/except fallback for sklearn compatibility

### Windows encoding error on EDA or deploy scripts
```bash
set PYTHONIOENCODING=utf-8
python notebooks/eda.py
```

### AWS "Access Denied" on S3 or Lambda
- Run `aws configure` and enter valid credentials
- Make sure IAM user has S3FullAccess and LambdaFullAccess policies

---

## Project File Reference

```
recobee-movie-intelligence/
|
|-- pipeline.py                     ENTRY POINT — run this first
|-- deploy_to_aws.py                Upload data + model to S3
|-- RUNNING_GUIDE.md                This file
|-- README.md                       Full project documentation
|-- requirements.txt                Python dependencies
|-- .env.example                    Copy to .env and fill keys
|
|-- configs/
|   `-- config.yaml                 All tunable parameters (pages, thresholds, etc.)
|
|-- src/
|   |-- config.py                   Config loader + logger (used by all modules)
|   |-- ingestion/
|   |   |-- tmdb_fetcher.py         Fetches movies from TMDB API
|   |   |-- youtube_fetcher.py      Enriches with YouTube trailer stats
|   |   |-- validator.py            Validates + deduplicates records
|   |   `-- persistence.py          Saves/loads raw JSON and processed CSV
|   |-- transformation/
|   |   `-- cleaner.py              Flattens raw TMDB dicts to clean records
|   |-- features/
|   |   `-- engineer.py             All feature engineering logic
|   |-- models/
|   |   `-- buzz_classifier.py      ML training — 4 models + SHAP
|   |-- database/
|   |   `-- mongo_client.py         MongoDB upserts, queries, aggregations
|   `-- llm/
|       `-- buzz_summarizer.py      LLM buzz summary (Groq/Bedrock/mock)
|
|-- dashboard/
|   `-- app.py                      Streamlit dashboard (5 tabs)
|
|-- tests/
|   `-- test_pipeline.py            20+ unit tests
|
|-- notebooks/
|   `-- eda.py                      EDA script — generates 7 charts + insights
|
|-- architecture/
|   |-- generate_diagram.py         Generates architecture_diagram.png
|   |-- architecture_diagram.png    AWS architecture diagram (auto-generated)
|   |-- aws_design.md               Full AWS + GCP design document
|   `-- workflow_diagram.md         Mermaid flowchart (render at mermaid.live)
|
|-- infrastructure/
|   |-- lambda_function.py          Lambda handler (S3 trigger -> process -> S3)
|   `-- deploy_lambda.py            Deploy/test/teardown Lambda from CLI
|
`-- data/
    |-- raw/
    |   |-- movies_raw.json         Raw TMDB records (auto-generated by pipeline)
    |   `-- watermark.json          Incremental load tracker
    `-- processed/
        |-- movies_processed.csv    Feature-engineered dataset
        |-- buzz_model.pkl          Trained ML model
        |-- model_metrics.json      AUC scores + feature importance
        |-- eda_insights.txt        7 written business insights
        `-- viz_*.png               7 EDA charts
```

---

## API Keys — Where to Get Them

| Key | Where to Get | Cost | Required? |
|-----|-------------|------|-----------|
| TMDB_API_KEY | https://www.themoviedb.org/settings/api | Free | YES |
| YOUTUBE_API_KEY | https://console.cloud.google.com | Free (10k units/day) | No |
| GROQ_API_KEY | https://console.groq.com | Free | No (mock fallback) |
| AWS credentials | AWS Console -> IAM -> Users | Free tier | No (for local run) |

---

## Data Sources and Attribution

- **TMDB API** — https://www.themoviedb.org/documentation/api
  - License: Free for non-commercial use
  - Attribution: "This product uses the TMDB API but is not endorsed or certified by TMDB."
  - Rate limit: 40 requests per 10 seconds (pipeline sleeps 0.25s between calls)

- **YouTube Data API v3** — https://developers.google.com/youtube/v3
  - License: Google APIs Terms of Service
  - Quota: 10,000 units per day (free tier)
  - Used for: trailer view counts and like counts

---

*Last updated: December 2026*
