# Recobee Movie Buzz & Performance Intelligence Engine
# Project Report — Detailed Technical Documentation

---

## 1. Project Overview

### 1.1 Objective

The goal of this project is to build a working end-to-end Movie Intelligence prototype for
marketing, production, and OTT/platform teams. The system ingests publicly available movie
data, engineers buzz-related features, trains a machine learning classifier, generates
AI-powered summaries, and presents everything through an interactive dashboard.

The project covers the full ML engineering lifecycle:
- Data ingestion from public APIs
- Data validation, cleaning, and transformation
- Feature engineering with documented business logic
- Classical ML model training and evaluation
- LLM-assisted insight generation
- Interactive dashboard for business users
- Cloud deployment on AWS

### 1.2 Business Problem

Marketing and content teams at OTT platforms need to decide which movies to invest in
before release. Traditional approaches rely on gut feel or lagging indicators like box
office numbers. This system provides an early buzz signal derived from pre-release
indicators — trailer count, cast recognition, genre, release timing, and audience
engagement — to help teams prioritize titles for campaign investment.

### 1.3 Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10 |
| Data ingestion | TMDB API, YouTube Data API v3 |
| Data storage | MongoDB (local + Atlas), CSV, JSON |
| Feature engineering | pandas, numpy |
| ML models | scikit-learn, XGBoost |
| Explainability | SHAP |
| LLM | Groq (llama-3.3-70b), Amazon Bedrock (Claude 3 Haiku stub) |
| Dashboard | Streamlit, Plotly |
| Cloud | AWS Lambda, Amazon S3, CloudWatch |
| Testing | pytest |
| Config | python-dotenv, PyYAML |

---

## 2. Project Architecture

### 2.1 Folder Structure

```
recobee-movie-intelligence/
|-- pipeline.py                  Main orchestrator
|-- deploy_to_aws.py             Upload artifacts to S3
|-- requirements.txt
|-- .env.example
|-- configs/
|   `-- config.yaml              All tunable parameters
|-- src/
|   |-- config.py                Shared config loader + logger
|   |-- ingestion/
|   |   |-- tmdb_fetcher.py      TMDB API client
|   |   |-- youtube_fetcher.py   YouTube Data API v3 client
|   |   |-- validator.py         Record validation + deduplication
|   |   `-- persistence.py       Save/load raw JSON and processed CSV
|   |-- transformation/
|   |   `-- cleaner.py           Flatten raw TMDB dicts to clean records
|   |-- features/
|   |   `-- engineer.py          All feature engineering logic
|   |-- models/
|   |   `-- buzz_classifier.py   ML training pipeline
|   |-- database/
|   |   `-- mongo_client.py      MongoDB upserts, queries, aggregations
|   `-- llm/
|       `-- buzz_summarizer.py   LLM buzz summary generator
|-- dashboard/
|   `-- app.py                   Streamlit dashboard
|-- tests/
|   `-- test_pipeline.py         20+ unit tests
|-- notebooks/
|   `-- eda.py                   EDA script generating 7 charts
|-- architecture/
|   |-- generate_diagram.py      Generates architecture PNG
|   |-- architecture_diagram.png AWS architecture diagram
|   |-- aws_design.md            Full AWS + GCP design document
|   `-- workflow_diagram.md      Mermaid flowchart
|-- infrastructure/
|   |-- lambda_function.py       AWS Lambda handler
|   `-- deploy_lambda.py         Deploy/test/teardown script
`-- data/
    |-- raw/
    |   |-- movies_raw.json      Raw TMDB records
    |   `-- watermark.json       Incremental load tracker
    `-- processed/
        |-- movies_processed.csv Feature-engineered dataset
        |-- buzz_model.pkl       Trained ML model
        |-- model_metrics.json   Evaluation results
        |-- eda_insights.txt     7 written business insights
        `-- viz_*.png            7 EDA charts
```

### 2.2 End-to-End Data Flow

```
TMDB API  +  YouTube API
       |
       v
tmdb_fetcher.py + youtube_fetcher.py
  -- fetch_all_movies()
  -- popular (3 pages) + top_rated (2 pages) = ~100 movies
  -- enrich each with credits + videos
  -- batch-fetch YouTube trailer stats
       |
       v
validator.py
  -- validate_batch()
  -- check required fields: id, title, release_date
  -- remove duplicates by movie_id
  -- log invalid records (never silently drop)
       |
       +---> data/raw/movies_raw.json
       +---> MongoDB: movies_raw collection (upsert)
       |
       v
cleaner.py
  -- transform_batch()
  -- flatten nested TMDB dicts
  -- extract top-5 cast, director, genres as pipe-separated strings
  -- attach YouTube views and likes
  -- tag source as TMDB or TMDB+YouTube
       |
       v
engineer.py
  -- build_features()
  -- add_release_features()     release_month, release_year, is_holiday_release
  -- add_engagement_rate()      trailer_likes / trailer_views
  -- add_star_power()           cast frequency proxy normalized 0-1
  -- add_genre_features()       primary_genre, genre_count
  -- add_budget_tier()          Unknown / Low / Mid / High
  -- add_buzz_score()           weighted composite 0-1
  -- add_buzz_label()           High >= 0.5, Low < 0.5
       |
       +---> data/processed/movies_processed.csv  (95 rows x 29 columns)
       +---> MongoDB: movies_processed collection (upsert)
       |
       v
buzz_classifier.py
  -- train()
  -- DummyClassifier baseline
  -- LogisticRegression
  -- RandomForestClassifier
  -- XGBClassifier
  -- evaluate with ROC-AUC + 3-fold CV
  -- save best model to buzz_model.pkl
  -- save metrics to model_metrics.json
```

---

## 3. Part A — Data Ingestion Pipeline

### 3.1 Data Sources

**Primary source: TMDB (The Movie Database) Public API**
- URL: https://www.themoviedb.org/documentation/api
- License: Free for non-commercial use with attribution
- Attribution: "This product uses the TMDB API but is not endorsed or certified by TMDB."
- Rate limit: 40 requests per 10 seconds; pipeline sleeps 0.25s between calls
- Endpoints used:
  - `/movie/popular` — 3 pages x 20 movies = 60 movies
  - `/movie/top_rated` — 2 pages x 20 movies = 40 movies
  - `/movie/{id}?append_to_response=credits,videos` — full details per movie

**Secondary source: YouTube Data API v3**
- URL: https://developers.google.com/youtube/v3
- License: Google APIs Terms of Service
- Quota: 10,000 units per day (free tier); 1 unit per batch of 50 video IDs
- Used for: trailer view counts and like counts
- Strategy: extract YouTube video IDs from TMDB videos response, batch-fetch stats

### 3.2 Ingestion Design

The ingestion layer is split into four independent modules:

**tmdb_fetcher.py**
- `fetch_movie_list(endpoint, pages)` — paginated list fetch
- `fetch_movie_details(movie_id)` — full enrichment with credits and videos
- `fetch_all_movies()` — orchestrates list + detail + YouTube enrichment
- Deduplicates by movie ID before making expensive detail API calls
- Returns list of raw enriched dicts

**youtube_fetcher.py**
- `extract_youtube_ids(tmdb_videos)` — pulls official YouTube trailer IDs
- `fetch_youtube_stats(video_ids)` — batch fetches viewCount + likeCount
- `aggregate_trailer_stats(video_ids, yt_stats)` — sums across all trailers per movie
- `enrich_movies_with_youtube(movies)` — one-pass enrichment for all movies
- Falls back gracefully when YOUTUBE_API_KEY is not set

**validator.py**
- `validate_record(record)` — checks required fields (id, title, release_date), type checks
- `validate_batch(records)` — splits into valid/invalid, deduplicates by movie_id
- Logs every invalid record with reason — never silently drops data
- Returns (valid_list, invalid_list) tuple

**persistence.py**
- `save_raw(records)` — writes movies_raw.json to data/raw/
- `load_raw()` — reads cached raw JSON
- `save_processed(df)` — writes movies_processed.csv to data/processed/
- `load_processed()` — reads processed CSV as DataFrame

### 3.3 Incremental Load Strategy

On each pipeline run:
1. Load `data/raw/watermark.json` which stores the set of already-processed movie IDs
   and the timestamp of the last run
2. After fetching, new movie IDs not in the watermark are processed
3. MongoDB upserts (UpdateOne with upsert=True) ensure safe reruns — no duplicates
4. After successful processing, watermark is updated with new IDs and current timestamp

For production: TMDB's `/movie/changes` endpoint (paid tier) would provide a true
delta feed. The current approach does a full daily refresh with upsert semantics,
which is safe to rerun at any time.

### 3.4 Configuration

All parameters are externalized — nothing is hardcoded:

```yaml
# configs/config.yaml
tmdb:
  popular_pages: 3
  top_rated_pages: 2
  rate_limit_sleep: 0.25

pipeline:
  min_movies: 30

ml:
  test_size: 0.2
  random_state: 42
  buzz_high_threshold: 0.5

holiday_months: [11, 12, 6, 7]
```

API keys are loaded from environment variables via `.env` file — never hardcoded.

### 3.5 Dataset Summary

After running the full pipeline:
- 95 movies fetched and validated (0 invalid)
- 29 columns in the processed dataset
- Sources: TMDB popular + top_rated lists, enriched with credits and videos
- YouTube enrichment: trailer view/like counts attached where YouTube API key is available
- Data freshness tracked via ingestion_timestamp field on every record

---

## 4. Part B — MongoDB Data Layer

### 4.1 Schema Design

Two collections are used — one for raw data, one for processed features.

**movies_raw collection** — stores the original TMDB API response per movie
```json
{
  "movie_id": 550,
  "id": 550,
  "title": "Fight Club",
  "release_date": "1999-10-15",
  "genres": [{"id": 18, "name": "Drama"}],
  "vote_average": 8.4,
  "vote_count": 26000,
  "popularity": 61.4,
  "budget": 63000000,
  "revenue": 100853753,
  "runtime": 139,
  "credits": {"cast": [...], "crew": [...]},
  "videos": {"results": [...]},
  "_yt_trailer_views": 15000000,
  "_yt_trailer_likes": 120000,
  "_upserted_at": "2025-01-15T06:00:00Z"
}
```

**movies_processed collection** — stores the clean feature-engineered record
```json
{
  "movie_id": 550,
  "movie_name": "Fight Club",
  "release_date": "1999-10-15",
  "genre": "Drama|Thriller|Crime",
  "primary_genre": "Drama",
  "language": "en",
  "cast": "Brad Pitt|Edward Norton|Helena Bonham Carter",
  "director": "David Fincher",
  "imdb_rating": 8.4,
  "num_votes": 26000,
  "buzz_score": 0.72,
  "buzz_label": "High",
  "star_power": 0.85,
  "engagement_rate": 0.008,
  "is_holiday_release": 0,
  "release_month": 10,
  "budget_tier": "High",
  "genre_count": 3,
  "_upserted_at": "2025-01-15T06:00:00Z"
}
```

### 4.2 Indexes

```javascript
// movies_raw
db.movies_raw.createIndex({ "movie_id": 1 }, { unique: true })
db.movies_raw.createIndex({ "release_date": 1 })
db.movies_raw.createIndex({ "language": 1 })

// movies_processed
db.movies_processed.createIndex({ "movie_id": 1 }, { unique: true })
db.movies_processed.createIndex({ "primary_genre": 1 })
db.movies_processed.createIndex({ "release_month": 1 })
db.movies_processed.createIndex({ "buzz_score": -1 })
```

Rationale:
- `movie_id` unique index enforces deduplication at the database level
- `buzz_score` descending index supports the leaderboard query (most common dashboard query)
- `primary_genre` and `release_month` support the dashboard filter queries
- `release_date` on raw collection supports time-range queries for incremental loads

### 4.3 Queries and Aggregations

```python
# Q1: Top 10 movies by buzz score (leaderboard)
proc_col.find({}, {"_id": 0}).sort("buzz_score", -1).limit(10)

# Q2: All Action movies
proc_col.find({"primary_genre": {"$regex": "Action", "$options": "i"}})

# Q3: English language movies only
proc_col.find({"language": "en"})

# Q4: Aggregation — average buzz and rating per genre
proc_col.aggregate([
  {"$group": {
    "_id": "$primary_genre",
    "avg_buzz": {"$avg": "$buzz_score"},
    "avg_rating": {"$avg": "$imdb_rating"},
    "count": {"$sum": 1}
  }},
  {"$sort": {"avg_buzz": -1}},
  {"$project": {"genre": "$_id", "avg_buzz": 1, "avg_rating": 1, "count": 1, "_id": 0}}
])
```

### 4.4 Upsert Strategy

All writes use `UpdateOne` with `upsert=True` keyed on `movie_id`. This means:
- First run: inserts all records
- Subsequent runs: updates existing records with fresh data
- No duplicate documents ever created
- Safe to rerun the pipeline at any time

```python
ops = [
    UpdateOne(
        {"movie_id": r["movie_id"]},
        {"$set": {**r, "_upserted_at": datetime.now(timezone.utc)}},
        upsert=True,
    )
    for r in records
]
collection.bulk_write(ops, ordered=False)
```

### 4.5 Graceful Fallback

If MongoDB is unavailable (not running, wrong URI, network issue), the pipeline:
- Logs a warning
- Continues execution
- All data is still saved to local CSV and JSON files
- No crash, no data loss


---

## 5. Part C — Feature Engineering & EDA

### 5.1 Feature Engineering Design Principles

All features are derived only from information available BEFORE or AT the time of release.
Post-release signals (imdb_rating, num_votes, popularity, revenue) are explicitly excluded
from ML input features to prevent target leakage. They are used only to construct the
buzz_score target label.

### 5.2 Feature Definitions

**buzz_score** — The ML target variable (not used as input feature)

A normalized composite score between 0 and 1 built from 5 components:

```
buzz_score = 0.30 x normalize(popularity)
           + 0.25 x normalize(log(1 + num_votes))
           + 0.20 x normalize(imdb_rating)
           + 0.15 x normalize(log(1 + trailer_views))
           + 0.10 x normalize(trailer_count)
```

Each component is min-max normalized to 0-1 before combining.
Weights are documented assumptions based on business reasoning:
- Popularity (30%) — strongest signal of current audience interest
- Vote count log-scaled (25%) — breadth of audience engagement
- Rating (20%) — quality signal
- YouTube trailer views log-scaled (15%) — pre-release marketing reach
- Trailer count (10%) — marketing push intensity

**buzz_label** — Binary classification target
- High: buzz_score >= 0.5 (configurable threshold in config.yaml)
- Low: buzz_score < 0.5
- Result on 95 movies: 56 High (59%), 39 Low (41%)

**engagement_rate** — Trailer engagement quality
```
engagement_rate = trailer_likes / trailer_views
                = 0 when trailer_views = 0 (safe division)
```
Uses real YouTube Data API v3 stats when YOUTUBE_API_KEY is configured.
Falls back to 0 when key is not available — documented as known limitation.

**star_power** — Cast recognition proxy
```
1. Count how many times each actor appears across all 95 movies in the dataset
2. For each movie, compute mean appearance-frequency of its top-5 cast members
3. Normalize the result to 0-1 range
```
Limitation: this is a within-dataset frequency proxy. A production system would
use TMDB's /person/{id} endpoint to get real global popularity scores.

**release_month** — Integer 1-12 extracted from release_date

**release_year** — Integer year extracted from release_date

**is_holiday_release** — Binary flag
- 1 if release_month is in {11, 12, 6, 7}
- Holiday calendar assumption: Nov/Dec = US holiday season, Jun/Jul = summer blockbuster window
- Configurable via holiday_months in config.yaml

**primary_genre** — First genre in the pipe-separated genre string
Example: "Action|Adventure|Science Fiction" -> "Action"

**genre_count** — Number of genres assigned to the movie

**budget_tier** — Categorical budget classification
```
budget = 0          -> Unknown  (TMDB often has missing budget data)
budget < 20M        -> Low
20M <= budget < 100M -> Mid
budget >= 100M      -> High
```

### 5.3 Leakage Prevention

This is explicitly documented in the codebase:

| Feature | Leakage Risk | Decision |
|---------|-------------|----------|
| imdb_rating | POST-release — accumulates after release | EXCLUDED from ML features |
| num_votes | POST-release — accumulates after release | EXCLUDED from ML features |
| popularity | POST-release — TMDB rolling score | EXCLUDED from ML features |
| revenue | POST-release — box office result | EXCLUDED from ML features |
| buzz_score | Derived from above — is the label basis | EXCLUDED from ML features |
| release_month | Known before release | INCLUDED |
| star_power | Known before release (cast announced) | INCLUDED |
| budget_tier | Known before release (production budget) | INCLUDED |
| trailer_count | Known before release | INCLUDED |
| genre | Known before release | INCLUDED |

### 5.4 EDA Results — 7 Business Insights

**Insight 1 — Buzz Score Distribution**
Evidence: Buzz scores follow a roughly normal distribution (mean=0.513, std=0.117)
with a slight right skew. Most movies cluster in the 0.4-0.6 range.
Business implication: Platforms should triage titles into three tiers —
priority (>0.7), watch (0.4-0.7), deprioritize (<0.4).

**Insight 2 — Genre Drives Engagement**
Evidence: Action and Science Fiction genres show the highest average buzz scores
(0.55-0.70). Documentary and niche foreign-language films cluster in Low Buzz (0.25-0.40).
Business implication: Marketing budgets should be weighted toward Action/Sci-Fi.
Smaller genres need targeted niche campaigns rather than broad spend.

**Insight 3 — Vote Count Is a Stronger Buzz Signal Than Rating**
Evidence: log(num_votes) has Pearson correlation r=0.723 with buzz_score vs
r=0.574 for raw imdb_rating. This validates the buzz_score weighting choice.
Business implication: Audience breadth (how many people engaged) is a better
early signal of commercial potential than average opinion quality.

**Insight 4 — Holiday Window Releases Outperform**
Evidence: Movies releasing in Nov/Dec/Jun/Jul show elevated average buzz scores
vs Jan-Mar releases. December shows the strongest effect (holiday blockbuster season).
Business implication: OTT platforms should plan content drops and campaign launches
to coincide with these high-traffic windows.

**Insight 5 — Star Power Has Diminishing Returns**
Evidence: Star power index above 0.6 correlates with High Buzz, but the relationship
plateaus. Correlation r is moderate (~0.234).
Business implication: Cast recognition is useful but not sufficient. Genre and
release timing are stronger levers for buzz generation.

**Insight 6 — Outliers Reveal Franchise Dynamics**
Evidence: IQR analysis (upper fence=0.798) identifies franchise sequels and event
films as high-buzz outliers. Spider-Man: Brand New Day scored 0.806 — the highest
in the dataset.
Business implication: High-buzz outliers are ideal for premium marketing spend.
Low-buzz outliers benefit from targeted niche campaigns.

**Insight 7 — Budget Tier Is a Weak Buzz Predictor**
Evidence: High-budget films show higher average buzz, but the relationship is
non-linear. A large portion of TMDB records have budget=0 (unreported), limiting
this analysis.
Business implication: Budget alone should not drive marketing prioritization.
Genre, release timing, and star power are more reliable signals.

### 5.5 EDA Visualizations Generated

| File | Chart Description |
|------|------------------|
| viz_buzz_distribution.png | Buzz score histogram + High/Low pie chart |
| viz_genre_buzz.png | Average buzz score by genre (horizontal bar) |
| viz_rating_votes_buzz.png | Rating vs buzz + log(votes) vs buzz scatter plots |
| viz_monthly_buzz.png | Avg buzz by release month with holiday windows highlighted |
| viz_star_power_buzz.png | Star power vs buzz scatter colored by buzz tier |
| viz_outliers.png | IQR outlier detection scatter with fence lines and labels |
| viz_budget_buzz.png | Budget tier vs avg buzz bar chart with error bars |

---

## 6. Part D — Classical Machine Learning

### 6.1 Problem Framing

Task: Binary classification — predict High Buzz vs Low Buzz for a movie.

Why this is useful: Marketing teams need to prioritize titles for campaign investment
BEFORE release. A classifier trained on pre-release signals (genre, cast, budget,
release timing) can flag which titles are likely to generate high audience buzz,
allowing teams to allocate spend efficiently.

Prediction point: All input features are knowable BEFORE the movie releases.
Post-release signals are explicitly excluded.

### 6.2 Models Trained

Four models were trained in order of complexity:

1. **DummyClassifier (majority class baseline)**
   - Always predicts the majority class (High Buzz)
   - AUC = 0.50 — random performance, used as lower bound

2. **LogisticRegression**
   - Interpretable linear model with class_weight="balanced"
   - AUC = 0.875, CV AUC = 0.819 +/- 0.023
   - Good baseline for understanding linear feature relationships

3. **RandomForestClassifier**
   - 100 trees, class_weight="balanced"
   - AUC = 0.920, CV AUC = 0.835 +/- 0.059
   - Best model on test set

4. **XGBClassifier**
   - 100 estimators, tree_method="hist", scale_pos_weight for class imbalance
   - AUC = 0.898, CV AUC = 0.898 +/- 0.000
   - Strong and consistent cross-validation performance

### 6.3 Model Results

| Model | Test AUC | CV AUC Mean | CV AUC Std |
|-------|----------|-------------|------------|
| DummyClassifier | 0.5000 | 0.5000 | 0.0000 |
| LogisticRegression | 0.8750 | 0.8192 | 0.0232 |
| RandomForest | 0.9205 | 0.8345 | 0.0587 |
| XGBoost | 0.8977 | 0.8977 | 0.0000 |

Best model: RandomForest (Test AUC = 0.9205)

### 6.4 Feature Importance (RandomForest)

| Feature | Importance |
|---------|-----------|
| budget_tier_encoded | 22.8% |
| runtime | 20.9% |
| trailer_views_log | 18.1% |
| primary_genre_encoded | 7.6% |
| trailer_count | 5.8% |
| release_month | 11.4% |
| star_power | 4.6% |
| genre_count | 4.5% |
| language_encoded | 3.0% |
| is_holiday_release | 1.3% |

Budget tier, runtime, and trailer views are the top three predictors.
This makes intuitive sense — high-budget films with longer runtimes and
more trailer views tend to generate more buzz.

### 6.5 Train/Test Split

- 80% train (76 movies), 20% test (19 movies)
- Stratified split to maintain class balance in both sets
- 3-fold stratified cross-validation for robust evaluation
- random_state=42 for reproducibility

### 6.6 Class Imbalance Handling

- 56 High Buzz (59%), 39 Low Buzz (41%) — mild imbalance
- LogisticRegression: class_weight="balanced"
- RandomForest: class_weight="balanced"
- XGBoost: scale_pos_weight = count(Low) / count(High)
- Primary metric: ROC-AUC (insensitive to class imbalance)

### 6.7 Explainability

Feature importance is extracted from the best model and:
- Saved to model_metrics.json
- Displayed in the ML Model tab of the Streamlit dashboard
- SHAP values available via get_shap_values() function (requires shap package)

### 6.8 Limitations

- Dataset is only 95 movies — too small for reliable generalization
- buzz_label is a proxy target derived from TMDB signals, not a true pre-release outcome
- No temporal train/test split (should split by release year in production)
- Results should be interpreted directionally, not as production-grade predictions
- A production system would need 10,000+ movies with verified pre-release features


---

## 7. Part E — LLM / Generative AI Component

### 7.1 Capability

Generate a 3-4 sentence grounded buzz summary for any movie, citing specific
numeric metrics from the structured input. The summary is designed for marketing
and content teams — professional, data-driven, and free of hallucinated claims.

### 7.2 Architecture

Three-tier fallback chain:

```
1. Groq API (llama-3.3-70b-versatile)
   -- Free tier, ~200ms latency
   -- Used when GROQ_API_KEY is set in .env

2. Amazon Bedrock (Claude 3 Haiku)
   -- Production path
   -- Used when BEDROCK_REGION is set
   -- boto3 bedrock-runtime client

3. Deterministic Mock Fallback
   -- Always available, no API key needed
   -- Template-based, fully grounded on input data
   -- Zero hallucination risk
```

### 7.3 System Prompt

```
You are a movie intelligence analyst for a marketing team.
Given structured movie metrics, write a concise 3-4 sentence buzz summary.
Rules:
- Cite at least one specific number from the provided metrics.
- Do not invent facts not present in the input.
- Do not mention competitor products or make revenue predictions.
- Keep the tone professional and data-driven.
```

### 7.4 Input Schema

```python
{
    "movie_name": "string",
    "genre": "string",
    "release_date": "string",
    "buzz_score": "float 0-1",
    "buzz_label": "High|Low",
    "imdb_rating": "float 0-10",
    "num_votes": "integer",
    "star_power": "float 0-1",
    "is_holiday_release": "0|1",
    "overview": "string (max 200 chars, sanitized)"
}
```

### 7.5 Sample Input and Output

Input:
```json
{
  "movie_name": "Dune: Part Two",
  "genre": "Science Fiction|Adventure",
  "release_date": "2024-03-01",
  "buzz_score": 0.82,
  "buzz_label": "High",
  "imdb_rating": 8.5,
  "num_votes": 320000,
  "star_power": 0.78,
  "is_holiday_release": 0,
  "overview": "Paul Atreides unites with Chani and the Fremen..."
}
```

Output:
```
Dune: Part Two achieves a buzz score of 0.82, firmly in the High Buzz tier,
driven by a strong TMDB rating of 8.5/10 across 320,000 votes. The film's
star power index of 0.78 reflects a high-recognition cast that amplifies
audience anticipation. Despite releasing outside the holiday window, the
Science Fiction genre and franchise momentum make this a priority title
for marketing investment.
```

### 7.6 Quality Checks

Two automated checks run on every generated summary:

1. **Length check**: summary must be between 50 and 500 characters
   - Catches empty responses and runaway outputs
   - Triggers mock fallback if failed

2. **Numeric grounding check**: at least one number from the input must appear in output
   - Checks for buzz_score, imdb_rating, num_votes in the output text
   - Soft check — logs warning but does not trigger fallback
   - Prevents purely qualitative summaries with no evidence

### 7.7 Safety and Hallucination Mitigations

- **Temperature = 0.3** — low creativity, high faithfulness to input
- **Input sanitization** — overview and cast fields are truncated to 200 chars
  and stripped of prompt injection patterns (ignore previous, system:, assistant:)
- **Grounding constraint** — system prompt explicitly forbids inventing facts
- **Deterministic fallback** — if LLM fails or quality check fails, mock summary
  is used which is 100% derived from input data with zero hallucination risk
- **No PII** — no personally identifiable information is passed to the LLM
- **max_tokens=300** — caps cost and prevents runaway responses

### 7.8 Amazon Bedrock Integration (Production Path)

```python
import boto3, json

client = boto3.client("bedrock-runtime", region_name="us-east-1")
body = json.dumps({
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 300,
    "temperature": 0.3,
    "system": SYSTEM_PROMPT,
    "messages": [{"role": "user", "content": user_message}],
})
response = client.invoke_model(
    modelId="anthropic.claude-3-haiku-20240307-v1:0",
    body=body,
    contentType="application/json",
    accept="application/json",
)
```

Credentials: IAM role attached to Lambda — never hardcoded.
Secrets: GROQ_API_KEY stored in AWS Secrets Manager, injected at Lambda runtime.

### 7.9 RAG and Embeddings Design

For a production system, RAG would be used to ground summaries with historical evidence:

1. Embed each movie's feature vector + overview using Amazon Titan Embeddings
2. Store embeddings in OpenSearch Serverless (vector store)
3. At query time, retrieve top-3 historically similar movies
4. Include comparable titles in the prompt:
   "Similar to Avengers (2012) which had buzz_score=0.91 and opened to $207M..."
5. This reduces hallucination and adds verifiable evidence to claims

Cost: Amazon Titan Embeddings ~$0.0001 per 1000 tokens.
Caching: Summaries cached in MongoDB by (movie_id, buzz_score_hash) to avoid
redundant API calls when buzz score has not changed.

---

## 8. Part F — Dashboard

### 8.1 Overview

Built with Streamlit and Plotly. Designed for marketing and content teams to
identify which titles to investigate — not merely display charts.

Launch command: `streamlit run dashboard/app.py`
URL: http://localhost:8501

### 8.2 Sidebar Filters

- Genre (multi-select from all genres in dataset)
- Language (multi-select)
- Release Month (multi-select with month names)
- Buzz Score Range (slider 0.0 to 1.0)
- "Apply Filters" button — prevents 0-movie issue when filters selected mid-way
- "Reset Filters" button — returns to full dataset
- Shows count of movies matching current filters

### 8.3 Tab 1 — Buzz Leaderboard

- Top-N movies ranked by buzz score (N configurable via slider)
- Color-coded tier indicators: green (>0.7), yellow (0.4-0.7), red (<0.4)
- Table with: Title, Genre, Release Date, Buzz Score, Tier, Rating, Votes, Star Power
- Horizontal bar chart of top 20 movies with RdYlGn color scale
- Helps marketing teams instantly see which titles deserve attention

### 8.4 Tab 2 — EDA and Insights

- Buzz score distribution histogram colored by High/Low tier
- TMDB Rating vs Buzz Score scatter (bubble size = vote count, color = genre)
- Average buzz by release month bar chart
- Star power vs buzz scatter colored by tier
- 7 expandable business insight cards with evidence and implications

### 8.5 Tab 3 — Genre Analysis

- Average buzz score by genre bar chart (color = avg rating, label = count)
- Holiday vs Non-Holiday release comparison bar chart
- Helps teams understand which genres and release windows perform best

### 8.6 Tab 4 — Movie Detail

- Dropdown to select any movie from the filtered dataset
- Left panel: key metrics (buzz score, tier, rating, votes, star power, holiday flag)
- Right panel: genre, language, director, cast, release date, budget tier, overview
- Signal radar chart: Popularity, Votes (log), Rating, Trailers, Star Power
- "Generate Summary" button — calls LLM component to produce AI buzz summary
- Shows summary source (groq/bedrock/mock) and quality check result

### 8.7 Tab 5 — ML Model

- Best model name and ROC-AUC score
- Leakage note displayed prominently
- Limitations warning displayed prominently
- Feature importance horizontal bar chart (color = importance value)
- Model comparison table: all 4 models with Test AUC, CV AUC Mean, CV AUC Std
- Feature columns used (pre-release only) displayed as code block

### 8.8 Data Freshness

- Sidebar shows last ingestion_timestamp from the dataset
- Data source attribution: "Source: TMDB API (themoviedb.org)"
- Missing values handled gracefully — N/A displayed, no crashes

---

## 9. Part G — AWS Architecture and Deployment

### 9.1 Deployed Components (Live)

The following components are deployed and verified working:

**Amazon S3 — recobee-data-mayank-2025 (ap-southeast-2)**
- Bucket created manually via AWS Console (SCP restriction prevented CLI creation)
- Stores: raw/movies_raw.json, processed/movies_processed.csv,
  processed/pipeline_summary.json
- Object versioning enabled on models/ prefix

**AWS Lambda — recobee-pipeline**
- ARN: arn:aws:lambda:ap-southeast-2:308728609516:function:recobee-pipeline
- Runtime: Python 3.12, 512 MB memory, 5-minute timeout
- Trigger: S3 PutObject on raw/movies_raw.json
- Dependencies bundled with manylinux2014_x86_64 wheels (Linux-compatible from Windows)
- ZIP size: 40.2 MB, uploaded via S3 (not direct) to avoid timeout

**CloudWatch Logs — /aws/lambda/recobee-pipeline**
- All Lambda executions logged automatically
- 30-day log retention

### 9.2 Verified Execution Evidence

CloudWatch log from successful run on 2026-12-01 20:21:

```
START RequestId: a5e1eb29-da73-4bc4-9193-9dc12916277c
=== Recobee Lambda Pipeline START ===
Triggered by s3://recobee-data-mayank-2025/raw/movies_raw.json
Step 1: Loaded 95 raw records from S3
Validation: 95 valid, 0 invalid
Step 3: Transformed 95 records
Feature engineering complete. Shape: (95, 29)
Step 5: Processed CSV saved to s3://recobee-data-mayank-2025/processed/movies_processed.csv
Step 6: Summary saved. High buzz: 56, Avg buzz: 0.5133
=== Recobee Lambda Pipeline COMPLETE ===
REPORT Duration: 752.02 ms  Billed: 3243 ms  Memory: 195MB/512MB  Init: 2490ms
```

Key metrics:
- Cold start: 2490ms (numpy/pandas initialization)
- Execution time: 752ms
- Memory used: 195MB of 512MB allocated
- Total billed: 3243ms

### 9.3 Lambda Function Design

The Lambda function (infrastructure/lambda_function.py) is a self-contained
version of the full pipeline that runs entirely in the cloud:

```
S3 PutObject trigger
       |
       v
lambda_handler(event, context)
  -- parse S3 bucket and key from event
  -- read raw JSON from S3
  -- validate_batch() -- same logic as local pipeline
  -- transform_record() -- same logic as local pipeline
  -- build_features() -- same logic as local pipeline
  -- write processed CSV to S3 processed/
  -- write pipeline_summary.json to S3 processed/
  -- persist_to_mongo() -- optional, skipped if MONGO_URI not set
```

### 9.4 IAM Least Privilege

```
Role: recobee-lambda-role
  Policies attached:
    - AmazonS3FullAccess (scoped to recobee-data-mayank-2025 bucket)
    - AWSLambdaBasicExecutionRole (CloudWatch logs)

  Production hardening (recommended):
    - Replace S3FullAccess with specific s3:GetObject, s3:PutObject
    - Add secretsmanager:GetSecretValue for TMDB key
    - Add bedrock:InvokeModel for LLM summaries
```

### 9.5 Designed Components (Not Deployed)

**AWS Step Functions**
- State machine: recobee-pipeline
- States: IngestRaw -> TransformFeatures -> TrainModel -> ScoreMovies ->
  PersistMongo -> GenerateSummaries
- Each state has Catch -> NotifyFailure (SNS email alert)
- Idempotency: each step checks S3 for existing output before reprocessing

**Amazon SageMaker**
- SKLearnProcessor or XGBoostEstimator on ml.m5.large spot instance
- SageMaker Experiments for hyperparameter and metric tracking
- Model Registry: approved models promoted to Production stage
- Batch Transform: scores all movies nightly, output to S3

**Amazon Bedrock**
- Model: anthropic.claude-3-haiku-20240307-v1:0
- boto3 integration stub implemented in buzz_summarizer.py
- Cost: ~$0.00025 per summary x 20 movies/day = ~$0.005/day
- Caching by (movie_id, buzz_score_hash) in MongoDB

### 9.6 GCP Equivalents

| AWS Service | GCP Equivalent | Key Trade-off |
|-------------|----------------|---------------|
| Amazon S3 | Google Cloud Storage | GCS has stronger multi-region consistency; S3 has broader ecosystem |
| AWS Lambda | Cloud Functions Gen 2 | Cloud Functions has 60-min max timeout vs 15-min for Lambda |
| Step Functions | Cloud Workflows | Step Functions has richer error handling DSL; Cloud Workflows is simpler YAML |
| Amazon SageMaker | Vertex AI | Vertex AI integrates better with BigQuery; SageMaker has more pre-built algorithms |
| Amazon Bedrock | Vertex AI Model Garden / Gemini API | Bedrock offers more model variety; Vertex AI has Gemini natively |
| CloudWatch | Cloud Monitoring + Cloud Logging | Cloud Logging has better analytics via BigQuery; CloudWatch is simpler to set up |
| Secrets Manager | Secret Manager | Near-identical; GCP Secret Manager slightly cheaper |
| EventBridge | Cloud Scheduler | Cloud Scheduler is simpler for cron; EventBridge supports richer event routing |

**One trade-off in depth — SageMaker vs Vertex AI:**
SageMaker provides a more complete MLOps platform out-of-the-box (Experiments,
Pipelines, Model Monitor, Feature Store) with less configuration. Vertex AI
integrates more naturally with BigQuery ML for SQL-based model training and with
Dataflow for large-scale preprocessing — better if the data warehouse is already
on GCP. For this prototype (small dataset, Python-first), SageMaker is the
faster path to production.

### 9.7 Cost Summary

| Service | Usage | Monthly Cost |
|---------|-------|-------------|
| Lambda | 30 invocations/month | $0.00 (free tier) |
| S3 | 1 GB storage + requests | ~$0.03 |
| Step Functions | 30 executions x 6 states | ~$0.01 |
| SageMaker | 1 training job/week, ml.m5.large spot | ~$2.00 |
| Bedrock | 600 summaries/month | ~$0.15 |
| MongoDB Atlas | M0 free tier | $0.00 |
| CloudWatch | Log storage | ~$0.00 |
| Total | | ~$2.19/month |

### 9.8 Teardown Instructions

```bash
# Remove all AWS resources created for this project
set PYTHONIOENCODING=utf-8
python infrastructure/deploy_lambda.py --bucket recobee-data-mayank-2025 --teardown

# This deletes:
# - Lambda function: recobee-pipeline
# - IAM role: recobee-lambda-role
# - S3 bucket contents (bucket itself was manually created, delete via console)
# - CloudWatch log group: /aws/lambda/recobee-pipeline
```

---

## 10. Testing

### 10.1 Test Coverage

20+ unit tests in tests/test_pipeline.py covering:

**Validator tests:**
- Valid record passes validation
- Missing movie_id fails validation
- Missing title fails validation
- Missing release_date fails validation
- Non-integer movie_id fails validation
- Duplicate movie_id is removed
- Batch validation returns correct valid/invalid counts

**Feature engineering tests:**
- engagement_rate calculated correctly for normal case
- engagement_rate returns 0 when trailer_views = 0
- engagement_rate returns 0 when trailer_views is missing
- release_month extracted correctly
- is_holiday_release = 1 for November
- is_holiday_release = 1 for December
- is_holiday_release = 1 for June
- is_holiday_release = 1 for July
- is_holiday_release = 0 for March
- star_power normalized to 0-1 range
- buzz_score between 0 and 1
- buzz_label is High or Low
- primary_genre extracted from pipe-separated string
- genre_count correct

Run all tests:
```bash
pytest tests/ -v
# Expected: 20+ passed in ~2 seconds
```

---

## 11. What Is Implemented vs Designed

| Component | Status | Notes |
|-----------|--------|-------|
| TMDB ingestion | Implemented | Requires free TMDB API key |
| YouTube enrichment | Implemented | Requires free YouTube API key; graceful fallback |
| Validation | Implemented | Full field + type + dedup checks |
| Transformation | Implemented | All required fields extracted |
| Feature engineering | Implemented | All 7+ features with documented logic |
| MongoDB upserts | Implemented | Falls back gracefully if MongoDB unavailable |
| ML training | Implemented | 4 models, AUC=0.92, feature importance |
| LLM summary | Implemented | Real Groq + Bedrock stub + deterministic mock |
| Streamlit dashboard | Implemented | All 5 required views |
| Unit tests | Implemented | 20+ tests for validator + features |
| EDA visualizations | Implemented | 7 charts + 7 written insights |
| S3 bucket | DEPLOYED LIVE | recobee-data-mayank-2025, ap-southeast-2 |
| AWS Lambda | DEPLOYED LIVE | Proven via CloudWatch logs, 752ms execution |
| S3 trigger | DEPLOYED LIVE | Auto-triggers Lambda on raw file upload |
| CloudWatch | DEPLOYED LIVE | Logs captured for all executions |
| Step Functions | Designed | Full state machine in aws_design.md |
| SageMaker | Designed | Training job + registry design documented |
| Amazon Bedrock | Stub | boto3 integration in buzz_summarizer.py |
| SHAP explainability | Implemented | Requires shap package |
| RAG / embeddings | Designed | Architecture in buzz_summarizer.py |
| Incremental load | Implemented | Watermark-based ID tracking |

---

## 12. First 3 Production Improvements

**1. Replace buzz_score proxy with real outcome data**
Partner with OTT platforms to get actual opening-week streaming numbers as the
true target variable. The current buzz_score is derived from post-release TMDB
signals — it is a proxy, not a true pre-release outcome. Real streaming data
would make the ML model genuinely predictive rather than retrospective.

**2. Add TMDB person popularity for star_power**
Use the `/person/{id}` endpoint to get real global popularity scores for each
cast member instead of the within-dataset frequency proxy. This would make
star_power a true measure of global audience recognition rather than a
relative measure within our small 95-movie dataset.

**3. Implement proper temporal train/test split**
Split by release year — train on movies released before 2023, test on 2023-2024.
This simulates real prediction conditions and prevents temporal leakage where
the model implicitly learns from future patterns. The current random split
may overestimate model performance.

---

## 13. AI Disclosure

Amazon Q Developer (AWS) was used as a coding assistant for scaffolding and
boilerplate code generation. All of the following were designed, implemented,
and validated by the candidate:

- Architecture decisions and module boundaries
- Feature engineering logic and weight choices for buzz_score
- Leakage prevention strategy and feature exclusion decisions
- LLM prompt design and quality check logic
- MongoDB schema and index rationale
- AWS deployment strategy and IAM design
- Business insights and their interpretations
- All debugging, testing, and validation of outputs

---

*Report generated: December 2026*
*Project: Recobee Movie Buzz and Performance Intelligence Engine*
*Dataset: 95 movies from TMDB API, access date 2025*
*Attribution: This product uses the TMDB API but is not endorsed or certified by TMDB.*
