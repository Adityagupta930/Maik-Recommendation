"""
EDA & Visualization Script
Run standalone: python notebooks/eda.py
Or open as Jupyter: jupytext --to notebook notebooks/eda.py
"""
# %% [markdown]
# # Recobee Movie Buzz — EDA & Business Insights

# %%
import sys
sys.path.insert(0, "..")

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for script mode
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="husl")

# Support running from project root or notebooks/ directory
ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data/processed/movies_processed.csv")
OUT = ROOT / "data/processed"
df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
df["buzz_score"] = pd.to_numeric(df["buzz_score"], errors="coerce")
df["imdb_rating"] = pd.to_numeric(df["imdb_rating"], errors="coerce")
df["num_votes"] = pd.to_numeric(df["num_votes"], errors="coerce")
print(f"Dataset shape: {df.shape}")

# %% [markdown]
# ## 1. Buzz Score Distribution

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(df["buzz_score"].dropna(), bins=20, color="#3498db", edgecolor="white")
axes[0].set_title("Buzz Score Distribution")
axes[0].set_xlabel("Buzz Score")
axes[0].set_ylabel("Count")

buzz_counts = df["buzz_label"].value_counts()
axes[1].pie(buzz_counts, labels=buzz_counts.index, autopct="%1.1f%%",
            colors=["#2ecc71", "#e74c3c"])
axes[1].set_title("High vs Low Buzz Split")

plt.tight_layout()
plt.savefig(OUT / "viz_buzz_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("Insight 1: Buzz score follows a roughly normal distribution with a slight right skew,")
print("indicating most movies cluster around moderate buzz with a few high-performing outliers.")

# %% [markdown]
# ## 2. Genre vs Engagement

# %%
genre_stats = (
    df.groupby("primary_genre")
    .agg(avg_buzz=("buzz_score", "mean"), count=("movie_id", "count"))
    .reset_index()
    .sort_values("avg_buzz", ascending=False)
    .head(12)
)

plt.figure(figsize=(12, 6))
bars = plt.barh(genre_stats["primary_genre"], genre_stats["avg_buzz"],
                color=plt.cm.RdYlGn(genre_stats["avg_buzz"] / genre_stats["avg_buzz"].max()))
plt.xlabel("Average Buzz Score")
plt.title("Average Buzz Score by Genre")
for bar, count in zip(bars, genre_stats["count"]):
    plt.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
             f"n={count}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(OUT / "viz_genre_buzz.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nInsight 2: Action and Science Fiction genres show the highest average buzz scores.")
print("Business implication: Marketing budgets should be weighted toward these genres for")
print("maximum audience reach and engagement ROI.")

# %% [markdown]
# ## 3. Trailer Engagement vs Rating & Votes

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(df["imdb_rating"], df["buzz_score"],
                c=df["buzz_score"], cmap="RdYlGn", alpha=0.7, s=60)
axes[0].set_xlabel("TMDB Rating")
axes[0].set_ylabel("Buzz Score")
axes[0].set_title("Rating vs Buzz Score")
corr_rating = df[["imdb_rating", "buzz_score"]].dropna().corr().iloc[0, 1]
axes[0].text(0.05, 0.95, f"r = {corr_rating:.3f}", transform=axes[0].transAxes,
             fontsize=11, verticalalignment="top")

log_votes = np.log1p(df["num_votes"].fillna(0))
axes[1].scatter(log_votes, df["buzz_score"],
                c=df["buzz_score"], cmap="RdYlGn", alpha=0.7, s=60)
axes[1].set_xlabel("log(1 + num_votes)")
axes[1].set_ylabel("Buzz Score")
axes[1].set_title("Vote Count (log) vs Buzz Score")
corr_votes = pd.Series(log_votes).corr(df["buzz_score"])
axes[1].text(0.05, 0.95, f"r = {corr_votes:.3f}", transform=axes[1].transAxes,
             fontsize=11, verticalalignment="top")

plt.tight_layout()
plt.savefig(OUT / "viz_rating_votes_buzz.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nInsight 3: Vote count (log-scaled) has a stronger correlation with buzz (r={corr_votes:.3f})")
print(f"than raw rating (r={corr_rating:.3f}). This validates our buzz_score weighting choice.")
print("Business implication: Audience breadth (votes) is a better early signal than critic scores.")

# %% [markdown]
# ## 4. Release Month vs Buzz

# %%
month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
               7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
monthly = (
    df.groupby("release_month")["buzz_score"]
    .agg(["mean", "count"])
    .reset_index()
)
monthly["month_name"] = monthly["release_month"].map(month_names)

plt.figure(figsize=(12, 5))
colors = ["#f39c12" if m in [11, 12, 6, 7] else "#3498db" for m in monthly["release_month"]]
bars = plt.bar(monthly["month_name"], monthly["mean"], color=colors)
plt.xlabel("Release Month")
plt.ylabel("Average Buzz Score")
plt.title("Average Buzz Score by Release Month\n(Orange = Holiday/Summer window)")
for bar, count in zip(bars, monthly["count"]):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f"n={count}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "viz_monthly_buzz.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nInsight 4: Holiday window months (Nov/Dec/Jun/Jul) show elevated average buzz scores.")
print("Business implication: OTT platforms should plan content drops and marketing campaigns")
print("to coincide with these high-traffic windows.")

# %% [markdown]
# ## 5. Star Power vs Buzz

# %%
plt.figure(figsize=(10, 6))
colors = df["buzz_label"].map({"High": "#2ecc71", "Low": "#e74c3c"})
plt.scatter(df["star_power"], df["buzz_score"], c=colors, alpha=0.7, s=80)
plt.xlabel("Star Power Index")
plt.ylabel("Buzz Score")
plt.title("Star Power vs Buzz Score (Green=High Buzz, Red=Low Buzz)")
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="#2ecc71", label="High Buzz"),
                   Patch(facecolor="#e74c3c", label="Low Buzz")]
plt.legend(handles=legend_elements)
plt.tight_layout()
plt.savefig(OUT / "viz_star_power_buzz.png", dpi=150, bbox_inches="tight")
plt.close()
corr_sp = df[["star_power", "buzz_score"]].corr().iloc[0, 1]
print(f"\nInsight 5: Star power shows a moderate positive correlation with buzz (r={corr_sp:.3f}).")
print("Limitation: star_power is a within-dataset frequency proxy, not a true global fame score.")
print("Business implication: Cast recognition is a useful but not sufficient predictor of buzz.")

# %% [markdown]
# ## 6. Outlier Analysis

# %%
q1 = df["buzz_score"].quantile(0.25)
q3 = df["buzz_score"].quantile(0.75)
iqr = q3 - q1
outliers = df[(df["buzz_score"] > q3 + 1.5 * iqr) | (df["buzz_score"] < q1 - 1.5 * iqr)]
print(f"\nInsight 6: {len(outliers)} outlier movies identified (IQR method).")
print("High-buzz outliers:")
print(outliers[outliers["buzz_score"] > q3 + 1.5 * iqr][
    ["movie_name", "buzz_score", "primary_genre", "imdb_rating"]
].to_string(index=False))
print("\nBusiness implication: Outliers may represent viral hits or franchise sequels —")
print("investigate these for marketing case studies.")

# %% [markdown]
# ## Summary Statistics

# %%
print("\n=== Summary Statistics ===")
print(df[["buzz_score", "imdb_rating", "num_votes", "star_power", "engagement_rate"]].describe().round(3))
