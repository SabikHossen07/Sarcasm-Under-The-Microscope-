"""Parts 1 to 4 of the CSE477 project on Ben-Sarc: understand, clean, explore, build features, select features, measure similarity, cluster, classify, mine association rules and summarise the findings.

Run from anywhere:  python src/analysis.py
It writes data/cleaned/, results/tables/ and results/figures/.
This file is generated from the same code cells as notebooks/project_analysis.ipynb.
"""
import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")


# ----------------------------------------------------------------------
# Sarcasm Under the Microscope: Part 1 (understand, clean, explore)
# ----------------------------------------------------------------------

import re, warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")

# Find the project folder, whether we run the notebook or src/analysis.py
try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

RAW   = ROOT / "data" / "original" / "Ben-Sarc_ Bengali Sarcasm Detection Corpus.xlsx"
CLEAN = ROOT / "data" / "cleaned"
FIG   = ROOT / "results" / "figures"
TAB   = ROOT / "results" / "tables"
for folder in (CLEAN, FIG, TAB):
    folder.mkdir(parents=True, exist_ok=True)
if not RAW.exists():
    raise FileNotFoundError(f"Original data not found at {RAW}. Keep the folder structure from the README.")

SEED = 42
GREEN, RED, GREY = "#1B9470", "#B8352B", "#7D8984"      # green = not sarcastic, red = sarcastic
LABELS  = {0: "Not sarcastic", 1: "Sarcastic"}
PALETTE = {"Not sarcastic": GREEN, "Sarcastic": RED}
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_colwidth", 70)

def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.show()

# Anything that is not a Bangla letter, joiner, English letter/digit or space counts as punctuation
NON_WORD = r"[^ঀ-৿‌‍\sA-Za-z0-9]"
def strip_punct(s):
    return s.str.replace(NON_WORD, " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()

print("Project folder:", ROOT.name)


# ----------------------------------------------------------------------
# 1. Understand the dataset
# ----------------------------------------------------------------------

df = pd.read_excel(RAW)
print(f"Rows: {len(df):,}   Columns: {df.shape[1]}")

attributes = pd.DataFrame({
    "attribute": df.columns,
    "meaning": ["row identifier (a number)", "the Bangla comment", "label: 1 = sarcastic, 0 = not sarcastic"],
    "type": ["numeric identifier (not a real feature)", "free text", "binary target (coded 0/1)"],
    "missing": df.isna().sum().values,
    "unique values": df.nunique().values,
    "example": [df.iloc[0, 0], df.iloc[0, 1][:40] + " ...", df.iloc[0, 2]],
})
attributes

record = pd.Series({
    "Name": "Ben-Sarc: Bengali Sarcasm Detection Corpus",
    "Source": "Public Bangla Facebook pages; Lora et al. (2024), doi:10.1017/nlp.2024.11",
    "Licence": "CC BY-NC-SA 4.0 (non-commercial, credit the authors)",
    "Data objects": "one Bangla comment per row",
    "Number of records": f"{len(df):,}",
    "Number of attributes": df.shape[1],
    "Numerical attributes": "id (identifier only)",
    "Categorical / binary attributes": "Polarity (target)",
    "Text attribute": "Text",
    "Target": "Polarity: 1 sarcastic, 0 not sarcastic",
    "Class balance": f"{(df.Polarity == 1).sum():,} sarcastic, {(df.Polarity == 0).sum():,} not sarcastic",
    "Missing values": int(df.isna().sum().sum()),
    "Limitations": "Only 3 raw attributes; no source page, date or author column; labels come from human annotators",
}, name="value")
record.to_csv(TAB / "dataset_record.csv", header=True, encoding="utf-8")
record.to_frame()

# A few real comments from each class (random, fixed seed)
samples = pd.concat([df[df.Polarity == k].sample(4, random_state=SEED).assign(label=LABELS[k]) for k in (0, 1)])[["label", "Text"]]
samples.to_csv(TAB / "sample_comments.csv", index=False, encoding="utf-8")
samples


# ----------------------------------------------------------------------
# 2.1 Missing values
# ----------------------------------------------------------------------

text = df["Text"]
missing = pd.DataFrame({
    "empty cells": df.isna().sum(),
    "blank text": [0, int((text.str.strip() == "").sum()), 0],
})
missing


# ----------------------------------------------------------------------
# 2.2 Duplicates
# ----------------------------------------------------------------------

dup_rows  = df.duplicated("Text", keep=False)
dup_table = (df[dup_rows].groupby("Text")
               .agg(copies=("id", "size"), different_labels=("Polarity", "nunique"), label=("Polarity", "first"), ids=("id", list))
               .reset_index())
print(f"Exact duplicate comments: {df.duplicated('Text').sum()} extra copies in {len(dup_table)} groups")
print(f"Groups where the copies disagree on the label: {(dup_table.different_labels > 1).sum()}")
dup_table.assign(Text=dup_table.Text.str[:45] + " ...")

# Near-duplicates: almost identical comments (cosine similarity of word TF-IDF is 0.9 or more)
tfidf = TfidfVectorizer(token_pattern=r"\S+").fit_transform(strip_punct(text))
near = []
for start in range(0, tfidf.shape[0], 2000):
    sim = (tfidf[start:start + 2000] @ tfidf.T).toarray()
    for i in range(sim.shape[0]):
        sim[i, start + i] = 0
    rows_i, rows_j = np.where(sim >= 0.9)
    near += [(start + a, b, sim[a, b]) for a, b in zip(rows_i, rows_j) if start + a < b]
near = pd.DataFrame(near, columns=["row_a", "row_b", "similarity"])
near["same_label"] = df.Polarity.values[near.row_a] == df.Polarity.values[near.row_b]
near_rows = len(set(near.row_a) | set(near.row_b))
print(f"Near-duplicate pairs (similarity 0.9 or more): {len(near)}, involving {near_rows} comments ({near_rows / len(df):.1%} of the data)")
print(f"Pairs whose two comments have different labels: {(~near.same_label).sum()} ({(~near.same_label).mean():.0%})")
near.head()


# ----------------------------------------------------------------------
# 2.3 Inconsistencies in the text
# ----------------------------------------------------------------------

checks = {
    "extra spaces at start or end":            (text != text.str.strip()).sum(),
    "double spaces inside the text":           text.str.contains(r"\s{2,}").sum(),
    "line breaks inside the text":             text.str.contains(r"[\r\n]").sum(),
    "'|' used instead of the Bangla '।'":     text.str.contains(r"\|").sum(),
    "Urdu full stop '۔' used instead of '।'": text.str.contains("۔").sum(),
    "zero-width joiner / non-joiner (kept, part of Bangla spelling)": text.str.contains(r"[‌‍]").sum(),
    "English letters":                         text.str.contains("[A-Za-z]").sum(),
    "English digits":                          text.str.contains("[0-9]").sum(),
    "Bangla digits":                           text.str.contains(r"[০-৯]").sum(),
    "web links":                               text.str.contains(r"http|www").sum(),
    "emoji":                                   text.str.contains(r"[🌀-🫿☀-➿]").sum(),
}
inconsistencies = pd.Series(checks, name="comments affected").to_frame()
inconsistencies

# The two comments with English letters or digits (we keep them but flag them)
df[text.str.contains("[A-Za-z0-9]")].assign(Text=lambda t: t.Text.str[:90])


# ----------------------------------------------------------------------
# 2.4 Outliers (very long comments)
# ----------------------------------------------------------------------

words = strip_punct(text).str.split().str.len()          # real words
raw_tokens = text.str.split().str.len()                   # space-separated pieces (a lone danda counts as one)
q1, q3 = words.quantile([0.25, 0.75])
fence = q3 + 1.5 * (q3 - q1)
length_summary = words.describe().round(1).to_frame("words per comment")
print(f"Typical comment: median {words.median():.0f} words, 95% have {words.quantile(.95):.0f} words or fewer")
print(f"Above the IQR fence ({fence:.0f} words): {(words > fence).sum():,} comments ({(words > fence).mean():.1%}), which is normal for skewed text")
print(f"Extreme: {(words >= 100).sum()} comments have 100 or more words; the longest has {words.max()}")
print(f"(If punctuation marks are counted as words, {(raw_tokens >= 100).sum()} comments reach 100.)")
long_share = df.loc[words >= 100, "Polarity"].mean()
print(f"Share sarcastic among the 100+ word comments: {long_share:.0%} (overall 50%)")
length_summary

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].hist(words[words <= 100], bins=50, color=GREEN)
axes[0].axvline(fence, color=RED, ls="--"); axes[0].text(fence + 1, axes[0].get_ylim()[1] * .9, f"IQR fence = {fence:.0f}", color=RED)
axes[0].set(title="Words per comment (up to 100)", xlabel="words", ylabel="comments")
axes[1].boxplot(words, vert=False, flierprops=dict(marker=".", markersize=3, markeredgecolor=GREY))
axes[1].set(title="Same data as a box plot (all comments)", xlabel="words", yticks=[])
save_fig("fig1_length_outliers.png")

df[words >= 100].assign(words=words[words >= 100], Text=lambda t: t.Text.str[:80] + " ...") \
    .sort_values("words", ascending=False)[["id", "words", "Polarity", "Text"]].head(5)


# ----------------------------------------------------------------------
# 2.5 Hidden leaks: does anything other than the text give the label away?
# ----------------------------------------------------------------------

# (a) Row order: share of sarcastic comments in each tenth of the file
position = pd.Series(np.arange(len(df)))
order_share = df.groupby(pd.cut(position, 10, labels=[f"{i*10}-{i*10+10}%" for i in range(10)])).Polarity.mean()
label_switches = int((df.Polarity != df.Polarity.shift()).sum() - 1)
print(f"The label changes {label_switches} time(s) while reading the file from top to bottom")
order_share.round(2).to_frame("share sarcastic").T

# (b) The id column: share of sarcastic comments in each block of 2,500 ids
bins = list(range(0, 32501, 2500))
id_bin = pd.cut(df.id, bins, right=False)
id_table = (df.groupby(id_bin).Polarity.agg(share_sarcastic="mean", comments="size").reset_index())
id_table["id_from_thousand"] = [b.left / 1000 for b in id_table.id]
id_table = id_table.drop(columns="id")
id_table.to_csv(TAB / "id_bins.csv", index=False)

top_ids = df[df.id >= 27243]
print(f"Every comment with id >= 27,243 is sarcastic: {len(top_ids):,} comments, {top_ids.Polarity.mean():.0%} sarcastic")
print(f"Below 27,243 the sarcastic share is {df[df.id < 27243].Polarity.mean():.1%}")
print(f"Ids run up to {df.id.max():,} but only {len(df):,} rows exist, so some rows were removed before release")

# How well can a small tree guess the label from the id alone? (5-fold CV, rows shuffled first)
shuffled = df.sample(frac=1, random_state=SEED)
acc_id = cross_val_score(DecisionTreeClassifier(max_depth=6, random_state=SEED), shuffled[["id"]], shuffled.Polarity, cv=5).mean()
print(f"Decision tree using ONLY the id: accuracy {acc_id:.1%} (guessing gives 50%)")
id_table

fig, ax = plt.subplots(figsize=(9, 3.8))
colors = [RED if s == 1 else GREEN for s in id_table.share_sarcastic]
ax.bar(id_table.id_from_thousand.astype(str), id_table.share_sarcastic * 100, color=colors)
ax.axhline(50, color=GREY, ls="--", label="50% = balanced mix")
for i, v in enumerate(id_table.share_sarcastic * 100):
    ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
ax.set(title="Share of sarcastic comments by id range", xlabel="id range starts at (thousands)", ylabel="% sarcastic", ylim=(0, 112))
ax.legend(loc="upper left", frameon=False)
save_fig("fig2_id_leakage.png")

issues = pd.DataFrame([
    ("Missing values",              "empty cells and blank text",            0,                              "Nothing to fix"),
    ("Exact duplicates",            "same text appears more than once",      int(df.duplicated('Text').sum()), "Keep the first copy"),
    ("Near-duplicates",            "almost identical comments (similarity 0.9+)", near_rows, "Keep, but remember they can inflate test accuracy"),
    ("Extra or double spaces, line breaks", "spacing around and inside text", int(((text != text.str.strip()) | text.str.contains(r"\s{2,}") | text.str.contains(r"[\r\n]")).sum()), "Trim and collapse to single spaces"),
    ("Look-alike full stops",       "'|' and '۔' used for '।'",             int((text.str.contains(r"\|") | text.str.contains("۔")).sum()), "Change them to '।'"),
    ("English letters or digits",   "stray Latin letters or digits",         int(text.str.contains("[A-Za-z0-9]").sum()), "Keep, add a flag column"),
    ("Very long comments",          "100 or more words",                     int((words >= 100).sum()),     "Keep, add a flag; cap the length feature"),
    ("Row order leak",              "file is sorted by label",               len(df),                        "Shuffle the rows (fixed seed)"),
    ("id leak",                     "ids from 27,243 up are all sarcastic",  int((df.id >= 27243).sum()),    "Never use id as a feature"),
], columns=["issue", "how we found it", "rows affected", "decision"])
issues.to_csv(TAB / "quality_issues.csv", index=False, encoding="utf-8")
issues


# ----------------------------------------------------------------------
# 3. Clean the data
# ----------------------------------------------------------------------

log = []
def record_step(step, frame, note=""):
    log.append({"step": step, "rows left": len(frame), "note": note})

work = df.rename(columns={"id": "orig_id", "Text": "text", "Polarity": "polarity"}).copy()
record_step("Original file", work)

# Step 1: tidy spacing and make full stops consistent
def normalise(s):
    s = s.replace("|", "।").replace("۔", "।")
    return re.sub(r"\s+", " ", s).strip()

changed = work.text.map(normalise) != work.text
work["text"] = work.text.map(normalise)
record_step("Tidy spaces and full stops", work, f"text changed in {changed.sum()} rows")

# Step 2: remove repeated comments (the check is done after tidying, so spacing differences do not hide duplicates)
repeats = int(work.duplicated("text").sum())
work = work.drop_duplicates("text", keep="first")
record_step("Remove repeated comments", work, f"{repeats} rows removed")

# Step 3: flags for the rows we keep but want to remember
work["text_nopunct"] = strip_punct(work.text)
work["word_count"] = work.text_nopunct.str.split().str.len()
work["has_english_or_digit"] = work.text.str.contains("[A-Za-z0-9]")
work["is_long"] = work.word_count >= 100
record_step("Flag English/digit and very long comments", work,
            f"{int(work.has_english_or_digit.sum())} flagged for English/digits, {int(work.is_long.sum())} flagged as long")

# Step 4: shuffle the rows so the file order cannot leak the label
work = work.sample(frac=1, random_state=SEED).reset_index(drop=True)
record_step("Shuffle rows (seed 42)", work, "removes the sorted-by-label order")

cleaning_log = pd.DataFrame(log)
cleaning_log.to_csv(TAB / "cleaning_log.csv", index=False, encoding="utf-8")
cleaning_log


# ----------------------------------------------------------------------
# 3.1 Build simple features
# ----------------------------------------------------------------------

work["char_len"]  = work.text.str.len()
work["n_danda"]    = work.text.str.count("।")
work["n_question"] = work.text.str.count(r"\?")
work["n_exclaim"]  = work.text.str.count("!")
work["n_comma"]    = work.text.str.count(",")

work["avg_word_len"] = (work.text_nopunct.str.replace(" ", "").str.len() / work.word_count).round(2)

cap = work.word_count.quantile(0.99)
work["word_count_capped"] = work.word_count.clip(upper=cap)      # used later for distance-based methods
for col in ["danda", "question", "exclaim", "comma"]:
    work[f"has_{col}"] = (work[f"n_{col}"] > 0).astype(int)
work["label"] = work.polarity.map(LABELS)

print(f"Length cap (99th percentile): {cap:.0f} words")
print(f"Comments with 100 or more words: {int(work.is_long.sum())}")
work[["text", "text_nopunct", "polarity", "word_count", "n_danda", "n_question", "n_exclaim"]].head(5)

final_cols = ["orig_id", "text", "text_nopunct", "polarity", "char_len", "word_count", "word_count_capped", "avg_word_len",
              "n_danda", "n_question", "n_exclaim", "n_comma", "has_danda", "has_question", "has_exclaim", "has_comma",
              "has_english_or_digit", "is_long"]
work[final_cols].to_csv(CLEAN / "ben_sarc_clean.csv", index=False, encoding="utf-8")
print(f"Saved data/cleaned/ben_sarc_clean.csv with {len(work):,} rows and {len(final_cols)} columns")
print("Reminder: orig_id is kept only for tracing rows back to the original file. It must NOT be used as a feature.")


# ----------------------------------------------------------------------
# 4.1 Class balance
# ----------------------------------------------------------------------

counts = work.label.value_counts().reindex(["Not sarcastic", "Sarcastic"])
fig, ax = plt.subplots(figsize=(4.8, 3.4))
ax.bar(counts.index, counts.values, color=[GREEN, RED])
for i, v in enumerate(counts.values):
    ax.text(i, v + 300, f"{v:,}", ha="center")
ax.set(title="Class balance after cleaning", ylabel="comments", ylim=(0, counts.max() * 1.12))
save_fig("fig3_class_balance.png")
counts.to_frame("comments")


# ----------------------------------------------------------------------
# 4.2 Does length differ between sarcastic and not-sarcastic comments?
# ----------------------------------------------------------------------

length_by_class = work.groupby("label")[["word_count", "char_len", "avg_word_len"]].agg(["mean", "median"]).round(2)
u, p_len = stats.mannwhitneyu(work.loc[work.polarity == 1, "word_count"], work.loc[work.polarity == 0, "word_count"])
print(f"Mann-Whitney test on word count: p = {p_len:.2g}")
length_by_class.to_csv(TAB / "length_by_class.csv", encoding="utf-8")
length_by_class

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
sns.histplot(data=work[work.word_count <= cap], x="word_count", hue="label", palette=PALETTE, element="step",
             stat="percent", common_norm=False, binwidth=2, ax=axes[0])
axes[0].set(title=f"Words per comment (up to the 99th percentile, {cap:.0f})", xlabel="words", ylabel="% of its class")
sns.boxplot(data=work[work.word_count <= cap], x="label", y="word_count", palette=PALETTE, showfliers=False,
            order=["Not sarcastic", "Sarcastic"], ax=axes[1])
axes[1].set(title="Spread of length by class", xlabel="", ylabel="words")
save_fig("fig4_length_by_class.png")


# ----------------------------------------------------------------------
# 4.3 Punctuation: do sarcastic comments use more ! ? , or the Bangla full stop?
# ----------------------------------------------------------------------

punct_names = {"has_danda": "Bangla full stop", "has_question": "Question mark ?", "has_exclaim": "Exclamation !", "has_comma": "Comma ,"}
rates = work.groupby("label")[list(punct_names)].mean().T * 100
rates.index = list(punct_names.values())
rates["difference (pts)"] = rates["Sarcastic"] - rates["Not sarcastic"]
rates = rates.round(2)
rates["p-value"] = [f"{stats.chi2_contingency(pd.crosstab(work[c], work.polarity))[1]:.2g}" for c in punct_names]
rates.to_csv(TAB / "punctuation_rates.csv", encoding="utf-8")
rates

plot_rates = rates[["Not sarcastic", "Sarcastic"]]
ax = plot_rates.plot(kind="bar", color=[GREEN, RED], figsize=(8, 3.6), rot=0, width=0.75)
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", fontsize=9, padding=2)
ax.set(title="Share of comments that contain each mark", ylabel="% of comments in the class", ylim=(0, 80))
ax.legend(title="")
save_fig("fig5_punctuation_by_class.png")


# ----------------------------------------------------------------------
# 4.4 Correlation between the numeric features
# ----------------------------------------------------------------------

num_cols = ["char_len", "word_count", "avg_word_len", "n_danda", "n_question", "n_exclaim", "n_comma", "polarity"]
corr = work[num_cols].corr().round(2)
corr.to_csv(TAB / "correlations.csv", encoding="utf-8")
fig, ax = plt.subplots(figsize=(6.4, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, linewidths=.5, cbar_kws={"shrink": .8}, ax=ax)
ax.set_title("Correlation of numeric features and the label")
save_fig("fig6_correlation.png")
corr["polarity"].drop("polarity").sort_values(key=abs, ascending=False).to_frame("correlation with label")


# ----------------------------------------------------------------------
# 4.5 Words: which words lean sarcastic and which lean not?
# ----------------------------------------------------------------------

tokens = work.text_nopunct.str.split()
c_sar = Counter(w for ws in tokens[work.polarity == 1] for w in ws)
c_not = Counter(w for ws in tokens[work.polarity == 0] for w in ws)
n_sar, n_not = sum(c_sar.values()), sum(c_not.values())
vocab = set(c_sar) | set(c_not)

rows = []
for w in sorted(vocab):                      # sorted, so ties come out in the same order every run
    a, b = c_sar[w], c_not[w]
    if a + b >= 30:
        score = np.log((a + 1) / (n_sar + len(vocab))) - np.log((b + 1) / (n_not + len(vocab)))
        rows.append((w, a, b, round(score, 2)))
word_scores = pd.DataFrame(rows, columns=["word", "in_sarcastic", "in_not_sarcastic", "log_odds"])

top_sar = word_scores.sort_values("log_odds", ascending=False, kind="stable").head(15).reset_index(drop=True)
top_not = word_scores.sort_values("log_odds", kind="stable").head(15).reset_index(drop=True)
top_all = pd.DataFrame(Counter(c_sar + c_not).most_common(15), columns=["word", "count"])
top_sar.to_csv(TAB / "top_words_sarcastic.csv", index=False, encoding="utf-8")
top_not.to_csv(TAB / "top_words_not_sarcastic.csv", index=False, encoding="utf-8")
top_all.to_csv(TAB / "top_words_overall.csv", index=False, encoding="utf-8")

hapax = sum(1 for w in vocab if c_sar[w] + c_not[w] == 1)
print(f"Total words: {n_sar + n_not:,}   different words: {len(vocab):,}   words seen only once: {hapax:,} ({hapax/len(vocab):.0%})")
print(f"Words scored (seen 30+ times): {len(word_scores):,}")
top_sar

top_not

top_all


# ----------------------------------------------------------------------
# 5. What we learned in Part 1
# ----------------------------------------------------------------------

n_final = len(work)
words_sar = work.loc[work.polarity == 1, "word_count"]
words_not = work.loc[work.polarity == 0, "word_count"]
danda = rates.iloc[0]
findings = [
    f"1. The file is sorted by label. The label changes only {label_switches} time from top to bottom (first half sarcastic, second half not). We shuffle the rows before any train/test split.",
    f"2. The id column leaks the label. All {len(top_ids):,} comments with id 27,243 or more are sarcastic, and a tree that sees ONLY the id reaches {acc_id:.0%} accuracy (guessing gives 50%). We never use id as a feature.",
    f"3. The text itself is clean. No missing values, {repeats} repeated comments removed ({int(df.duplicated('Text').sum())} exact copies plus {repeats - int(df.duplicated('Text').sum())} found after tidying), {changed.sum()} comments tidied. Final data: {n_final:,} comments ({counts['Sarcastic']:,} sarcastic, {counts['Not sarcastic']:,} not).",
    f"4. Near-duplicates exist: {len(near)} pairs ({near_rows / len(df):.1%} of comments), and {(~near.same_label).sum()} of those pairs have different labels, a hint of label noise.",
    f"5. Style features are weak. Sarcastic comments are only slightly longer (median {words_sar.median():.0f} vs {words_not.median():.0f} words) and no numeric feature correlates with the label by more than {corr['polarity'].drop('polarity').abs().max():.2f}.",
    f"6. Punctuation differs a little. The full stop appears in {danda['Not sarcastic']:.1f}% of non-sarcastic but {danda['Sarcastic']:.1f}% of sarcastic comments. Exclamation marks and commas are more common in sarcastic ones.",
    f"7. The vocabulary is large and sparse: {len(vocab):,} different words and {hapax / len(vocab):.0%} of them appear only once, so TF-IDF will need feature reduction.",
    f"8. char_len and word_count are almost the same signal (correlation {corr.loc['char_len', 'word_count']:.2f}), so we will keep only one of them for distance-based methods.",
]
print("\n\n".join(findings))


# ----------------------------------------------------------------------
# Next: Part 2
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# Part 2: features, feature selection and similarity
# ----------------------------------------------------------------------

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2, SelectKBest
from sklearn.naive_bayes import MultinomialNB
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances, manhattan_distances

clean = pd.read_csv(CLEAN / "ben_sarc_clean.csv", encoding="utf-8")
y = clean.polarity.values
TOKEN = r"[^ ]+"      # a word = anything between spaces (see the note below)
print(f"Loaded {len(clean):,} cleaned comments")


# ----------------------------------------------------------------------
# 6.1 Keep a test set locked away
# ----------------------------------------------------------------------

idx_train, idx_test = train_test_split(np.arange(len(clean)), test_size=0.2, stratify=y, random_state=SEED)
split = pd.DataFrame({"orig_id": clean.orig_id, "split": "train"})
split.loc[idx_test, "split"] = "test"
split.to_csv(CLEAN / "ben_sarc_split.csv", index=False)
pd.crosstab(split.split, clean.polarity.map(LABELS))


# ----------------------------------------------------------------------
# 6. From words to numbers: TF-IDF
# ----------------------------------------------------------------------

counts = CountVectorizer(token_pattern=TOKEN, lowercase=False).fit_transform(clean.text_nopunct)   # no labels used here
doc_freq = np.asarray((counts > 0).sum(axis=0)).ravel()        # in how many comments does each word appear
word_freq = np.asarray(counts.sum(axis=0)).ravel()             # how many times in total
vocab_table = pd.DataFrame(
    [(m, int((doc_freq >= m).sum()), round(100 * word_freq[doc_freq >= m].sum() / word_freq.sum(), 1)) for m in [1, 2, 3, 5, 10, 20]],
    columns=["min_df (word in at least N comments)", "words kept", "% of all word occurrences covered"])
vocab_table.to_csv(TAB / "vocabulary_vs_min_df.csv", index=False)
vocab_table

MIN_DF = 5
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(vocab_table.iloc[:, 0].astype(str), vocab_table["words kept"], color=[RED if m == MIN_DF else GREEN for m in vocab_table.iloc[:, 0]])
for i, (n, cov) in enumerate(zip(vocab_table["words kept"], vocab_table.iloc[:, 2])):
    ax.text(i, n + 600, f"{n:,}\n{cov:.0f}% covered", ha="center", fontsize=8.5)
ax.set(title="Words kept for each min_df (red = our choice)", xlabel="min_df", ylabel="different words", ylim=(0, vocab_table["words kept"].max() * 1.18))
save_fig("fig7_vocabulary_vs_min_df.png")

tfidf = TfidfVectorizer(token_pattern=TOKEN, min_df=MIN_DF, lowercase=False)      # every comment is scaled to length 1 (L2)
X_all = tfidf.fit_transform(clean.text_nopunct)                                    # unsupervised: no labels, so using all rows is fine
terms = np.array(tfidf.get_feature_names_out())
empty_rows = int((X_all.getnnz(axis=1) == 0).sum())
print(f"TF-IDF matrix: {X_all.shape[0]:,} comments x {X_all.shape[1]:,} words")
print(f"Non-zero cells: {X_all.nnz:,} ({X_all.nnz / np.prod(X_all.shape):.2%} of the table); about {X_all.nnz / X_all.shape[0]:.1f} words per comment")
print(f"Comments left with no word at all after min_df={MIN_DF}: {empty_rows}")


# ----------------------------------------------------------------------
# 7.1 The simple style features (from Part 1)
# ----------------------------------------------------------------------

style_cols = ["word_count_capped", "avg_word_len", "n_danda", "n_question", "n_exclaim", "n_comma"]
style_summary = pd.DataFrame({
    "mean": clean[style_cols].mean().round(2),
    "std": clean[style_cols].std().round(2),
    "min": clean[style_cols].min(),
    "max": clean[style_cols].max(),
    "correlation with label": [round(np.corrcoef(clean[c], y)[0, 1], 3) for c in style_cols],
})
style_summary.to_csv(TAB / "style_features_selected.csv", encoding="utf-8")
style_summary


# ----------------------------------------------------------------------
# 7.2 Chi-square: which words relate most to the label?
# ----------------------------------------------------------------------

texts_train, y_train = clean.text_nopunct.values[idx_train], y[idx_train]

vec_tr = TfidfVectorizer(token_pattern=TOKEN, min_df=MIN_DF, lowercase=False)
X_train = vec_tr.fit_transform(texts_train)
terms_tr = np.array(vec_tr.get_feature_names_out())
chi_scores, chi_p = chi2(X_train, y_train)
leans = np.where(np.asarray(X_train[y_train == 1].mean(axis=0)).ravel() > np.asarray(X_train[y_train == 0].mean(axis=0)).ravel(), "sarcastic", "not sarcastic")
chi_table = (pd.DataFrame({"word": terms_tr, "chi2": chi_scores.round(1), "leans": leans})
               .sort_values(["chi2", "word"], ascending=[False, True]).head(20).reset_index(drop=True))
chi_table.to_csv(TAB / "chi2_top_words.csv", index=False, encoding="utf-8")
print(f"Words that pass min_df={MIN_DF} in the training set: {len(terms_tr):,}")
print(f"Words with a significant chi-square (p < 0.05): {int((chi_p < 0.05).sum()):,}")
chi_table


# ----------------------------------------------------------------------
# 7.3 How many words do we really need?
# ----------------------------------------------------------------------

ks = [200, 500, 1000, 2000, 4000, "all"]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
fold_scores = {k: [] for k in ks}
for tr, va in skf.split(texts_train, y_train):
    vec = TfidfVectorizer(token_pattern=TOKEN, min_df=MIN_DF, lowercase=False)
    A_tr = vec.fit_transform(texts_train[tr]); A_va = vec.transform(texts_train[va])
    for k in ks:
        if k == "all":
            Xa, Xb = A_tr, A_va
        else:
            sel = SelectKBest(chi2, k=min(k, A_tr.shape[1])).fit(A_tr, y_train[tr])
            Xa, Xb = sel.transform(A_tr), sel.transform(A_va)
        fold_scores[k].append(f1_score(y_train[va], MultinomialNB().fit(Xa, y_train[tr]).predict(Xb)))

k_table = pd.DataFrame({"words kept (k)": [str(k) for k in ks],
                        "mean F1": [np.mean(fold_scores[k]) for k in ks],
                        "std over folds": [np.std(fold_scores[k]) for k in ks]}).round(4)
k_table.to_csv(TAB / "chi2_k_vs_f1.csv", index=False)
k_table

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.errorbar(k_table["words kept (k)"], k_table["mean F1"], yerr=k_table["std over folds"], marker="o", color=GREEN, capsize=4)
ax.set(title="Naive Bayes F1 vs number of words kept (5-fold CV, training set)", xlabel="words kept (top k by chi-square)", ylabel="F1 (sarcastic class)")
save_fig("fig8_chi2_k_vs_f1.png")
best_k = k_table.loc[k_table["mean F1"].idxmax(), "words kept (k)"]
print(f"Best mean F1 at k = {best_k}")


# ----------------------------------------------------------------------
# 7.4 Reduction with SVD (PCA for sparse data)
# ----------------------------------------------------------------------

svd = TruncatedSVD(n_components=300, random_state=SEED)
Z300 = svd.fit_transform(X_all)
cum_var = np.cumsum(svd.explained_variance_ratio_)
svd_table = pd.DataFrame({"components": [10, 25, 50, 100, 200, 300],
                          "variance kept (%)": [round(100 * cum_var[n - 1], 1) for n in [10, 25, 50, 100, 200, 300]]})
svd_table.to_csv(TAB / "svd_variance.csv", index=False)
print(f"First component alone keeps {100 * svd.explained_variance_ratio_[0]:.1f}% of the variation")
svd_table

N_COMP = 100
Z = Z300[:, :N_COMP]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(range(1, 301), 100 * cum_var, color=GREEN)
ax.axvline(N_COMP, color=RED, ls="--"); ax.text(N_COMP + 4, 100 * cum_var[10], f"{N_COMP} components = {100 * cum_var[N_COMP - 1]:.0f}% of the variation", color=RED)
ax.set(title="How much information the SVD components keep", xlabel="number of components", ylabel="cumulative variance kept (%)")
save_fig("fig9_svd_variance.png")

# What do the biggest components look like, and does any of them track the label?
comp_corr = np.array([np.corrcoef(Z[:, j], y)[0, 1] for j in range(N_COMP)])
top_comp = int(np.argmax(np.abs(comp_corr)))
print(f"Strongest link between a component and the label: component {top_comp + 1}, correlation {comp_corr[top_comp]:+.2f}")
print(f"Components with |correlation| above 0.10: {int((np.abs(comp_corr) > 0.10).sum())} of {N_COMP}")
comp_words = pd.DataFrame({f"component {j + 1}": terms[np.argsort(-np.abs(svd.components_[j]))[:8]] for j in range(3)})
comp_words


# ----------------------------------------------------------------------
# 8. Similarity: which comments are alike?
# ----------------------------------------------------------------------

X_B = TfidfVectorizer(token_pattern=TOKEN, min_df=MIN_DF, lowercase=False, norm=None).fit_transform(clean.text_nopunct)   # no length scaling
X_C = StandardScaler().fit_transform(clean[style_cols])
reps = {"A": X_all, "B": X_B, "C": X_C, "D": Z}

rng = np.random.default_rng(SEED)
eligible = np.where(X_all.getnnz(axis=1) >= 5)[0]
queries = rng.choice(eligible, size=300, replace=False)
K = 10
no_words = X_all.getnnz(axis=1) == 0                  # all-zero vectors: similarity is undefined, so they cannot be neighbours
print(f"Comments excluded from the neighbour search (no scored word): {int(no_words.sum())}")

def neighbours(matrix, measure):
    # indices of the K nearest comments for every query (the query itself is excluded)
    q = matrix[queries]
    if measure == "cosine":
        dist = 1 - cosine_similarity(q, matrix)
    elif measure == "euclidean":
        dist = euclidean_distances(q, matrix)
    else:
        dist = manhattan_distances(q, matrix)
    dist[:, no_words] = np.inf
    dist[np.arange(len(queries)), queries] = np.inf
    return np.argsort(dist, axis=1, kind="stable")[:, :K]       # ties are broken by row number, so results repeat exactly

combos = [("A", "cosine"), ("A", "euclidean"), ("A", "manhattan"), ("B", "cosine"), ("B", "euclidean"), ("B", "manhattan"),
          ("C", "euclidean"), ("C", "manhattan"), ("D", "cosine"), ("D", "euclidean")]
nn = {c: neighbours(reps[c[0]], c[1]) for c in combos}

def overlap(a, b):
    return float(np.mean([len(set(x) & set(z)) / K for x, z in zip(nn[a], nn[b])]))

word_count = clean.word_count.values
usefulness = pd.DataFrame([
    {"data": c[0], "measure": c[1],
     "same-label neighbours (%)": round(100 * float(np.mean(y[nn[c]] == y[queries][:, None])), 1),
     "average words of neighbours": round(float(word_count[nn[c]].mean()), 1)} for c in combos])
usefulness.to_csv(TAB / "similarity_usefulness.csv", index=False)
print(f"Average length of all comments: {word_count.mean():.1f} words")
sim_top = np.take_along_axis(cosine_similarity(X_all[queries], X_all), nn[("A", "cosine")], axis=1)
near_in_top = int((sim_top >= 0.9).sum())
print(f"Neighbours (A, cosine) that are near-duplicates, similarity 0.9 or more: {near_in_top} of {sim_top.size}")
usefulness

agreement = pd.DataFrame([
    ("A: cosine vs Euclidean",      overlap(("A", "cosine"), ("A", "euclidean"))),
    ("A: cosine vs Manhattan",      overlap(("A", "cosine"), ("A", "manhattan"))),
    ("A: Euclidean vs Manhattan",   overlap(("A", "euclidean"), ("A", "manhattan"))),
    ("B: cosine vs Euclidean",      overlap(("B", "cosine"), ("B", "euclidean"))),
    ("B: cosine vs Manhattan",      overlap(("B", "cosine"), ("B", "manhattan"))),
    ("C: Euclidean vs Manhattan",   overlap(("C", "euclidean"), ("C", "manhattan"))),
    ("D: cosine vs Euclidean",      overlap(("D", "cosine"), ("D", "euclidean"))),
    ("A cosine vs D cosine (full words vs SVD-100)", overlap(("A", "cosine"), ("D", "cosine"))),
], columns=["comparison", "shared neighbours out of 10 (average share)"]).round(3)
agreement.to_csv(TAB / "similarity_agreement.csv", index=False)
agreement

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
labels = [f"{a}: {m[:3]}" for a, m in combos]
colors = [GREEN if a in ("A", "D") else GREY for a, m in combos]
axes[0].bar(labels, usefulness["same-label neighbours (%)"], color=colors)
axes[0].axhline(50, color=RED, ls="--", label="guessing = 50%"); axes[0].legend(frameon=False)
axes[0].set(title="Do the 10 nearest comments share the label?", ylabel="% with the same label", ylim=(40, 70))
axes[1].bar(labels, usefulness["average words of neighbours"], color=colors)
axes[1].axhline(word_count.mean(), color=RED, ls="--", label=f"all comments = {word_count.mean():.1f}"); axes[1].legend(frameon=False)
axes[1].set(title="How long are the nearest comments?", ylabel="average words")
for ax in axes:
    ax.tick_params(axis="x", rotation=60)
save_fig("fig10_similarity_measures.png")


# ----------------------------------------------------------------------
# 8.1 A look at real neighbours
# ----------------------------------------------------------------------

cos_nn = nn[("A", "cosine")]
picked = [i for i, qi in enumerate(queries) if 8 <= clean.word_count[qi] <= 14][:3]
rows = []
for i in picked:
    qi = queries[i]
    rows.append({"query / rank": "QUERY", "similarity": "", "label": LABELS[y[qi]], "text": clean.text[qi][:75]})
    sims = cosine_similarity(X_all[qi], X_all[cos_nn[i, :3]]).ravel()
    for r, (j, s) in enumerate(zip(cos_nn[i, :3], sims), 1):
        rows.append({"query / rank": f"neighbour {r}", "similarity": round(float(s), 2), "label": LABELS[y[j]], "text": clean.text[j][:75]})
examples = pd.DataFrame(rows)
examples.to_csv(TAB / "similarity_examples.csv", index=False, encoding="utf-8")
examples


# ----------------------------------------------------------------------
# 8.2 Are two sarcastic comments more alike than a sarcastic and a normal one?
# ----------------------------------------------------------------------

rng = np.random.default_rng(SEED)
pos_idx, neg_idx = np.where(y == 1)[0], np.where(y == 0)[0]

def pair_similarity(group_a, group_b, n=4000):
    a, b = rng.choice(group_a, n), rng.choice(group_b, n)
    keep = a != b
    sims = np.asarray(X_all[a[keep]].multiply(X_all[b[keep]]).sum(axis=1)).ravel()     # rows have length 1, so this is the cosine
    return sims

pairs = {"sarcastic - sarcastic": pair_similarity(pos_idx, pos_idx),
         "not sarcastic - not sarcastic": pair_similarity(neg_idx, neg_idx),
         "sarcastic - not sarcastic": pair_similarity(pos_idx, neg_idx)}
pair_table = pd.DataFrame({"pair type": list(pairs),
                           "average cosine": [round(float(v.mean()), 4) for v in pairs.values()],
                           "share with at least one common word (%)": [round(100 * float((v > 0).mean()), 1) for v in pairs.values()]})
pair_table.to_csv(TAB / "pair_similarity_by_class.csv", index=False)
pair_table


# ----------------------------------------------------------------------
# 9. What we learned in Part 2
# ----------------------------------------------------------------------

use = usefulness.set_index(["data", "measure"])
same_label = lambda a, m: use.loc[(a, m), "same-label neighbours (%)"]
avg_len = lambda a, m: use.loc[(a, m), "average words of neighbours"]
ag = agreement.set_index("comparison").iloc[:, 0]
findings2 = [
    f"1. TF-IDF turns the comments into a {X_all.shape[0]:,} x {X_all.shape[1]:,} table that is {1 - X_all.nnz / np.prod(X_all.shape):.1%} empty. Keeping words that appear in at least {MIN_DF} comments cuts the vocabulary from {len(doc_freq):,} to {X_all.shape[1]:,} words but still covers {vocab_table.iloc[3, 2]:.0f}% of all word occurrences.",
    f"2. Chi-square finds {int((chi_p < 0.05).sum()):,} words whose spread over the two classes is unlikely to be chance. Naive Bayes F1 climbs from {k_table['mean F1'].iloc[0]:.3f} with 200 words to {k_table['mean F1'].iloc[4]:.3f} with 4,000 and stays there with all {X_train.shape[1]:,} words ({k_table['mean F1'].iloc[-1]:.3f}). Cutting words down does not make the classifier better, and a very small k hurts.",
    f"3. 100 SVD components keep only {100 * cum_var[N_COMP - 1]:.0f}% of the variation, and the strongest component has a correlation of just {abs(comp_corr[top_comp]):.2f} with the label. Text has no few big directions, so SVD is only a rough summary.",
    f"4. On unit-length TF-IDF, cosine and Euclidean agree on {ag['A: cosine vs Euclidean']:.0%} of neighbours (they rank alike, as the formula says), while Manhattan shares only {ag['A: cosine vs Manhattan']:.0%} with cosine and prefers very short comments (its neighbours average {avg_len('A', 'manhattan')} words against {avg_len('A', 'cosine')} for cosine).",
    f"5. Without length scaling (version B) Euclidean picks very different neighbours (only {ag['B: cosine vs Euclidean']:.0%} shared with cosine) and they average {avg_len('B', 'euclidean')} words against {avg_len('A', 'cosine')} for cosine. Euclidean on raw TF-IDF is biased towards short comments, which is why cosine is the standard choice for text.",
    f"6. Similar words only weakly point to the same label. The 10 nearest neighbours share the query's label {same_label('A', 'cosine')}% of the time with cosine (guessing: 50%), and near-duplicates are not the reason ({near_in_top} of {sim_top.size} neighbours). On the style features it is {same_label('C', 'euclidean')}% with Euclidean and {same_label('C', 'manhattan')}% with Manhattan.",
    f"7. Random pairs: sarcastic-sarcastic comments have an average cosine of {pair_table.iloc[0, 1]:.4f}, normal-normal {pair_table.iloc[1, 1]:.4f}, mixed {pair_table.iloc[2, 1]:.4f}. The three averages differ by less than {pair_table.iloc[:, 1].max() - pair_table.iloc[:, 1].min() + 0.0001:.4f}, and only about {pair_table.iloc[:, 2].mean():.0f}% of random pairs share even one word. Sarcastic comments are not more alike each other than they are alike normal ones.",
    f"8. Reducing to {N_COMP} SVD components changes the neighbours a lot: cosine neighbours in the reduced table share only {ag['A cosine vs D cosine (full words vs SVD-100)']:.0%} with those from the full TF-IDF table, and the label purity drops from {same_label('A', 'cosine')}% to {same_label('D', 'cosine')}%. For similarity we therefore use the full TF-IDF table.",
]
print("\n\n".join(findings2))


# ----------------------------------------------------------------------
# Next: Part 3
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# Part 3: clustering and classification
# ----------------------------------------------------------------------

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.stats import chi2_contingency

# Comments with no scored word have an all-zero vector, so they cannot be placed in any group.
keep = np.where(~no_words)[0]
Zn = Z[keep] / np.linalg.norm(Z[keep], axis=1, keepdims=True)      # SVD-100 table, every row scaled to length 1
Xk, yk, Ck = X_all[keep], y[keep], clean.iloc[keep].reset_index(drop=True)
print(f"Comments clustered: {len(keep):,}  (left out: {int(no_words.sum())} with no scored word)")

STAB = "stability (mean ARI over 5 starts)"

def distinctive_words(rows, base, n=8):
    # words whose average weight in this group is highest compared with the reference average
    diff = np.asarray(rows.mean(axis=0)).ravel() - base
    return " ".join(terms[np.argsort(-diff, kind="stable")[:n]])
base_all = np.asarray(Xk.mean(axis=0)).ravel()


# ----------------------------------------------------------------------
# 9.2 How many clusters?
# ----------------------------------------------------------------------

def choose_k(data, ks, n_init, sample, starts=5):
    out = []
    for k in ks:
        runs = [KMeans(n_clusters=k, n_init=n_init, random_state=SEED + s).fit(data) for s in range(starts)]
        pairs = [adjusted_rand_score(runs[i].labels_, runs[j].labels_) for i in range(starts) for j in range(i + 1, starts)]
        out.append({"k": k, "within-cluster variation": round(runs[0].inertia_),
                    "silhouette": round(silhouette_score(data[sample], runs[0].labels_[sample]), 3),
                    STAB: round(float(np.mean(pairs)), 3),
                    "smallest cluster": int(np.bincount(runs[0].labels_).min())})
    table = pd.DataFrame(out)
    cand = table[(table.k >= 3) & (table.k <= 10)]
    return table, int(cand.loc[cand[STAB].idxmax(), "k"])      # rule: the k from 3 to 10 whose groups change least between random starts

samp = np.random.default_rng(SEED).choice(len(keep), 5000, replace=False)
k_choice, K = choose_k(Zn, range(2, 13), 10, samp)
k_choice.to_csv(TAB / "cluster_choice_k.csv", index=False)
print(f"Chosen k = {K}")
k_choice

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, col, title in zip(axes, ["within-cluster variation", "silhouette", STAB],
                          ["Within-cluster variation (elbow)", "Silhouette (higher is better)", "Stability (1 = same groups every start)"]):
    ax.plot(k_choice.k, k_choice[col], marker="o", color=GREEN)
    ax.axvline(K, color=RED, ls="--", label=f"chosen k = {K}")
    ax.set(title=title, xlabel="number of clusters k")
axes[1].axhline(0.5, color=GREY, ls=":"); axes[1].text(2.2, 0.51, "0.5 = clear clusters", color=GREY, fontsize=8); axes[1].set_ylim(0, 0.6)
axes[2].legend(loc="lower left")
save_fig("fig11_choose_k.png")


# ----------------------------------------------------------------------
# 9.3 The k-Means clusters
# ----------------------------------------------------------------------

km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(Zn)
order = np.argsort(-np.bincount(km.labels_), kind="stable")           # name the clusters C1, C2, ... from biggest to smallest
remap = np.empty(K, dtype=int); remap[order] = np.arange(K)
lab = remap[km.labels_]
centres = km.cluster_centers_[order]
close = np.einsum("ij,ij->i", Zn, centres[lab]) / np.linalg.norm(centres[lab], axis=1)     # cosine of each comment to its own centre

rows = []
for j in range(K):
    m = lab == j
    rows.append({"cluster": f"C{j + 1}", "comments": int(m.sum()), "share of all (%)": round(100 * m.mean(), 1),
                 "sarcastic (%)": round(100 * yk[m].mean(), 1), "average words": round(Ck.word_count[m].mean(), 1),
                 "average closeness to centre": round(float(close[m].mean()), 2),
                 "most distinctive words": distinctive_words(Xk[m], base_all)})
profiles = pd.DataFrame(rows)
profiles.to_csv(TAB / "cluster_profiles.csv", index=False, encoding="utf-8")

total_var = float(((Zn - Zn.mean(axis=0)) ** 2).sum())
explained = 1 - km.inertia_ / total_var
table_ct = np.array([[(yk[lab == j] == 1).sum(), (yk[lab == j] == 0).sum()] for j in range(K)])
p_cluster_label = chi2_contingency(table_ct)[1]
sil_all = silhouette_score(Zn[samp], lab[samp])
print(f"k-Means with k = {K}: silhouette {sil_all:.3f}, within-cluster variation {km.inertia_:,.0f} ({100 * explained:.1f}% less than one big cluster)")
print(f"Cluster vs label (chi-square test of independence): p = {p_cluster_label:.2g}")
profiles

km8 = KMeans(n_clusters=8, n_init=10, random_state=SEED).fit(Zn)
o8 = np.argsort(-np.bincount(km8.labels_), kind="stable"); r8 = np.empty(8, dtype=int); r8[o8] = np.arange(8)
lab8 = r8[km8.labels_]
fine = pd.DataFrame([{"cluster": f"F{j + 1}", "comments": int((lab8 == j).sum()), "sarcastic (%)": round(100 * yk[lab8 == j].mean(), 1),
                      "most distinctive words": distinctive_words(Xk[lab8 == j], base_all)} for j in range(8)])
fine.to_csv(TAB / "cluster_profiles_k8_exploratory.csv", index=False, encoding="utf-8")
fine


# ----------------------------------------------------------------------
# 9.4 Seeing the clusters
# ----------------------------------------------------------------------

view = np.random.default_rng(SEED).choice(len(keep), 3000, replace=False)
xy = PCA(n_components=2, random_state=SEED).fit_transform(Zn)[view]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True)
palette = sns.color_palette("tab10", K)
axes[0].scatter(xy[:, 0], xy[:, 1], s=7, alpha=0.6, color=[palette[j] for j in lab[view]])        # points are in random order, so no class hides another
axes[0].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=palette[j], label=f"C{j + 1}") for j in range(K)], fontsize=8); axes[0].set_title(f"Coloured by k-Means cluster (k = {K})")
axes[1].scatter(xy[:, 0], xy[:, 1], s=7, alpha=0.5, color=[RED if v == 1 else GREEN for v in yk[view]])
axes[1].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=[GREEN, RED][v], label=LABELS[v]) for v in (0, 1)], fontsize=8); axes[1].set_title("Coloured by true label")
for ax in axes: ax.set(xlabel="PCA 1", ylabel="PCA 2")
save_fig("fig12_cluster_map.png")


# ----------------------------------------------------------------------
# 9.5 A second algorithm: hierarchical clustering
# ----------------------------------------------------------------------

sub = np.random.default_rng(SEED).choice(len(keep), 4000, replace=False)
tree = linkage(Zn[sub], method="ward")
hier = fcluster(tree, t=K, criterion="maxclust") - 1
hier_sizes = np.bincount(hier)

fig, ax = plt.subplots(figsize=(8, 3.6))
dendrogram(tree, truncate_mode="lastp", p=20, ax=ax, color_threshold=0, above_threshold_color=GREY, no_labels=True)
ax.set(title="Dendrogram of the last 20 merges (Ward, 4,000 comments)", ylabel="merge distance")
save_fig("fig13_dendrogram.png")

cmp_table = pd.DataFrame({
    "method": [f"k-Means (k = {K})", f"Hierarchical, Ward (k = {K})"],
    "comments": [len(sub), len(sub)],
    "silhouette": [round(silhouette_score(Zn[sub], lab[sub]), 3), round(silhouette_score(Zn[sub], hier), 3)],
    "biggest cluster (%)": [round(100 * np.bincount(lab[sub]).max() / len(sub), 1), round(100 * hier_sizes.max() / len(sub), 1)],
    "smallest cluster": [int(np.bincount(lab[sub]).min()), int(hier_sizes.min())],
})
ari = adjusted_rand_score(lab[sub], hier)
cmp_table["agreement with the other (ARI)"] = [round(ari, 3)] * 2
cmp_table.to_csv(TAB / "clustering_comparison.csv", index=False)
cross = pd.crosstab(pd.Series(lab[sub] + 1, name="k-Means cluster").map(lambda v: f"C{v}"), pd.Series(hier + 1, name="hierarchical cluster").map(lambda v: f"H{v}"))
cross.to_csv(TAB / "hier_vs_kmeans_crosstab.csv")
print(f"Adjusted Rand index between the two methods: {ari:.3f}   (1 = same groups, 0 = no more alike than chance)")
cmp_table

cross


# ----------------------------------------------------------------------
# 9.6 Unusual observations
# ----------------------------------------------------------------------

unusual = []
def add(kind, idx_in_clean, note=""):
    r = clean.iloc[idx_in_clean]
    unusual.append({"kind": kind, "orig_id": int(r.orig_id), "label": LABELS[int(r.polarity)], "words": int(r.word_count), "text": r.text[:160], "note": note})

for i in np.where(no_words)[0]:
    add("no scored word", i)
far = np.argsort(close, kind="stable")[:8]                                    # least typical members of their k-Means cluster
for i in far:
    add("far from its k-Means centre", keep[i], f"C{lab[i] + 1}, closeness {close[i]:.2f}")
small = [c for c in range(1, hier_sizes.size + 1) if hier_sizes[c - 1] <= 0.04 * len(sub)]
small_rows = []
for c in small:
    m = hier == c - 1
    members = np.where(m)[0]
    small_rows.append({"hierarchical cluster": f"H{c}", "comments (of 4,000)": int(m.sum()), "sarcastic (%)": round(100 * yk[sub][m].mean(), 1),
                       "distinctive words": distinctive_words(Xk[sub][m], base_all)})
    add("tiny hierarchical cluster", keep[sub[members[0]]], f"H{c}")
unusual = pd.DataFrame(unusual)
unusual.to_csv(TAB / "unusual_observations.csv", index=False, encoding="utf-8")
print(f"Comments with no scored word: {int(no_words.sum())}   (share sarcastic: {100 * y[no_words].mean():.0f}%)")
print(f"Tiny hierarchical clusters (4% of the sample or less): {len(small)}")
pd.DataFrame(small_rows)

unusual.groupby("kind").head(3)[["kind", "label", "words", "text"]]


# ----------------------------------------------------------------------
# 9.7 Are there different types of sarcasm?
# ----------------------------------------------------------------------

P = Zn[yk == 1]
samp_s = np.random.default_rng(SEED).choice(len(P), 4000, replace=False)
k_choice_s, K_s = choose_k(P, range(2, 11), 5, samp_s)
km_s = KMeans(n_clusters=K_s, n_init=10, random_state=SEED).fit(P)
order_s = np.argsort(-np.bincount(km_s.labels_), kind="stable")
remap_s = np.empty(K_s, dtype=int); remap_s[order_s] = np.arange(K_s)
lab_s = remap_s[km_s.labels_]
Xs, Cs = Xk[yk == 1], Ck[yk == 1].reset_index(drop=True)
base_s = np.asarray(Xs.mean(axis=0)).ravel()
rows = []
for j in range(K_s):
    m = lab_s == j
    ex = Cs.text[np.where(m)[0][np.argmax(np.einsum("ij,j->i", P[m], km_s.cluster_centers_[order_s][j]))]]       # the most typical member
    rows.append({"group": f"S{j + 1}", "comments": int(m.sum()), "share of sarcastic (%)": round(100 * m.mean(), 1),
                 "average words": round(Cs.word_count[m].mean(), 1), "distinctive words": distinctive_words(Xs[m], base_s), "most typical comment": ex[:110]})
types = pd.DataFrame(rows)
types.to_csv(TAB / "sarcasm_types.csv", index=False, encoding="utf-8")
print(f"Sarcastic comments only: chosen k = {K_s}, silhouette {k_choice_s.set_index('k').silhouette[K_s]:.3f}")
types


# ----------------------------------------------------------------------
# 9.8 Answers to the six clustering questions
# ----------------------------------------------------------------------

big, small_c = profiles.iloc[0], profiles.sort_values("comments").iloc[0]
spread = profiles["sarcastic (%)"]
answers = [
    f"1. How many clusters? k-Means gave {K} clusters (sizes {', '.join(f'{v:,}' for v in profiles.comments)}). Ward cut at {K} gave {hier_sizes.size} clusters on a 4,000-comment sample.",
    f"2. Why {K}? The elbow and silhouette show no best k (silhouette only rises slowly, from {k_choice.silhouette.iloc[0]} at k = 2 to {k_choice.silhouette.iloc[-1]} at k = 12). Stability is the one criterion that separates the choices: of k = 3 to 10, k = {K} changes least between five random starts (mean ARI {k_choice.set_index('k').loc[K, STAB]:.2f}).",
    f"3. Meaningful? Only weakly. The silhouette is {sil_all:.3f} (0.5 would be clear groups) and the groups share {100 * explained:.1f}% of the variation. The sarcastic share still differs between clusters ({spread.min():.0f}% to {spread.max():.0f}%, chi-square p = {p_cluster_label:.1g}), so the effect is real but small. The clusters are topics and styles (see the word lists), not 'sarcastic' and 'not sarcastic'.",
    f"4. Which attributes distinguish them? Words, mainly: each cluster is led by a different group of function and topic words (table in 9.3). Length differs little ({profiles['average words'].min():.1f} to {profiles['average words'].max():.1f} words on average).",
    f"5. Do the algorithms agree? No. The adjusted Rand index between k-Means and Ward is {ari:.2f}, and Ward leaves {100 * hier_sizes.max() / len(sub):.0f}% of the sample in one cluster.",
    f"6. Unusual observations? {int(no_words.sum())} comments have no scored word, and Ward splits off {len(small)} small groups (table 9.6). The least typical k-Means members are mostly very short comments, many in what looks like regional dialect.",
]
print("\n\n".join(answers))


# ----------------------------------------------------------------------
# 10.1 Set-up
# ----------------------------------------------------------------------

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import cross_validate
from sklearn.tree import export_text

texts_test, y_test = clean.text_nopunct.values[idx_test], y[idx_test]
X_test = vec_tr.transform(texts_test)
S_train, S_test = clean.loc[idx_train, style_cols].values, clean.loc[idx_test, style_cols].values
print(f"Train: {X_train.shape[0]:,} comments, {X_train.shape[1]:,} words   |   Test: {X_test.shape[0]:,} comments (locked until the final step below)")


# ----------------------------------------------------------------------
# 10.2 Choosing settings with cross-validation (training set only)
# ----------------------------------------------------------------------

from sklearn.base import clone
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
def depth_name(d, leaf): return f"max depth = {'no limit' if d is None else d}, min leaf = {leaf}"
make_tree = lambda d, leaf: DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, random_state=SEED)
grid = {
    "Naive Bayes (words)":            ([(f"alpha = {a}", MultinomialNB(alpha=a)) for a in [0.05, 0.1, 0.3, 0.5, 1.0]], X_train, X_test),
    "Decision Tree (words)":          ([(depth_name(d, l), make_tree(d, l)) for d, l in [(10, 1), (40, 1), (None, 1), (None, 20)]], X_train, X_test),
    "Decision Tree (style features)": ([(depth_name(d, l), make_tree(d, l)) for d, l in [(3, 1), (5, 1), (8, 1), (None, 20)]], S_train, S_test),
}
rows = []
for name, (options, Xa, _) in grid.items():
    for label, est in options:
        r = cross_validate(est, Xa, y_train, cv=skf, scoring=["accuracy", "f1"])
        rows.append({"model": name, "setting": label, "CV accuracy": round(r["test_accuracy"].mean(), 4), "CV F1": round(r["test_f1"].mean(), 4)})
cv_table = pd.DataFrame(rows)
cv_table["best"] = cv_table.groupby("model")["CV accuracy"].transform("max") == cv_table["CV accuracy"]
cv_table.to_csv(TAB / "classifier_cv.csv", index=False)
cv_table


# ----------------------------------------------------------------------
# 10.3 The final test: one evaluation for each model
# ----------------------------------------------------------------------

best = cv_table[cv_table.best].drop_duplicates("model").set_index("model")["setting"]
models = {}
for name, (options, Xa, Xb) in grid.items():
    est = dict(options)[best[name]]
    models[name] = (clone(est).fit(Xa, y_train), Xb)
pred = {name: m.predict(Xb) for name, (m, Xb) in models.items()}

rows, per_class, cms = [], [], {}
for name, p in pred.items():
    pr, rc, f1, _ = precision_recall_fscore_support(y_test, p, labels=[0, 1])
    acc = accuracy_score(y_test, p)
    ci = 1.96 * np.sqrt(acc * (1 - acc) / len(y_test))
    rows.append({"model": name, "setting": best[name], "accuracy": round(acc, 3), "95% margin": round(ci, 3), "precision (sarcastic)": round(pr[1], 3),
                 "recall (sarcastic)": round(rc[1], 3), "F1 (sarcastic)": round(f1[1], 3), "macro F1": round(f1.mean(), 3)})
    for k in (0, 1):
        per_class.append({"model": name, "class": LABELS[k], "precision": round(pr[k], 3), "recall": round(rc[k], 3), "F1": round(f1[k], 3), "test comments": int((y_test == k).sum())})
    cms[name] = confusion_matrix(y_test, p, labels=[0, 1])
results = pd.DataFrame(rows)
results.loc[len(results)] = ["Random guess (reference)", "-", 0.5, np.nan, 0.5, 0.5, 0.5, 0.5]
results.to_csv(TAB / "classifier_test_results.csv", index=False)
per_class = pd.DataFrame(per_class)
per_class.to_csv(TAB / "classifier_per_class.csv", index=False)
results

per_class

fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
names = ["Not sarcastic", "Sarcastic"]
for ax, (name, cm) in zip(axes, cms.items()):
    pct = cm / cm.sum(axis=1, keepdims=True)
    sns.heatmap(pct, annot=[[f"{cm[i, j]:,}\n({100 * pct[i, j]:.0f}%)" for j in range(2)] for i in range(2)], fmt="", cmap="Greens", vmin=0, vmax=1,
                cbar=False, xticklabels=names, yticklabels=names, ax=ax)
    ax.set(title=name, xlabel="predicted", ylabel="actual")
save_fig("fig14_confusion_matrices.png")


# ----------------------------------------------------------------------
# 10.4 Which class is easiest and which is hardest?
# ----------------------------------------------------------------------

nb_name, tr_name, st_name = list(models)
pc_nb_n, pc_nb_s = per_class.set_index(["model", "class"]).F1[(nb_name, "Not sarcastic")], per_class.set_index(["model", "class"]).F1[(nb_name, "Sarcastic")]
f1_by_class = per_class.pivot(index="model", columns="class", values="F1").loc[list(models)]
f1_by_class["difference (not sarcastic - sarcastic)"] = (f1_by_class["Not sarcastic"] - f1_by_class["Sarcastic"]).round(3)
rc_by_class = per_class.pivot(index="model", columns="class", values="recall").loc[list(models)]
tn, fp, fn, tp = cms[nb_name].ravel()
print(f"Naive Bayes: of {tn + fp:,} normal comments, {fp:,} were wrongly called sarcastic ({100 * fp / (tn + fp):.0f}%); of {fn + tp:,} sarcastic comments, {fn:,} were missed ({100 * fn / (fn + tp):.0f}%).")
print(f"Test-set margin of error on an accuracy of 71%: about +/- {100 * 1.96 * np.sqrt(0.71 * 0.29 / len(y_test)):.1f} points")
f1_by_class


# ----------------------------------------------------------------------
# 10.5 What did the models learn?
# ----------------------------------------------------------------------

nb = models[nb_name][0]
ratio = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
common = np.asarray((X_train > 0).sum(axis=0)).ravel() >= 20
idx_words = np.where(common)[0]
sar_idx = idx_words[np.argsort(-ratio[idx_words], kind="stable")[:15]]
not_idx = idx_words[np.argsort(ratio[idx_words], kind="stable")[:15]]
nb_words = pd.DataFrame({"rank": range(1, 16),
                         "points to sarcastic": terms_tr[sar_idx], "ratio (x)": np.exp(ratio[sar_idx]).round(1),
                         "points to not sarcastic": terms_tr[not_idx], "ratio (x) ": np.exp(-ratio[not_idx]).round(1)})
nb_words.to_csv(TAB / "nb_top_words.csv", index=False, encoding="utf-8")
nb_words

tree_w = models[tr_name][0]
imp = pd.Series(tree_w.feature_importances_, index=terms_tr).sort_values(ascending=False, kind="stable")
print(f"The word tree (depth {tree_w.get_depth()}, {tree_w.get_n_leaves():,} leaves) uses {int((tree_w.feature_importances_ > 0).sum())} of {len(terms_tr):,} words. Ten most important:")
print(imp.head(10).round(3).to_string())
print()
print("First three levels of the tree (a word weight <= 0.0 means the word is absent):")
print(export_text(DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(X_train, y_train), feature_names=list(terms_tr), decimals=2))


# ----------------------------------------------------------------------
# 10.6 Where does the best model go wrong?
# ----------------------------------------------------------------------

wc_test = clean.word_count.values[idx_test]
bins = pd.cut(wc_test, [0, 3, 6, 10, 20, 1000], labels=["1-3", "4-6", "7-10", "11-20", "21+"])
ok = pred[nb_name] == y_test
by_len = pd.DataFrame({"words in comment": bins, "correct": ok}).groupby("words in comment", observed=True).agg(comments=("correct", "size"), accuracy=("correct", "mean")).reset_index()
by_len["accuracy"] = by_len.accuracy.round(3)
by_len.to_csv(TAB / "accuracy_by_length.csv", index=False)

fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.bar(by_len["words in comment"].astype(str), by_len.accuracy, color=GREEN)
ax.axhline(0.5, color=RED, ls="--", label="random guess"); ax.set_ylim(0.4, 0.9)
for i, (a, n) in enumerate(zip(by_len.accuracy, by_len.comments)):
    ax.text(i, a + 0.01, f"{a:.2f}\n(n={n:,})", ha="center", fontsize=8)
ax.set(title="Naive Bayes accuracy by comment length (test set)", xlabel="words in comment", ylabel="accuracy"); ax.legend(loc="upper left")
save_fig("fig15_accuracy_by_length.png")
by_len

prob = nb.predict_proba(X_test)[:, 1]
wrong = np.where(~ok)[0]
err_rows = []
for kind, want in [("called sarcastic with high confidence, actually not", 0), ("called not sarcastic with high confidence, actually sarcastic", 1)]:
    cand = wrong[y_test[wrong] == want]
    top = cand[np.argsort(-np.abs(prob[cand] - 0.5), kind="stable")[:4]]
    for i in top:
        err_rows.append({"mistake": kind, "P(sarcastic)": round(float(prob[i]), 3), "words": int(wc_test[i]), "text": clean.text.values[idx_test][i][:140]})
errors = pd.DataFrame(err_rows)
errors.to_csv(TAB / "classifier_errors.csv", index=False, encoding="utf-8")
errors


# ----------------------------------------------------------------------
# 10.7 What we learned in Part 3
# ----------------------------------------------------------------------

r = results.set_index("model")
nbr, trr, str_ = r.loc[nb_name], r.loc[tr_name], r.loc[st_name]
rc = per_class.set_index(["model", "class"]).recall
top_c = profiles.loc[spread.idxmax()]
findings3 = [
    f"1. Clustering finds no strong groups: k-Means (k = {K}) has a silhouette of {sil_all:.3f} and the clusters explain only {100 * explained:.1f}% of the variation. On the map the comments are one cloud, and sarcastic and normal comments overlap completely.",
    f"2. The elbow and silhouette show no best k, so we chose k by stability: of k = 3 to 10, k = {K} gives the most repeatable groups over five random starts. Finer groupings (k = 6 and up) change a lot with the random start.",
    f"3. The clusters are styles of writing, not the label. The sarcastic share differs a little between clusters ({spread.min():.0f}% to {spread.max():.0f}%, p = {p_cluster_label:.1g}). The most sarcastic cluster ({top_c['cluster']}, {top_c['sarcastic (%)']:.0f}% sarcastic) is led by question words ({top_c['most distinctive words']}), which fits rhetorical questions as a common form of sarcasm. This is our reading, and the difference is small.",
    f"4. k-Means and Ward disagree (adjusted Rand index {ari:.2f}), and Ward leaves {100 * hier_sizes.max() / len(sub):.0f}% of its sample in one cluster. Both methods say the same thing in the end: the data has no clear cluster structure. Clustering only the sarcastic comments gives the same three groups again, so there are no separate 'types' of sarcasm.",
    f"5. On the locked test set, Naive Bayes reaches {nbr.accuracy:.1%} accuracy (F1 {nbr['F1 (sarcastic)']:.3f}, margin of error about +/- {100 * nbr['95% margin']:.1f} points), the Decision Tree on words {trr.accuracy:.1%}, and the Decision Tree on style features only {str_.accuracy:.1%}. Random guessing gives 50%. The published Ben-Sarc baseline with Naive Bayes is about 72%, so we are in the same range.",
    f"6. What a comment says matters more than how it is written: words give {100 * (nbr.accuracy - str_.accuracy):.0f} percentage points more than length and punctuation alone. Naive Bayes also beats the word tree by {100 * (nbr.accuracy - trr.accuracy):.0f} points. The tree that won cross-validation had to grow {tree_w.get_depth():,} levels deep with {tree_w.get_n_leaves():,} leaves, so it memorises single comments, whereas Naive Bayes adds up small pieces of evidence from every word.",
    f"7. No class is clearly easier for the best model: Naive Bayes has F1 {pc_nb_n:.3f} for normal and {pc_nb_s:.3f} for sarcastic comments, and it calls {100 * fp / (tn + fp):.0f}% of normal comments sarcastic and misses {100 * fn / (fn + tp):.0f}% of sarcastic ones. Only the style-feature tree separates them: it finds {100 * rc[(st_name, 'Sarcastic')]:.0f}% of sarcastic but {100 * rc[(st_name, 'Not sarcastic')]:.0f}% of normal comments, so sarcastic is harder when only style is available.",
    f"8. Longer comments are easier: accuracy is {by_len.accuracy.iloc[0]:.2f} for 1-3 words (only {int(by_len.comments.iloc[0])} comments, so this bar is rough) and {by_len.accuracy.iloc[-1]:.2f} for 21+ words. A likely reason is that with more words there is more evidence to add up.",
    f"9. The confident mistakes (table 10.6) show what Naive Bayes really learns, which is topic and register more than irony. Slang insults in a sincere comment look sarcastic to it, and a serious-sounding religious or sports sentence looks sincere even when it is sarcastic.",
]
print("\n\n".join(findings3))


# ----------------------------------------------------------------------
# Next: Part 4
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# Part 4: association rules, evaluation and findings
# ----------------------------------------------------------------------

import itertools
from collections import defaultdict

def apriori(X, min_support, max_len):
    # X: yes/no table (rows = comments, columns = items). Returns {itemset: number of comments containing all its items}.
    n = X.shape[0]; XT = np.ascontiguousarray(X.T); min_count = int(np.ceil(min_support * n))
    freq, level = {}, []
    for i in range(XT.shape[0]):                                   # step 1: single items that are frequent enough
        k = int(XT[i].sum())
        if k >= min_count: freq[(i,)] = k; level.append((i,))
    size = 1
    while level and size < max_len:                                # step 2: grow the sets one item at a time
        groups = defaultdict(list)
        for itemset in level: groups[itemset[:-1]].append(itemset[-1])
        have, nxt = set(level), []
        for prefix, lasts in groups.items():
            for a, b in itertools.combinations(lasts, 2):          # join two sets that share all but the last item
                cand = prefix + (a, b)
                if all(cand[:j] + cand[j + 1:] in have for j in range(len(cand) - 2)):     # prune: every smaller piece must be frequent
                    m = XT[cand[0]].copy()
                    for j in cand[1:]: m &= XT[j]
                    k = int(m.sum())
                    if k >= min_count: freq[cand] = k; nxt.append(cand)
        level, size = nxt, size + 1
    return freq

def make_rules(freq, n, names, min_conf=0.0):
    out = []
    for items, cnt in freq.items():
        if len(items) < 2: continue
        for j in range(len(items)):                                # every item of the set can be the 'then' part
            ant, cons = items[:j] + items[j + 1:], items[j]
            conf = cnt / freq[ant]
            if conf >= min_conf:
                out.append({"if": " + ".join(names[i] for i in ant), "then": names[cons], "support": cnt / n, "confidence": conf,
                            "lift": conf / (freq[(cons,)] / n), "count": cnt, "ant": ant, "cons": cons})
    return pd.DataFrame(out)

def score_rules(rules, Xt):
    # the same three numbers measured on other comments (here: the locked test part)
    n = len(Xt); XT = np.ascontiguousarray(Xt.T); res = []
    for ant, cons in zip(rules.ant, rules.cons):
        m = XT[ant[0]].copy()
        for j in ant[1:]: m &= XT[j]
        a, both, c = int(m.sum()), int((m & XT[cons]).sum()), int(XT[cons].sum())
        conf = both / a if a else np.nan
        res.append((both / n, conf, conf / (c / n) if a else np.nan))
    return pd.DataFrame(res, columns=["test support", "test confidence", "test lift"], index=rules.index)

LABEL_ITEMS = ["SARCASTIC", "NOT SARCASTIC"]
n_train = len(idx_train)
print("Apriori helpers ready. Training comments:", f"{n_train:,}")


# ----------------------------------------------------------------------
# 11.1 Rules from the style of a comment
# ----------------------------------------------------------------------

q_short, q_long = clean.word_count.iloc[idx_train].quantile([1 / 3, 2 / 3])
def style_items(rows):
    return pd.DataFrame({
        "Bangla full stop": rows.has_danda.values == 1, "question mark": rows.has_question.values == 1, "exclamation mark": rows.has_exclaim.values == 1,
        f"short (<= {q_short:.0f} words)": rows.word_count.values <= q_short,
        f"medium ({q_short + 1:.0f}-{q_long:.0f} words)": (rows.word_count.values > q_short) & (rows.word_count.values <= q_long),
        f"long ({q_long + 1:.0f}+ words)": rows.word_count.values > q_long,
        "SARCASTIC": rows.polarity.values == 1, "NOT SARCASTIC": rows.polarity.values == 0})
S_items_tr, S_items_te = style_items(clean.iloc[idx_train]), style_items(clean.iloc[idx_test])
style_names = list(S_items_tr.columns)

freq_s = apriori(S_items_tr.values, 0.02, 3)
rules_s = make_rules(freq_s, n_train, style_names)
is_label_rule = rules_s["then"].isin(LABEL_ITEMS) & ~rules_s["if"].str.contains("SARCASTIC")
style_label = rules_s[is_label_rule].copy()
style_label = style_label.join(score_rules(style_label, S_items_te.values)).sort_values(["lift", "support"], ascending=False, kind="stable")
style_other = rules_s[~rules_s["then"].isin(LABEL_ITEMS) & ~rules_s["if"].str.contains("SARCASTIC")].copy()
style_other = style_other.join(score_rules(style_other, S_items_te.values)).sort_values(["lift", "support"], ascending=False, kind="stable")

cols = ["if", "then", "support", "confidence", "lift", "test confidence", "test lift"]
show = lambda t, n=8: t[cols].head(n).assign(support=lambda d: (100 * d.support).round(1)).round({"confidence": 3, "lift": 2, "test confidence": 3, "test lift": 2}).rename(columns={"support": "support (%)"}).reset_index(drop=True)
style_label[cols].to_csv(TAB / "assoc_style_label_rules.csv", index=False)
style_other[cols].to_csv(TAB / "assoc_style_other_rules.csv", index=False)
print(f"Frequent item sets: {len(freq_s)}   rules: {len(rules_s)}   rules that predict the label: {len(style_label)}")
show(style_label, 8)

show(style_other, 5)


# ----------------------------------------------------------------------
# 11.2 Rules from the words
# ----------------------------------------------------------------------

cvw = CountVectorizer(token_pattern=TOKEN, lowercase=False, binary=True, min_df=int(0.005 * n_train))
W_tr = cvw.fit_transform(texts_train).toarray().astype(bool)
W_te = cvw.transform(texts_test).toarray().astype(bool)
word_names = list(cvw.get_feature_names_out())
all_names = word_names + LABEL_ITEMS
Xw_tr = np.column_stack([W_tr, y_train == 1, y_train == 0])
Xw_te = np.column_stack([W_te, y_test == 1, y_test == 0])

freq_w = apriori(Xw_tr, 0.005, 2)
rules_w = make_rules(freq_w, n_train, all_names)
is_word_if = ~rules_w["if"].isin(LABEL_ITEMS)
word_label = rules_w[is_word_if & rules_w["then"].isin(LABEL_ITEMS)].copy()
word_label = word_label.join(score_rules(word_label, Xw_te)).sort_values(["lift", "support", "if"], ascending=[False, False, True], kind="stable")
word_word = rules_w[is_word_if & ~rules_w["then"].isin(LABEL_ITEMS)].copy()
print(f"Words used as items: {len(word_names)}   frequent sets: {len(freq_w):,}   word->label rules: {len(word_label)}   word->word rules: {len(word_word):,}")
word_label[["if", "then", "support", "confidence", "lift", "test support", "test confidence", "test lift"]].to_csv(TAB / "assoc_word_label_rules.csv", index=False, encoding="utf-8")
print(f"Share of word->label rules with lift above 1.5 or below 0.67: {100 * ((word_label.lift > 1.5) | (word_label.lift < 1 / 1.5)).mean():.0f}%")

top_sar = word_label[word_label["then"] == "SARCASTIC"].head(10)
top_not = word_label[word_label["then"] == "NOT SARCASTIC"].head(10)
pd.concat([show(top_sar, 10).assign(**{"points to": "sarcastic"}), show(top_not, 10).assign(**{"points to": "not sarcastic"})]).reset_index(drop=True)


# ----------------------------------------------------------------------
# 11.3 Do the rules hold on new comments?
# ----------------------------------------------------------------------

CONF_MIN = 0.70
chosen = word_label[word_label.confidence >= CONF_MIN].copy()
chosen["class"] = np.where(chosen["then"] == "SARCASTIC", "sarcastic", "not sarcastic")
hold = pd.DataFrame({
    "rules": chosen.groupby("class").size(),
    "average confidence, training": chosen.groupby("class").confidence.mean().round(3),
    "average confidence, test": chosen.groupby("class")["test confidence"].mean().round(3),
    "still above 50% on test": chosen.groupby("class").apply(lambda d: int((d["test confidence"] > 0.5).sum()), include_groups=False),
    "still 65% or more on test": chosen.groupby("class").apply(lambda d: int((d["test confidence"] >= 0.65).sum()), include_groups=False),
})
hold.loc["all"] = [len(chosen), round(chosen.confidence.mean(), 3), round(chosen["test confidence"].mean(), 3),
                   int((chosen["test confidence"] > 0.5).sum()), int((chosen["test confidence"] >= 0.65).sum())]
hold = hold.astype({"rules": int, "still above 50% on test": int, "still 65% or more on test": int})
hold.to_csv(TAB / "assoc_rules_holdout.csv")
hold

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for cls, col in [("SARCASTIC", RED), ("NOT SARCASTIC", GREEN)]:
    d = word_label[word_label["then"] == cls]
    axes[0].scatter(100 * d.support, d.confidence, s=14, alpha=0.6, color=col, label=f"then {cls.lower()}")
axes[0].axhline(0.5, color=GREY, ls=":"); axes[0].axhline(CONF_MIN, color=GREY, ls="--"); axes[0].text(10.9, CONF_MIN + 0.015, "70% = chosen rules", color=GREY, fontsize=8, ha="right")
axes[0].set(title="All word rules: support vs confidence", xlabel="support (% of comments)", ylabel="confidence"); axes[0].legend(fontsize=8, loc="lower right")
for cls, col in [("SARCASTIC", RED), ("NOT SARCASTIC", GREEN)]:
    d = chosen[chosen["then"] == cls]
    axes[1].scatter(d.confidence, d["test confidence"], s=26, alpha=0.8, color=col, label=cls.lower())
axes[1].plot([0.5, 0.9], [0.5, 0.9], color=GREY, ls="--", label="same on test"); axes[1].axhline(0.5, color=GREY, ls=":")
axes[1].set(title=f"The {len(chosen)} chosen rules: training vs test confidence", xlabel="confidence on training comments", ylabel="confidence on test comments"); axes[1].legend(fontsize=8)
save_fig("fig16_association_rules.png")


# ----------------------------------------------------------------------
# 11.4 Which words travel together?
# ----------------------------------------------------------------------

word_word = word_word.join(score_rules(word_word, Xw_te))
colloc = word_word[(word_word.confidence >= 0.30) & (word_word.lift >= 5)].copy()
colloc["pair"] = [" | ".join(sorted([a, b])) for a, b in zip(colloc["if"], colloc["then"])]
colloc = colloc.sort_values(["confidence", "lift", "if"], ascending=[False, False, True], kind="stable").drop_duplicates("pair").sort_values(["lift", "support", "if"], ascending=[False, False, True], kind="stable")
colloc[cols].to_csv(TAB / "assoc_word_collocations.csv", index=False, encoding="utf-8")
print(f"Word pairs with confidence >= 30% and lift >= 5: {len(colloc)}")
show(colloc, 12)


# ----------------------------------------------------------------------
# 11.5 Using the rules as a classifier
# ----------------------------------------------------------------------

class_of = {"SARCASTIC": 1, "NOT SARCASTIC": 0}
rule_pred = np.full(len(y_test), -1)
for _, r_ in chosen.sort_values(["confidence", "if"], ascending=[True, True], kind="stable").iterrows():     # weakest first, so the strongest rule has the last word
    rule_pred[W_te[:, r_.ant[0]]] = class_of[r_["then"]]
fired = rule_pred != -1
nb_pred = pred[nb_name]
rule_table = pd.DataFrame({
    "measure": ["test comments", "comments where a rule fires", "coverage (%)", "rule accuracy where it fires (%)",
                "Naive Bayes accuracy on those same comments (%)", "Naive Bayes accuracy on all comments (%)"],
    "value": [len(y_test), int(fired.sum()), round(100 * fired.mean(), 1), round(100 * (rule_pred[fired] == y_test[fired]).mean(), 1),
              round(100 * (nb_pred[fired] == y_test[fired]).mean(), 1), round(100 * (nb_pred == y_test).mean(), 1)]})
rule_table.to_csv(TAB / "assoc_rule_classifier.csv", index=False)
rule_cov, rule_acc = fired.mean(), (rule_pred[fired] == y_test[fired]).mean()
rule_table


# ----------------------------------------------------------------------
# 11.6 Frequent, reliable, interesting, useful?
# ----------------------------------------------------------------------

FREQ_MIN, REL_MIN, LIFT_MIN, COVER_MIN = 0.02, 0.65, 1.3, 0.005
pick = pd.concat([
    style_label.head(1), style_label[style_label["if"] == "Bangla full stop"].head(1), style_label[style_label["then"] == "SARCASTIC"].head(1),
    chosen[chosen["then"] == "NOT SARCASTIC"].sort_values(["lift", "support", "if"], ascending=[False, False, True], kind="stable").head(3),
    chosen[chosen["then"] == "SARCASTIC"].sort_values(["lift", "support", "if"], ascending=[False, False, True], kind="stable").head(3),
    chosen[chosen["if"] == "সাকিব"]])
pick = pick.drop_duplicates(["if", "then"]).reset_index(drop=True)
yn = lambda b: "yes" if b else "no"
assess = pd.DataFrame({
    "rule": pick["if"].values + "  ->  " + pick["then"].values,
    "support (%)": (100 * pick.support).round(1).values, "confidence": pick.confidence.round(3).values, "lift": pick.lift.round(2).values,
    "test confidence": pick["test confidence"].round(3).values, "test lift": pick["test lift"].round(2).values,
    "frequent": [yn(v >= FREQ_MIN) for v in pick.support],
    "reliable": [yn(v >= REL_MIN) for v in pick["test confidence"]],
    "interesting": [yn(v >= LIFT_MIN or v <= 1 / LIFT_MIN) for v in pick["test lift"]],
})
assess["useful"] = [yn(r_ == "yes" and i_ == "yes" and s_ >= COVER_MIN) for r_, i_, s_ in zip(assess.reliable, assess.interesting, pick["test support"])]
assess.to_csv(TAB / "assoc_rule_assessment.csv", index=False, encoding="utf-8")
assess


# ----------------------------------------------------------------------
# 12. Evaluation and comparison of the methods
# ----------------------------------------------------------------------

use2 = usefulness.set_index(["data", "measure"])
nbr, trr, str_ = results.set_index("model").loc[nb_name], results.set_index("model").loc[tr_name], results.set_index("model").loc[st_name]
comparison = pd.DataFrame([
    ["Clustering", f"k-Means (k = {K})", f"silhouette {cmp_table.silhouette[0]}, biggest cluster {100 * np.bincount(lab).max() / len(lab):.0f}%, clusters share {100 * explained:.1f}% of variation", "Weak structure: groups are writing styles (questions, negations), not the label"],
    ["Clustering", f"Hierarchical, Ward (k = {K})", f"silhouette {cmp_table.silhouette[1]}, biggest cluster {cmp_table['biggest cluster (%)'][1]}%, agreement with k-Means (ARI) {ari:.2f}", "Even weaker; leaves one huge group and a few small ones"],
    ["Similarity", "TF-IDF + cosine", f"10 nearest neighbours share the label {use2.loc[('A', 'cosine'), 'same-label neighbours (%)']}% of the time", "Similar words only weakly point to the same label"],
    ["Similarity", "Manhattan on TF-IDF", f"{use2.loc[('A', 'manhattan'), 'same-label neighbours (%)']}% same label; neighbours average {use2.loc[('A', 'manhattan'), 'average words of neighbours']} words", "Biased to very short comments"],
    ["Classification", nb_name, f"accuracy {nbr.accuracy:.1%}, F1 {nbr['F1 (sarcastic)']:.3f}", "Best predictor; reads topic and register from the words"],
    ["Classification", tr_name, f"accuracy {trr.accuracy:.1%}, F1 {trr['F1 (sarcastic)']:.3f}", "Memorises single comments (very deep tree)"],
    ["Classification", st_name, f"accuracy {str_.accuracy:.1%}, F1 {str_['F1 (sarcastic)']:.3f}", "Style alone is barely better than guessing"],
    ["Association rules", "word -> label rules (confidence >= 70%)", f"{len(chosen)} rules; test confidence {chosen['test confidence'].mean():.0%} (training {chosen.confidence.mean():.0%}); cover {100 * rule_cov:.0f}% of comments; accuracy where they fire {100 * rule_acc:.0f}%", "Explainable and fairly accurate, but speak for only about a quarter of comments"],
    ["Association rules", "style rules (support >= 2%)", f"best lift {style_label.lift.max():.2f}, test lift {style_label.sort_values('lift').iloc[-1]['test lift']:.2f}", "Frequent but nearly useless for the label"],
], columns=["technique", "method", "result", "interpretation"])
comparison.to_csv(TAB / "method_comparison.csv", index=False)
comparison


# ----------------------------------------------------------------------
# 13.1 Interesting findings
# ----------------------------------------------------------------------

nb_words_tbl = pd.read_csv(TAB / "nb_top_words.csv", encoding="utf-8")
allah = word_label[(word_label["if"] == "আল্লাহ") & (word_label["then"] == "NOT SARCASTIC")].iloc[0]
rates_d = rates.loc["Bangla full stop"]
findings = [
    ("The file order and the id column leak the label",
     f"The file is sorted by label, and all {len(top_ids):,} comments with id 27,243 or more are sarcastic. A tree that sees only the id reaches {acc_id:.0%} accuracy (guessing: 50%).",
     "quality_issues.csv, fig2_id_leakage.png", "The corpus was probably assembled in batches per label. Any model that sees the id or the original order would look better than it is."),
    ("Style is a weak signal",
     f"A Bangla full stop appears in {rates_d['Not sarcastic']:.0f}% of normal comments but only {rates_d['Sarcastic']:.0f}% of sarcastic ones, and the strongest style correlation with the label is 0.10. A tree on style features alone reaches {str_.accuracy:.1%}.",
     "punctuation_rates.csv, correlations.csv, classifier_test_results.csv", "Sarcastic comments less often end in a full stop and use ! and commas a little more, but how a comment is written says little about whether it is sarcastic."),
    ("The words carry the signal",
     f"Naive Bayes on words reaches {nbr.accuracy:.1%} on the locked test set, {100 * (nbr.accuracy - str_.accuracy):.0f} points above style alone. Its strongest words for sarcasm are slang and everyday items (গাঞ্জা/গাঁজা, ছাগলের, বিচি, লুঙ্গি, প্যান্ট) and for normal comments religion, Palestine/Israel, cricket and good wishes (ইসলামের, ফিলিস্তিন, ক্রিকেটে, শুভ).",
     "classifier_test_results.csv, nb_top_words.csv, top_words_*.csv", "The model mostly learns topic and register: serious subjects are sincere, casual and mocking everyday talk is sarcastic. We cannot separate topic from sarcasm because the data has no source-page column."),
    ("No clear groups exist",
     f"k-Means (k = {K}) has a silhouette of {sil_all:.3f}, the clusters share only {100 * explained:.1f}% of the variation, and Ward disagrees with it (ARI {ari:.2f}). Sarcastic and normal comments overlap fully on the map.",
     "cluster_choice_k.csv, fig11_choose_k.png, fig12_cluster_map.png, clustering_comparison.csv", "Sarcasm is not a topic that forms its own cloud of comments. The biggest differences between comments are in wording style (questions, negations), and sarcasm cuts across them."),
    ("A set of cue words is reliable: religion and good wishes mean sincere, everyday talk means sarcastic",
     f"{len(chosen)} word rules reach 70% confidence on training data and hold on test data (average {chosen['test confidence'].mean():.0%}). For example {{আল্লাহ}} -> not sarcastic has support {100 * allah.support:.1f}%, confidence {allah.confidence:.0%}, lift {allah.lift:.2f}, and {allah['test confidence']:.0%} on test comments. Together the rules fire on {100 * rule_cov:.0f}% of test comments and are right {100 * rule_acc:.0f}% of the time there (Naive Bayes: {rule_table.value[4]:.0f}% on the same comments).",
     "assoc_word_label_rules.csv, assoc_rule_assessment.csv, assoc_rule_classifier.csv, fig16_association_rules.png", "Mentions of Allah or good wishes are a strong sign of a sincere comment. Each cue is rare, but together they cover a quarter of the comments, and the other three quarters contain no strong cue."),
    ("Rules selected on one sample held on the next, but single rules wobble",
     f"The {len(chosen)} chosen rules had an average confidence of {chosen.confidence.mean():.0%} on training data and {chosen['test confidence'].mean():.0%} on test data, and {int((chosen['test confidence'] >= 0.65).sum())} of them still reach 65%. Individual rules move by up to {100 * (chosen.confidence - chosen['test confidence']).abs().max():.0f} points.",
     "assoc_rules_holdout.csv, fig16_association_rules.png", "A high bar (70% for words in at least 100 comments) is far above chance, so the group of rules is genuine. Each single rule rests on about 100 comments, so its exact confidence is uncertain by about 8 points."),
    ("Similar words only weakly point to the same label",
     f"The 10 nearest neighbours of a comment share its label {use2.loc[('A', 'cosine'), 'same-label neighbours (%)']}% of the time with cosine similarity (guessing: 50%). On unit-length TF-IDF cosine and Euclidean agree on every neighbour, and Manhattan prefers short comments.",
     "similarity_usefulness.csv, similarity_agreement.csv, fig10_similarity_measures.png", "Most comments share no word with a random other comment, so neighbours are weak evidence. Cosine is the standard choice for text because it ignores length."),
    ("Shrinking the feature table does not help",
     f"Chi-square keeps Naive Bayes F1 at {k_table['mean F1'].iloc[-1]:.2f} only when thousands of words are kept, and 100 SVD components keep just {100 * cum_var[N_COMP - 1]:.0f}% of the variation.",
     "chi2_k_vs_f1.csv, svd_variance.csv", "Language has a long tail of words that each add a little. There are no few big directions to compress to, so reduction mainly saves time."),
    ("Association rules find real Bangladeshi phrases",
     "Word -> word rules recover সাকিব আল হাসান (the cricketer), প্রথম আলো (the newspaper) and যদি/তাহলে (if/then) with lifts from about 20 to over 100.",
     "assoc_word_collocations.csv", "The method works, but high lift only means that words are almost never used apart, not that the rule helps with sarcasm."),
]
findings_table = pd.DataFrame(findings, columns=["finding", "observation", "evidence", "interpretation"])
findings_table.insert(0, "no.", range(1, len(findings_table) + 1))
findings_table.to_csv(TAB / "final_findings.csv", index=False, encoding="utf-8")
for no, f_, o_, e_, i_ in findings_table.itertuples(index=False):
    print(f"{no}. {f_.upper()}\n   Observation: {o_}\n   Evidence: {e_}\n   Interpretation: {i_}\n")


# ----------------------------------------------------------------------
# 13.3 Answers to the research questions
# ----------------------------------------------------------------------

n_sig = int((chi_p < 0.05).sum())
rq = [
    ("RQ1  What are the major patterns present in the dataset?",
     f"(a) The corpus is balanced but its file order and id leak the label. (b) Sarcastic comments are slightly less formal in punctuation (Bangla full stop {rates_d['Sarcastic']:.0f}% vs {rates_d['Not sarcastic']:.0f}%) but style differences are small. (c) Words matter: sarcasm leans to colloquial, everyday and mocking talk; sincere comments lean to religion, good wishes, public affairs and cricket. (d) Comments form one cloud with no clear groups."),
    ("RQ2  Which attributes appear to be most informative?",
     f"Words, by far. {n_sig:,} of {len(terms_tr):,} words pass the chi-square test, and Naive Bayes on words reaches {nbr.accuracy:.1%} against {str_.accuracy:.1%} for the six style features. Among the style features, the Bangla full stop and average word length are the strongest, but weakly (|correlation| at most 0.10). The id is highly informative but must never be used because it is a leak."),
    ("RQ3  What meaningful groups or classes can be identified?",
     f"Classes: sarcastic and not sarcastic can be separated about 71% of the time, which is far above chance but far from perfect. Groups: clustering gives only weak, style-based groups (a general group, a negation/ability group, a question group) with a silhouette of {sil_all:.3f}, and no separate 'types' of sarcasm."),
    ("RQ4  Which mining method provides the most useful insight, and why?",
     f"Naive Bayes for prediction ({nbr.accuracy:.1%}), because it adds up weak evidence from thousands of words. Association rules and the Naive Bayes word list for explanation, because they show which words and topics separate the classes in a form anyone can read. Clustering's insight is negative: there is no hidden group structure, and that is worth knowing."),
    ("Our own: Can sarcastic and non-sarcastic text be separated by clustering?",
     f"No. Silhouette {sil_all:.3f}, labels fully mixed on the map."),
    ("Our own: Which features are most informative?",
     f"Words (see RQ2); the label-aligned top words are in nb_top_words.csv."),
    ("Our own: Are there different types of sarcasm?",
     f"Not in this data: clustering only the sarcastic comments gives the same three style groups as for all comments."),
    ("Our own: Can similarity find similar sarcasm?",
     f"Only a little: {use2.loc[('A', 'cosine'), 'same-label neighbours (%)']}% of the nearest neighbours share the label (guessing: 50%)."),
    ("Our own: Can a classifier predict sarcasm?",
     f"Yes, moderately: {nbr.accuracy:.1%} accuracy and F1 {nbr['F1 (sarcastic)']:.3f} on the locked test set, in line with the published Ben-Sarc baseline of about 72%."),
]
for q_, a_ in rq:
    print(q_ + "\n   " + a_ + "\n")


# ----------------------------------------------------------------------
# Next
# ----------------------------------------------------------------------
