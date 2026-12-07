# Sarcasm Under the Microscope

CSE477 Data Mining, Section 04, Fall 2026, Group 9
Md. Sabik Hossen (2023-2-60-305), Jalal Uddin Md Rumi (2022-2-60-135), Zahin Shariar (2023-3-60-213)
Instructor: Sanzana Karim Lora, East West University

**Question:** can data mining reveal the hidden structure of sarcastic text in Bangla comments?

## 1. Dataset source

**Ben-Sarc: Bengali Sarcasm Detection Corpus**, 25,636 public Bangla Facebook comments, label `Polarity` (1 sarcastic, 0 not).

* Paper: Lora, S. K., Shahariar, G. M., Nazmin, T., Rahman, N. N., Rahman, R., Bhuiyan, M. and Shah, F. M. (2024). *Ben-Sarc: A self-annotated corpus for sarcasm detection from Bengali social media comments and its baseline evaluation.* Natural Language Processing, 1-26. doi:10.1017/nlp.2024.11
* Data: https://github.com/sanzanalora/Ben-Sarc and https://huggingface.co/datasets/sanzanalora/Ben-Sarc
* Licence: CC BY-NC-SA 4.0 (non-commercial, credit the authors). The licence and the authors' README are kept in `data/original/`.

## 2. Installation requirements

Python 3.10 or newer.

```
pip install -r requirements.txt
```

The notebook also runs in Google Colab (upload the whole folder, keep the structure below).

## 3. How to run

Keep this structure:

```
Sarcasm_Project/
  data/original/    the untouched Ben-Sarc workbook (+ licence)
  data/cleaned/     written by the code
  notebooks/project_analysis.ipynb
  src/analysis.py   the same code as the notebook, as a script
  results/figures/  written by the code
  results/tables/   written by the code
  report/           project_report.pdf (24 pages: abstract to references)
```

* Notebook: open `notebooks/project_analysis.ipynb` and choose *Run all*.
* Script: from any folder, `python src/analysis.py`.

Both use a fixed random seed (42), so the results are the same every run.

## 4. Main experiments

| Part | What | Status |
|---|---|---|
| 1 | Understand, check quality (missing, duplicates, inconsistencies, outliers, leaks), clean, explore | done |
| 2 | TF-IDF features, feature selection/reduction (chi-square, SVD), similarity (cosine vs Euclidean vs Manhattan) | done |
| 3 | Clustering (k-Means vs Hierarchical Ward) and classification (Naive Bayes vs Decision Tree), one final evaluation on the locked test set | done |
| 4 | Association rules (own Apriori; support, confidence, lift, checked on the test part), method comparison, 9 findings, limitations, research questions | done |

## 5. Expected outputs

* `data/cleaned/ben_sarc_clean.csv`: 25,629 comments, 18 columns (cleaned text, text without punctuation, label, simple features, flags). `orig_id` is only for tracing rows and must not be used as a feature.
* `results/tables/`: 42 CSV files: dataset record, quality issues, cleaning log, length and punctuation summaries, id bins, correlations, top words (Parts 1 and 2); choice of k, cluster profiles, clustering comparison, unusual observations, types of sarcasm, classifier tuning, test results, per-class scores, Naive Bayes words, errors, accuracy by length (Part 3); association rules, rule classifier, rule assessment, method comparison and final findings (Part 4).
* `results/figures/`: sixteen charts (Part 1: length and outliers, id leakage, class balance, length by class, punctuation by class, correlation; Part 2: vocabulary vs min_df, chi-square k vs F1, SVD variance, similarity measures; Part 3: choosing k, cluster map, dendrogram, confusion matrices, accuracy by comment length; Part 4: association rules).
* `data/cleaned/ben_sarc_split.csv`: which comments are in the 80% training part and the locked 20% test part (fixed seed 42). The test part is used once, for the final scores in Part 3.

## Key things found in Part 1

1. The original file is sorted by label (first half sarcastic, second half not), so rows must be shuffled before any split.
2. The `id` column leaks the label (every id from 27,243 up is sarcastic), so it is never used as a feature.
3. After cleaning, 25,629 comments remain, almost perfectly balanced.
4. TF-IDF with min_df = 5 gives a 25,629 x 7,719 table; cutting words with chi-square does not improve Naive Bayes, and 100 SVD components keep only 16% of the variation.
5. On unit-length TF-IDF, cosine and Euclidean pick exactly the same neighbours; Manhattan does not and prefers short comments.
6. A comment's 10 nearest neighbours share its label 58% of the time (guessing 50%), so similar words only weakly point to the same sarcasm label.

## Key things found in Part 3

1. Clustering finds no strong groups: k-Means (k = 3) has a silhouette of 0.019 (0.5 would be clear groups). The clusters are styles of writing (one general group, one of negation/ability words, one of question words), not sarcastic vs not sarcastic.
2. k was chosen by stability over five random starts, because the elbow and silhouette show no best k. k-Means and Ward agree no better than chance (adjusted Rand index -0.01).
3. On the locked test set: Naive Bayes 71.1% accuracy (F1 0.711), Decision Tree on words 60.9%, Decision Tree on style features 57.7%, random guessing 50%. The published Ben-Sarc Naive Bayes baseline is about 72%.
4. What a comment says matters more than how it is written. For Naive Bayes neither class is easier (F1 0.711 for both); only the style-feature tree separates them, and then sarcastic is harder.
5. The confident mistakes show Naive Bayes learns topic and register more than irony.

## Key things found in Part 4

1. Style rules are frequent but weak: the best label rule is *Bangla full stop + short comment -> not sarcastic* (confidence 61%, lift 1.23).
2. Word rules are reliable but rare: 32 rules reach 70% confidence on training data and hold on the test part (76% on both). Examples: *আল্লাহ*, *কামনা*, *সাকিব* point to not sarcastic; *বিয়ে*, *বউ*, *কমেন্ট* point to sarcastic.
3. Used as a rule-based classifier they fire on 26% of test comments and are right 74% of the time there (Naive Bayes: 77% on the same comments).
4. High lift is not the same as useful: word pairs such as *আল + হাসান* (Shakib Al Hasan) and *প্রথম + আলো* (Prothom Alo) have lift over 40 but say nothing about sarcasm.
5. Method comparison: Naive Bayes is best for prediction, rules and word lists for explanation, clustering shows there is no hidden group structure.
6. All 9 findings (observation, evidence, interpretation), limitations and the answers to RQ1-RQ4 are in the notebook (section 13) and in `results/tables/final_findings.csv`.
