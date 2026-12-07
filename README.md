# Sarcasm Under the Microscope

**A data mining study of sarcasm in Bangla Facebook comments**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![Data Mining](https://img.shields.io/badge/Focus-Data%20Mining-167D68) ![Accuracy](https://img.shields.io/badge/Best%20Test%20Accuracy-71.1%25-167D68)

> Machines read words; people read intent. Can data mining help bridge that gap?

## Overview

Sarcasm is difficult to identify because the literal meaning of a comment can differ from the writer's intended meaning. This academic project explores sarcasm in Bangla social media text using the Ben-Sarc corpus. Rather than focusing only on prediction accuracy, we compare four data mining techniques to understand which words matter, whether meaningful groups exist, and how well different approaches explain or predict sarcasm.

**Course:** CSE477 — Data Mining | Section 04 | Fall 2026  
**Institution:** East West University, Department of Computer Science and Engineering  
**Group:** 9

## Research objectives

- Identify patterns and quality issues in the dataset.
- Compare word-based and writing-style features.
- Investigate whether clustering can separate sarcastic and non-sarcastic comments.
- Evaluate whether similar comments tend to have the same label.
- Compare classification models and discover interpretable association rules.

## Dataset

The [Ben-Sarc corpus](https://github.com/sanzanalora/Ben-Sarc) contains labelled Bangla comments collected from public Facebook pages.

| Attribute | Description |
| --- | --- |
| Original comments | 25,636 |
| Sarcastic / non-sarcastic (original) | 12,818 / 12,818 |
| Cleaned comments | 25,629 |
| Training / test comments | 20,503 / 5,126 |
| `id` | Identifier; excluded from prediction due to label leakage |
| `Text` | Bangla comment |
| `Polarity` | 1 = sarcastic; 0 = non-sarcastic |

## Methodology

```mermaid
flowchart TD
    A[Ben-Sarc dataset] --> B[Data cleaning and leakage detection]
    B --> C[Stratified 80:20 split]
    C --> D[TF-IDF and six style features]
    D --> E[Chi-square analysis and SVD for exploration]
    E --> F[Similarity analysis]
    E --> G[Clustering]
    D --> H[Classification]
    D --> I[Association rule mining]
    F --> J[Evaluation and comparison]
    G --> J
    H --> J
    I --> J
```

The notebook is organized into four parts:

| Part | Analysis |
| --- | --- |
| 1 | Data understanding, duplicate removal, leakage detection, preprocessing and exploratory analysis |
| 2 | TF-IDF, chi-square feature analysis, Truncated SVD, and similarity measures |
| 3 | K-Means, Ward hierarchical clustering, Multinomial Naive Bayes and Decision Trees |
| 4 | Custom Apriori implementation, association rules, method comparison and final findings |

The exploratory TF-IDF vocabulary contains 7,719 words; the training-only vocabulary contains 6,606. Six style features capture length and punctuation. SVD uses 100 components for reduced-space exploration and clustering. The classifier uses training-fitted word features or the six style features, not the exploratory all-data SVD representation. The stratified split uses random seed 42, with five-fold cross-validation on the training portion for model settings.

## Results

### Classification

| Model | Features | Test accuracy | Sarcastic-class F1 |
| --- | --- | ---: | ---: |
| **Multinomial Naive Bayes** | **Words (TF-IDF)** | **71.1%** | **0.711** |
| Decision Tree | Words (TF-IDF) | 60.9% | 0.606 |
| Decision Tree | Writing style | 57.7% | 0.552 |
| Random guess (reference) | — | 50.0% | 0.500 |

![Saved confusion matrices](assets/fig14_confusion_matrices.png)

Naive Bayes was the strongest tested predictor. Longer comments were easier to classify: accuracy was approximately 78% for comments with 21 or more words, versus 63% for comments containing one to three words.

### Method A vs. Method B

| Technique | Method A | Method B | Finding |
| --- | --- | --- | --- |
| Clustering | K-Means: silhouette 0.019 | Ward: 0.007 | K-Means was slightly better; both were weak |
| Classification | Naive Bayes: 71.1% | Decision Tree: 60.9% | Naive Bayes predicted better |
| Similarity | Cosine: 58.2% | Manhattan: 54.4% | Cosine found more same-label neighbours; Euclidean tied with Cosine |
| Rules vs. classifier | Apriori rules: 74.3% | Naive Bayes: 76.7% | Naive Bayes was better on the same covered subset; rules were interpretable |

Similarity percentages represent the share of nearest neighbours with the same label, not classification accuracy. The rule comparison uses only the 25.8% of test comments covered by the selected rules.

![Saved cluster visualization](assets/fig12_cluster_map.png)

## Key findings

- The original ID contains label information: an ID-only tree reached 64% accuracy. We excluded ID from predictive features.
- Word-based models performed better than the style-only model. Chi-square identified 393 statistically significant words among 6,606 training-vocabulary terms at the nominal 0.05 threshold.
- Clustering revealed weak writing-pattern groups rather than a clear sarcasm/non-sarcasm separation.
- A total of 32 word-based rules reached at least 70% training confidence; their average test confidence was about 76%.
- Similar wording alone was a weak signal of sarcasm.

![Saved association rule visualization](assets/fig16_association_rules.png)

## Repository structure

```text
Sarcasm-Under-the-Microscope/
├── README.md
├── requirements.txt
├── .gitignore
├── assets/                       # Selected saved notebook charts
├── notebooks/
│   └── project_analysis.ipynb   # Complete analysis notebook
├── data/
│   ├── original/                # Place the downloaded Excel dataset here
│   └── cleaned/                 # Generated when the notebook runs
└── results/
    ├── figures/                 # Generated PNG charts
    └── tables/                  # Generated CSV evidence and metrics
```

## Getting started

### 1. Download the repository

Use **Code → Download ZIP** on GitHub and extract it, or clone the repository using its actual GitHub URL.

### 2. Download the dataset

Download `Ben-Sarc_ Bengali Sarcasm Detection Corpus.xlsx` from the [official Ben-Sarc repository](https://github.com/sanzanalora/Ben-Sarc). Keep the exact filename and place it under `data/original/`. The dataset is not bundled with this repository.

### 3. Install dependencies

Open a terminal in the extracted project root. With Python 3 installed, run:

```bash
python -m pip install -r requirements.txt
```

### 4. Run the notebook

From the project root, launch:

```bash
python -m jupyter lab
```

Open `notebooks/project_analysis.ipynb`, select the Python 3 kernel, and choose **Restart Kernel and Run All Cells**. The notebook creates its output folders automatically. The existing saved outputs can also be viewed without training the models again. GitHub displays notebooks statically; it does not execute them.

The dependency file specifies a compatible starting environment rather than the exact original package versions (which are not recorded in the notebook). Reported scores come from the saved notebook outputs; fresh runs may vary with library versions. The full analysis can take time, especially clustering and cross-validation.

## Limitations and future work

- The study uses one Facebook corpus without original post or conversation context.
- Sarcasm labels are subjective, and TF-IDF does not capture word order or contextual meaning.
- Near-duplicate comments were retained and may make test performance slightly optimistic.
- Clustering uses reduced features, and Ward uses a 4,000-comment sample.
- Future work can add conversational context, Bangla language models, stronger duplicate controls, and evaluation on an independent dataset.

## Contributors

Group 9 — CSE477 Data Mining, East West University

- Md. Sabik Hossen
- Jalal Uddin Md Rumi
- Zahin Shariar

**Submitted to:** Sanzana Karim Lora, Lecturer, Department of CSE, East West University.

## Dataset credit and citation

The dataset is released by its authors under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for non-commercial research. This project acknowledges the original authors; any reuse of the corpus or its adapted material must follow the original terms. No separate open-source license for the team's code is asserted here.

Lora, S. K., Shahariar, G. M., Nazmin, T., Rahman, N. N., Rahman, R., Bhuiyan, M., & Shah, F. M. (2024). *Ben-Sarc: A self-annotated corpus for sarcasm detection from Bengali social media comments and its baseline evaluation*. Natural Language Processing, 1–26. [https://doi.org/10.1017/nlp.2024.11](https://doi.org/10.1017/nlp.2024.11).

## Conclusion

**Naive Bayes predicts, association rules explain, and clustering reveals the limits of separating sarcasm by writing patterns alone.**

This project demonstrates that Bangla sarcasm detection benefits from word-level evidence, while contextual understanding remains an important challenge.
