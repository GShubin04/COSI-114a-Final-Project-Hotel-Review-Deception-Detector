# Deception Classifier for Hotel Reviews

Final project for **COSI 114A — Fundamentals of Natural Language Processing** at Brandeis University (December 2026), by **Grant Shubin** (`gshubin@brandeis.edu`).

This project builds a binary `RandomForestClassifier` to detect deceptive hotel reviews using strictly structural, psycholinguistic, syntactic, and named-entity features (without lexical n-grams or TF-IDF).

## Dataset

The classifier uses the **Deceptive Opinion Spam Corpus** (Ott et al., 2011, 2013):
- **1,600 hotel reviews** covering **20 Chicago-area hotels**
- **800 truthful reviews** (scraped from TripAdvisor and the web) and **800 deceptive reviews** (crowd-sourced via Amazon Mechanical Turk), evenly split by sentiment polarity (`400` positive and `400` negative per class)
- **Preprocessing (`preprocessing.py`)**: Reviews are capped at **364 words** to prevent extreme review lengths from biasing the model, and split **70% / 15% / 15%** (`train / dev / test`) stratified by both `deceptive` and `polarity`.

## Feature Set (56 Features)

Features are extracted in `project.py` using spaCy (`en_core_web_sm` for tokenization, Universal Dependencies POS tagging, and Named Entity Recognition) alongside custom psycholinguistic word lists. All `_rate` features are normalized by token/word/sentence count.

- **Part-of-Speech (UD) Rates (19)**: `noun_rate`, `prop_noun_rate`, `verb_rate`, `past_verb_rate`, `pres_verb_rate`, `aux_rate`, `adj_rate`, `adv_rate`, `pronoun_rate`, `adposition_rate`, `det_rate`, `coord_conj_rate`, `sub_conj_rate`, `part_rate`, `interjection_rate`, `num_rate`, `symbol_rate`, `punctuation_rate`, `other_rate`
- **Pronoun & Deictic Rates (4)**: `1sg_rate`, `1pl_rate`, `2prn_rate`, `3prn_rate`
- **Punctuation & Orthography (7)**: `period_rate`, `comma_rate`, `exclamation_rate`, `question_rate`, `ellipsis_rate`, `paren_quote_dash_rate`, `all_caps_rate`
- **Psycholinguistic & Stylistic Cues (13)**: `spatial_rate`, `temporal_rate`, `sensory_rate`, `exclusive_rate`, `neg_rate`, `intens_rate`, `modal_rate`, `certainty_rate`, `hedge_rate`, `comp_rate`, `sup_rate`, `stopword_rate`, `ttr` (type–token ratio)
- **Named Entity Recognition & Reference Rates (7)**: `hotel_mention_rate`, `ner_date_time_rate`, `ner_gpe_rate`, `ner_cardinal_rate`, `ner_money_rate`, `ner_org_rate`, `ner_ordinal_rate`
- **Length & Lexical Complexity (5)**: `n_words`, `n_sents`, `avg_word_len`, `avg_sent_len`, `long_word_rate`
- **Metadata (1)**: `polarity`

## Results

### Dev Set
- **Dummy Classifier (stratified baseline)**: `49.78%`
- **Feature-set impact (default Random Forest)**: Dev accuracy improved from **73.86%** (initial feature set) to **76.76%** (full 56-feature set)
- **Grid Search 1** (`n_estimators` ∈ `[100, 200, 300]`, `max_depth` ∈ `[5, 10, None]`): Best dev accuracy of **78.84%** (`n_estimators=300, max_depth=None`)
- **Grid Search 2** (`max_features` ∈ `['sqrt', 'log2', None, 0.3, 0.5]`, `min_samples_leaf` ∈ `[1, 3, 5]`): Confirmed `max_features='sqrt'` and `min_samples_leaf=1` as best (**78.84%**)

### Test Set (`n_estimators=100, max_depth=None, max_features='sqrt', min_samples_leaf=1`)
On the held-out test set (240 reviews, with `Deceptive` as the positive class), the scikit-learn default configuration achieved the best overall test accuracy of **78.75%**, with balanced performance across both classes:

| Class | Precision (%) | Recall (%) | F1 (%) | Support |
| :--- | :---: | :---: | :---: | :---: |
| Truthful | 78.51 | 79.17 | 78.84 | 120 |
| Deceptive | 78.99 | 78.33 | 78.66 | 120 |
| **Accuracy / Macro Avg** | **78.75** | **78.75** | **78.75** | **240** |

### Top & Bottom Feature Importances (Scaled to 100%)
- **Top 4**: `1sg_rate` (5.12%), `punctuation_rate` (4.93%), `pronoun_rate` (4.40%), `hotel_mention_rate` (3.78%)
- **Bottom 4**: `ner_ordinal_rate` (0.52%), `other_rate` (0.48%), `question_rate` (0.29%), `polarity` (0.26%)

## Repository Structure

- `preprocessing.py` — Loads `data/deceptive-opinion.csv`, truncates reviews to 364 words, and outputs `data/preprocessed-reviews.csv`
- `project.py` — Extracts the 56 spaCy/psycholinguistic features, runs stratified train/dev/test splits, trains and evaluates `RandomForestClassifier` (with optional grid searches), and prints classification metrics and feature importances
- `data/` — Raw and preprocessed review datasets
- `Figure_1.png` — Test-set confusion matrix visualization

## Running the Project

```bash
python preprocessing.py
python project.py
```

Requires Python with `numpy`, `pandas`, `scikit-learn`, `matplotlib`, and `spacy` (with the `en_core_web_sm` model installed).

## Future Work

- Combine the 56 stylistic/psycholinguistic features with lexical/semantic features (e.g., TF-IDF n-grams) to push beyond the ~80% stylistic ceiling
- Compare `RandomForestClassifier` against `LogisticRegression` and Naive Bayes on the same feature set

## References

[1] R. Couronné, P. Probst, and A.-L. Boulesteix. 2018. Random forest versus logistic regression: a large-scale benchmark experiment. *BMC Bioinformatics*, 19(1):270.

[2] M. Ott, Y. Choi, C. Cardie, and J.T. Hancock. 2011. Finding Deceptive Opinion Spam by Any Stretch of the Imagination. In *Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies*.

[3] M. Ott, C. Cardie, and J.T. Hancock. 2013. Negative Deceptive Opinion Spam. In *Proceedings of the 2013 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*.
