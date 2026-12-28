# Titanic Survival Analysis

**End-to-end data analysis & machine learning portfolio project — predicting passenger survival on the RMS Titanic.**

<p align="center">
  <img src="reports/figures/survival_distribution.png" alt="Survival Distribution" width="300"/>
  <img src="reports/figures/survival_by_gender.png" alt="Survival by Gender" width="300"/>
</p>

---

## 🎯 Project Overview

The goal of this project is to investigate passenger characteristics and build machine learning models that predict whether a passenger survived the Titanic disaster. It covers the full data-science workflow: **data understanding → cleaning → EDA → statistical analysis → feature engineering → model training → evaluation → saved model artifact.**

**Problem type:** Binary Classification  
**Target variable:** `survived` (0 = did not survive, 1 = survived)  
**Dataset:** 891 passengers, 15 raw columns (Kaggle Titanic / seaborn version, committed as `data/raw/train.csv`)

All five notebooks are executed and committed **with their outputs**, and every number in this README is copied from the CSV files in `reports/` (or from the executed notebooks).

---

## 📊 Key Findings at a Glance

| Insight | Finding |
|---|---|
| **Overall survival rate** | 38.38% (95% Wilson CI: 35.25%–41.62%) |
| **Survival by gender** | Female 74.20% vs Male 18.89% |
| **Survival by class** | 1st: 62.96% &nbsp;|&nbsp; 2nd: 47.28% &nbsp;|&nbsp; 3rd: 24.24% |
| **Survival by age group** | Child (<16): 59.04% (49/83) vs Adult: 38.19% (241/631) on 714 observed ages (chi-square = 12.36, p < 0.001) |
| **Traveling with family** | With family: 50.56% vs Alone: 30.35% |
| **Best model** | Tuned Random Forest (selected on cross-validation ROC AUC) |
| **Best ROC AUC (5-fold CV)** | 0.880 |
| **Test accuracy** | 0.804 (ROC AUC 0.837) |
| **Simple-rule baseline** | "Women survive, men don't": 0.777 test accuracy (139/179); the model is correct on only 5 more passengers (144/179, +2.8 pp) — no meaningful improvement |

<p align="center">
  <img src="reports/figures/survival_by_class.png" alt="Survival by Class" width="300"/>
  <img src="reports/figures/correlation_heatmap.png" alt="Correlation Heatmap" width="350"/>
</p>

---

## 🧠 Machine Learning Results

**Workflow**

- The modeling notebook (`05_machine_learning.ipynb`) reads the **raw** data, and all imputation, one-hot encoding and scaling are fit **inside scikit-learn pipelines on training folds only**.
- Four base classifiers — Logistic Regression, Decision Tree, Random Forest and an RBF SVM with calibrated probabilities — plus a Dummy baseline were compared with **stratified 5-fold cross-validation** on the 712-row training split.
- The Random Forest was tuned with `GridSearchCV` (108 hyperparameter combinations, objective = ROC AUC) and added to the comparison as a fifth model.
- The final model was chosen by **mean cross-validation ROC AUC** and evaluated once on the held-out, stratified 20% test set (179 passengers).
- A no-training simple rule — **"women survive, men don't"** — was evaluated on the same held-out test set as a baseline.

### Model comparison (stratified 5-fold cross-validation, training split only)

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---:|---:|---:|---:|---:|
| **Tuned Random Forest** | 0.813 | 0.818 | 0.663 | 0.731 | **0.880** |
| Random Forest | 0.810 | 0.799 | 0.688 | 0.737 | 0.873 |
| Logistic Regression | 0.796 | 0.756 | 0.696 | 0.723 | 0.856 |
| SVM (calibrated RBF) | 0.822 | 0.802 | 0.714 | 0.755 | 0.843 |
| Decision Tree | 0.809 | 0.818 | 0.648 | 0.722 | 0.842 |
| Dummy Baseline (most frequent) | 0.617 | 0.000 | 0.000 | 0.000 | 0.500 |

Full table with accuracy standard deviations: `reports/cross_validation_results.csv`.

**Best model:** Tuned Random Forest (`n_estimators=300`, `max_depth=None`, `min_samples_split=10`, `min_samples_leaf=4`), selected on mean cross-validation ROC AUC.

### Final model — held-out test set performance

| Metric | Score |
|---|---:|
| Accuracy | 0.804 |
| Precision | 0.827 |
| Recall | 0.623 |
| F1 Score | 0.711 |
| ROC AUC | 0.837 |

### Simple-rule baseline — held-out test set (n = 179)

| Rule | Accuracy | Precision | Recall | F1 Score | Correct |
|---|---:|---:|---:|---:|---:|
| Simple rule: women survive, men don't | 0.777 | 0.738 | 0.652 | 0.692 | 139/179 |
| **Tuned Random Forest** | **0.804** | 0.827 | 0.623 | 0.711 | 144/179 |

The Tuned Random Forest is correct on only **5 more passengers** than the simple rule (144 vs 139 out of 179, +2.8 percentage points). This is **no meaningful improvement**: the no-training rule performs essentially as well on this test set, so the model's extra complexity is not justified by this single split. Full baseline values: `reports/simple_rule_baseline.csv`.

### Confusion matrix (test set, n = 179)

| | Predicted: Not Survived | Predicted: Survived |
|---|---:|---:|
| **Actual: Not Survived** | 101 | 9 |
| **Actual: Survived** | 26 | 43 |

<p align="center">
  <img src="reports/figures/confusion_matrix.png" alt="Confusion Matrix" width="300"/>
  <img src="reports/figures/roc_curve.png" alt="ROC Curve" width="300"/>
</p>

### Feature importance (impurity-based, from the tuned Random Forest)

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `sex_male` | 0.231 |
| 2 | `sex_female` | 0.216 |
| 3 | `fare` | 0.160 |
| 4 | `age` | 0.120 |
| 5 | `pclass_3` | 0.074 |
| 6 | `pclass_1` | 0.048 |
| 7 | `family_size` | 0.043 |

`sex` (both dummy columns combined), `fare`, `age` and passenger class dominate the model's splits. Full list: `reports/feature_importance.csv`.

<p align="center">
  <img src="reports/figures/feature_importance.png" alt="Feature Importance" width="400"/>
</p>

**Single-passenger example (from the notebook):** a 3rd-class male, age 25, traveling alone, fare £7.25, embarked at S → predicted **not survived**, survival probability **7.09%**.

---

## 📈 Statistical Analysis

Hypothesis tests (`04_statistical_analysis.ipynb`) show statistically significant associations with survival (p < 0.05):

| Test | Statistic | P-Value | Significant (α = 0.05) |
|---|---:|---:|:---:|
| Chi-Square: Gender vs Survival | 260.72 | < 0.001 | ✅ |
| Chi-Square: Class vs Survival | 102.89 | < 0.001 | ✅ |
| Mann-Whitney U: Fare (survivors vs non-survivors) | 129,951.5 | < 0.001 | ✅ |
| Welch T-Test: Age (survivors vs non-survivors) | -2.05 | 0.041 | ✅ |
| Chi-Square: Age Group (Child vs Adult) vs Survival | 12.36 | < 0.001 | ✅ |

**Effect sizes:** Cramér's V (gender vs survival) = 0.541 (strong); Cohen's d (age) = -0.157 (negligible/small).

**Interpretation:** Gender, passenger class, fare, and age group are statistically associated with survival. On the 714 passengers with observed ages (missing ages not imputed), survivors were only slightly younger (Welch t = -2.05, p = 0.041, Cohen's d = -0.157 — a negligible/small effect). Children under 16 survived at 59.0% (49/83) vs 38.2% (241/631) for adults (chi-square = 12.36, p < 0.001); overall, men survived at 16.4%. P-values are unadjusted for multiple comparisons; see Limitations.

**Age-test notes:** Both age hypothesis tests use the 714 passengers with an observed age from `data/raw/train.csv`; the 177 missing ages are excluded rather than imputed. **Child means age < 16 everywhere** — the same cut-off as the `Child` bucket in `reports/survival_by_age_group.csv` and `who == "child"`. The cleaned EDA file (age median-imputed to 28) is used only for descriptive EDA, not for age tests.

---

## 🗂️ Project Structure

```
Titanic-survival-analysis/
│
├── data/
│   ├── raw/
│   │   └── train.csv                    # Original dataset (891 × 15, unmodified)
│   └── processed/
│       └── titanic_cleaned.csv          # EDA-ready dataset (891 × 12, imputed; descriptive EDA only)
│
├── notebooks/
│   ├── 01_data_understanding.ipynb      # Load, inspect, profile the raw data
│   ├── 02_data_cleaning.ipynb           # Drop leakage/sparse columns, impute, export
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_statistical_analysis.ipynb    # CI, bootstrap, hypothesis tests, effect sizes
│   └── 05_machine_learning.ipynb        # Pipelines, CV, tuning, test evaluation, saved model
│
├── models/
│   └── titanic_survival_model.joblib    # Final fitted pipeline (preprocessing + tuned RF)
│
├── reports/
│   ├── figures/
│   │   ├── survival_distribution.png
│   │   ├── age_distribution.png
│   │   ├── fare_distribution.png
│   │   ├── survival_by_gender.png
│   │   ├── survival_by_class.png
│   │   ├── correlation_heatmap.png
│   │   ├── confusion_matrix.png
│   │   ├── roc_curve.png
│   │   └── feature_importance.png
│   ├── cross_validation_results.csv     # CV metrics for all models + baseline
│   ├── model_evaluation_results.csv     # Final test-set metrics
│   ├── confusion_matrix.csv
│   ├── feature_importance.csv
│   ├── statistical_test_results.csv
│   ├── pearson_correlation.csv
│   ├── spearman_correlation.csv
│   ├── correlation_matrix.csv
│   ├── survival_by_gender.csv
│   ├── survival_by_class.csv
│   ├── survival_by_age_group.csv
│   ├── survival_by_family_status.csv
│   ├── eda_key_insights.csv
│   ├── data_quality_report.csv
│   ├── missing_values_after_cleaning.csv
│   ├── outlier_analysis.csv
│   ├── outlier_report.csv
│   ├── simple_rule_baseline.csv         # "Women survive, men don't" baseline on the test set
│   ├── report.html                      # Styled final report (source for the PDF)
│   └── Titanic_Survival_Analysis_Final_Report.pdf
│
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

---

## 🛠️ Installation & Usage

```bash
# 1. Clone the repository
git clone https://github.com/alirezz2030/Titanic-survival-analysis.git
cd Titanic-survival-analysis

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch JupyterLab
jupyter lab
```

Run the notebooks in order from the `notebooks/` folder: **01 → 02 → 03 → 04 → 05**.

- `01`→`04` read `../data/raw/train.csv` and `../data/processed/titanic_cleaned.csv`; `02` regenerates the cleaned CSV, `04` also reads the raw data directly so its age tests use only the 714 observed ages, and `03`–`05` regenerate the reports and figures in `../reports/`.
- `05` reads the raw data directly and takes about a minute (the 108-candidate GridSearchCV dominates the runtime).
- The executed notebooks are committed with outputs, so the results are visible without re-running anything.

### Quick prediction with the saved model

The saved artifact is a full scikit-learn `Pipeline` (preprocessing + tuned Random Forest), so it accepts raw feature values:

```python
import joblib
import pandas as pd

model = joblib.load("models/titanic_survival_model.joblib")

new_passenger_data = pd.DataFrame([
    {
        "pclass": 3, "sex": "male", "age": 25, "sibsp": 0, "parch": 0,
        "fare": 7.25, "embarked": "S", "family_size": 1, "is_alone": 1
    }
])

prediction = model.predict(new_passenger_data)[0]             # 0 = not survived, 1 = survived
probability = model.predict_proba(new_passenger_data)[0][1]   # survival probability

print(prediction, round(probability, 4))                      # 0 0.0709
```

`family_size` must equal `sibsp + parch + 1`, and `is_alone` must be `1` when `family_size == 1` (otherwise `0`), because those two engineered features are expected by the pipeline.

---

## 🧹 Data Cleaning Summary

| Issue | Action |
|---|---|
| `age` missing (177 values, 19.87%) | Median imputation (median = 28) only for the cleaned descriptive EDA file; age hypothesis tests use the 714 observed ages from raw data. In the ML notebook the median is fit inside each training fold |
| `embarked` missing (2 values, 0.22%) | Most-frequent imputation (`S`) in the cleaned EDA file; in-fold imputation in the ML notebook |
| `deck` missing (688 values, 77.22%) | Dropped (too sparse to impute reliably) |
| `alive` column | Dropped (text copy of the target → target leakage) |
| `embark_town` column | Dropped (redundant text version of `embarked`; also had 2 missing values) |
| Duplicate rows | The cleaned file has 116 duplicate rows (107 in the raw file before imputation); kept because there is no passenger ID, and different passengers can share identical attributes |
| Outliers in `fare` (116), `parch` (213), `sibsp` (46), `age` (66) by 1.5×IQR | Flagged and reported, **not removed or capped**: they are valid passengers (e.g. first-class fares) and carry signal |

After cleaning, `data/processed/titanic_cleaned.csv` has **12 columns and 0 missing values**: `survived, pclass, sex, age, sibsp, parch, fare, embarked, class, who, adult_male, alone`. The descriptive columns `class`, `who`, `adult_male` and `alone` are kept for EDA and dropped by the modeling notebook.

---

## ⚠️ Limitations

- Statistical association ≠ causation; the dataset is a small historical sample (891 passengers).
- The held-out test set has only 179 passengers, so test metrics have wide uncertainty; a single split was used, not repeated nested CV.
- The Tuned Random Forest's cross-validation ROC AUC (0.880) is mildly optimistic: its hyperparameters were chosen on the same 5 folds. The held-out test score (ROC AUC 0.837) is the unbiased estimate.
- `04_statistical_analysis.ipynb` runs five hypothesis tests plus correlations without a multiple-comparison correction. The two age tests use only the 714 passengers with observed ages; the 177 missing ages are excluded, not imputed. The descriptive EDA age groups use the cleaned file (missing ages imputed to 28), where the Child (<16) bucket is unaffected because the imputed value is 28.
- The Tuned Random Forest is correct on only 5 more passengers than the no-training "women survive" rule (144 vs 139 of 179, +2.8 pp) — no meaningful improvement on this test set.
- `titanic_cleaned.csv` contains EDA-ready imputations and is not used for model fitting or evaluation.
- Model performance should be read alongside the confusion matrix and ROC curve, not as a claim about other passenger populations.

---

## 🛠️ Technologies Used

Python · JupyterLab / nbclient · Pandas · NumPy · Matplotlib · Seaborn · SciPy · Statsmodels · Scikit-Learn · Joblib · Git & GitHub

---

## ▶️ Live Demo (Colab)

Instantly run any notebook in your browser — no installation required. Colab is often accessible from regions where MyBinder is blocked.

| Notebook | Launch in Colab |
|---|---|
| `01_data_understanding.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/embed_button.png)](https://colab.research.google.com/github/alirezz2030/Titanic-survival-analysis/blob/main/notebooks/01_data_understanding.ipynb) |
| `02_data_cleaning.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/embed_button.png)](https://colab.research.google.com/github/alirezz2030/Titanic-survival-analysis/blob/main/notebooks/02_data_cleaning.ipynb) |
| `03_exploratory_data_analysis.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/embed_button.png)](https://colab.research.google.com/github/alirezz2030/Titanic-survival-analysis/blob/main/notebooks/03_exploratory_data_analysis.ipynb) |
| `04_statistical_analysis.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/embed_button.png)](https://colab.research.google.com/github/alirezz2030/Titanic-survival-analysis/blob/main/notebooks/04_statistical_analysis.ipynb) |
| `05_machine_learning.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/embed_button.png)](https://colab.research.google.com/github/alirezz2030/Titanic-survival-analysis/blob/main/notebooks/05_machine_learning.ipynb) |

---

## 👤 Author

**Alireza** — Data Analyst / Machine Learning Enthusiast

GitHub: [@alirezz2030](https://github.com/alirezz2030)  
LinkedIn: [www.linkedin.com/in/narimannamjo](https://www.linkedin.com/in/narimannamjo)

---

## 🔗 Share

If you found this project useful, feel free to share it:

- [Share on LinkedIn](https://www.linkedin.com/shareArticle?mini=true&url=https://github.com/alirezz2030/Titanic-survival-analysis&title=Titanic%20Survival%20Analysis&summary=An%20end-to-end%20data%20analysis%20and%20machine%20learning%20project%20exploring%20Titanic%20passenger%20survival%20with%20Python%20and%20Scikit-Learn.&source=https://github.com/alirezz2030)

---

## 📄 License

MIT License — see [`LICENSE`](LICENSE).

---

*Portfolio project built to demonstrate end-to-end data analysis and machine learning skills.*
