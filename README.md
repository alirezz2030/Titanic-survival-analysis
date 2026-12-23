# Titanic Survival Analysis

An end-to-end data analysis and machine learning project exploring the factors associated with passenger survival on the Titanic.

The project covers data understanding, data cleaning, exploratory data analysis (EDA), statistical analysis, feature engineering, and binary classification using Python and Scikit-Learn.

## Project Overview

The goal is to investigate passenger characteristics and build machine learning models that predict whether a passenger survived the Titanic disaster.

**Problem type:** Binary Classification

**Target variable:** `survived`

- `0` — Did not survive
- `1` — Survived

## Project Objectives

- Understand the structure and quality of the Titanic dataset.
- Identify and handle missing values.
- Explore passenger demographics and survival patterns.
- Perform statistical tests to investigate relationships between variables.
- Engineer useful features for predictive modeling.
- Train and compare multiple classification algorithms.
- Evaluate model performance using appropriate metrics.
- Save the final trained model and analysis reports.

## Dataset

This project uses the Titanic passenger dataset with 891 records and 15 original columns.

The dataset contains information such as:

| Column | Description |
|---|---|
| `survived` | Survival status (0 or 1) |
| `pclass` | Passenger ticket class |
| `sex` | Passenger gender |
| `age` | Passenger age |
| `sibsp` | Number of siblings or spouses aboard |
| `parch` | Number of parents or children aboard |
| `fare` | Passenger fare |
| `embarked` | Port of embarkation |
| `class` | Ticket class label |
| `who` | Passenger category |
| `adult_male` | Whether the passenger was an adult male |
| `deck` | Cabin deck |
| `embark_town` | Embarkation town |
| `alive` | Survival label |
| `alone` | Whether the passenger traveled alone |

The cleaned dataset is stored in `data/processed/titanic_cleaned.csv`.

## Project Workflow

The project is organized into five Jupyter Notebooks.

### 01 — Business Understanding

- Define the business problem.
- Establish project objectives.
- Identify the target variable.
- Define the analytical questions.

### 02 — Data Cleaning

- Inspect the dataset structure.
- Identify missing values.
- Investigate potential duplicate records.
- Handle missing values.
- Check data types and data quality.

### 03 — Exploratory Data Analysis (EDA)

- Analyze numerical and categorical variables.
- Explore survival distributions.
- Compare survival rates across passenger groups.
- Investigate relationships between passenger characteristics.
- Visualize distributions, correlations, and potential outliers.

### 04 — Statistical Analysis

- Descriptive statistics.
- Probability and conditional probability.
- Bayes' theorem.
- Confidence intervals.
- Bootstrap analysis.
- Chi-Square tests.
- Mann–Whitney U test.
- Welch's independent samples t-test.
- Pearson and Spearman correlations.
- Effect size analysis using Cohen's d and Cramér's V.

### 05 — Machine Learning

- Prepare features and target.
- Create additional features such as family size and traveling-alone status.
- Split the data into training and testing sets.
- Build preprocessing pipelines.
- Train classification models.
- Compare models using cross-validation.
- Tune Random Forest hyperparameters.
- Evaluate the selected model.
- Analyze feature importance.
- Save the trained model and evaluation reports.

## Machine Learning Models

The following algorithms are evaluated:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Support Vector Machine (SVM)
5. Dummy Classifier (Baseline)

## Model Evaluation

Models are compared using:

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted survivors who actually survived |
| Recall | Proportion of actual survivors correctly identified |
| F1 Score | Harmonic mean of precision and recall |
| ROC AUC | Ability to rank survivors above non-survivors |

Stratified 5-fold cross-validation is used for model comparison. The final selected model is evaluated on a held-out test set.

### Final Model Results

Update this table with the actual results produced by Notebook 05.

| Metric | Test Result |
|---|---:|
| Accuracy | TBD |
| Precision | TBD |
| Recall | TBD |
| F1 Score | TBD |
| ROC AUC | TBD |

**Best Model:** Add the actual selected model name here.

## Project Structure

```text
titanic-survival-analysis/
│
├── data/
│   ├── raw/
│   │   └── titanic.csv
│   │
│   └── processed/
│       └── titanic_cleaned.csv
│
├── notebooks/
│   ├── 01_business_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_statistical_analysis.ipynb
│   └── 05_machine_learning.ipynb
│
├── figures/
│   ├── survival_distribution.png
│   ├── age_distribution.png
│   ├── fare_distribution.png
│   ├── survival_by_gender.png
│   ├── survival_by_class.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── feature_importance.png
│
├── models/
│   └── titanic_survival_model.joblib
│
├── reports/
│   ├── statistical_test_results.csv
│   ├── pearson_correlation.csv
│   ├── spearman_correlation.csv
│   ├── cross_validation_results.csv
│   ├── model_evaluation_results.csv
│   ├── confusion_matrix.csv
│   └── feature_importance.csv
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/alirezz2030/Titanic-survival-analysis.git
cd Titanic-survival-analysis
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch JupyterLab

```bash
jupyter lab
```

Run the notebooks in numerical order, from `01` to `05`.

## Saved Model

The final trained Scikit-Learn pipeline is saved at:

```text
models/titanic_survival_model.joblib
```

It includes the preprocessing and classification steps required to make predictions on new passenger records.

## Important Notes and Limitations

- Statistical associations do not establish causation.
- Missing-value handling and preprocessing should be fitted on training data to avoid data leakage.
- The `alive` column is excluded from model predictors because it directly duplicates the target.
- The dataset is relatively small and represents a historical passenger population.
- Model performance on this dataset does not guarantee performance on other populations.
- The final model results should be interpreted alongside the evaluation metrics and confusion matrix.

## Technologies Used

- Python
- JupyterLab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Statsmodels
- Scikit-Learn
- Joblib
- Git and GitHub

## Author

**Alireza**

GitHub: [@alirezz2030](https://github.com/alirezz2030)

---

*This project was developed as a practical data analysis and machine learning portfolio project.*