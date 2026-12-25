# Titanic Survival Analysis

**End-to-end data analysis & machine learning portfolio project — predicting passenger survival on the RMS Titanic.**

<p align="center">
  <img src="reports/figures/survival_distribution.png" alt="Survival Distribution" width="300"/>
  <img src="reports/figures/survival_by_gender.png" alt="Survival by Gender" width="300"/>
</p>

---

## 🎯 Project Overview

The goal of this project is to investigate passenger characteristics and build machine learning models that predict whether a passenger survived the Titanic disaster. It covers the full data-science workflow: **data understanding → cleaning → EDA → statistical analysis → feature engineering → model training → evaluation → deployment-ready artifact.**

**Problem type:** Binary Classification  
**Target variable:** `survived` (0 = did not survive, 1 = survived)  
**Dataset:** 891 passengers, 15 features (Kaggle Titanic / seaborn)

---

## 📊 Key Findings at a Glance

| Insight | Finding |
|---|---|
| **Overall survival rate** | 38.38% |
| **Survival by gender** | Female 74.20% vs Male 18.89% |
| **Survival by class** | 1st: 62.96% &nbsp;|&nbsp; 2nd: 47.28% &nbsp;|&nbsp; 3rd: 24.24% |
| **Traveling with family** | With family: 50.56% vs Alone: 30.35% |
| **Best model** | Tuned Random Forest |
| **Best ROC AUC (CV)** | 0.87 |
| **Test accuracy** | 0.82 |

<p align="center">
  <img src="reports/figures/survival_by_class.png" alt="Survival by Class" width="300"/>
  <img src="reports/figures/correlation_heatmap.png" alt="Correlation Heatmap" width="350"/>
</p>

---

## 🧠 Machine Learning Results

Five algorithms were compared using **stratified 5-fold cross-validation**. The final model was evaluated on a held-out test set.

### Model comparison (cross-validation)

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---:|---:|---:|---:|---:|
| SVM | 0.82 | 0.80 | 0.71 | 0.75 | 0.84 |
| Random Forest | 0.81 | 0.80 | 0.69 | 0.74 | **0.87** |
| Logistic Regression | 0.80 | 0.76 | 0.70 | 0.72 | 0.86 |
| Decision Tree | 0.81 | 0.82 | 0.65 | 0.72 | 0.84 |

**Best model:** Tuned Random Forest (selected on ROC AUC)

### Final model — test set performance

| Metric | Score |
|---|---:|
| Accuracy | 0.82 |
| Precision | 0.82 |
| Recall | 0.67 |
| F1 Score | 0.74 |
| ROC AUC | 0.83 |

### Confusion matrix

| | Predicted: Not Survived | Predicted: Survived |
|---|---:|---:|
| **Actual: Not Survived** | 100 | 10 |
| **Actual: Survived** | 23 | 46 |

<p align="center">
  <img src="reports/figures/confusion_matrix.png" alt="Confusion Matrix" width="300"/>
  <img src="reports/figures/roc_curve.png" alt="ROC Curve" width="300"/>
</p>

### Feature importance

<p align="center">
  <img src="reports/figures/feature_importance.png" alt="Feature Importance" width="400"/>
</p>

---

## 📈 Statistical Analysis

Hypothesis tests confirmed strong relationships between passenger characteristics and survival:

| Test | Statistic | P-Value | Significant |
|---|---:|---:|:---:|
| Chi-Square: Gender vs Survival | 260.72 | < 0.001 | ✅ |
| Chi-Square: Class vs Survival | 102.89 | < 0.001 | ✅ |
| Mann-Whitney U: Fare | 129,951.5 | < 0.001 | ✅ |
| Welch T-Test: Age | -1.90 | 0.058 | ❌ |

**Interpretation:** Gender, passenger class, and fare are strongly associated with survival. Age alone is not a statistically significant predictor in this sample.

---

## 🗂️ Project Structure

```
titanic-survival-analysis/
│
├── data/
│   ├── raw/
│   │   └── titanic.csv              # Original dataset (891 records)
│   └── processed/
│       └── titanic_cleaned.csv      # Cleaned, model-ready dataset
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_statistical_analysis.ipynb
│   └── 05_machine_learning.ipynb
│
├── src/
│   └── preprocessing.py             # Reusable preprocessing module
│
├── models/
│   └── titanic_survival_model.joblib   # Final trained pipeline
│
├── reports/
│   ├── figures/                     # All visualizations (PNG)
│   │   ├── survival_distribution.png
│   │   ├── age_distribution.png
│   │   ├── fare_distribution.png
│   │   ├── survival_by_gender.png
│   │   ├── survival_by_class.png
│   │   ├── correlation_heatmap.png
│   │   ├── confusion_matrix.png
│   │   ├── roc_curve.png
│   │   └── feature_importance.png
│   ├── *.csv                        # Evaluation & statistical reports
│
├── .gitignore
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

# Run the notebooks in order: 01 → 05
```

### Quick prediction with the saved model

```python
import joblib

model = joblib.load("models/titanic_survival_model.joblib")
prediction = model.predict(new_passenger_data)[0]   # 0 or 1
probability = model.predict_proba(new_passenger_data)[0][1]  # survival probability
```

---

## 🧹 Data Cleaning Summary

| Issue | Action |
|---|---|
| `age` missing (19.87%) | Median imputation |
| `embarked` missing (0.22%) | Most-frequent imputation |
| `deck` missing (77.22%) | Dropped (too sparse) |
| Duplicate `alive` column | Dropped (target leakage) |
| Outliers in `fare` / `parch` | Capped via IQR method |

---

## 🛠️ Technologies Used

Python · JupyterLab · Pandas · NumPy · Matplotlib · Seaborn · SciPy · Statsmodels · Scikit-Learn · Joblib · Git & GitHub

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

## ⚠️ Limitations

- Statistical association ≠ causation.
- Preprocessing is fit on training data only to prevent data leakage.
- Small, historical dataset — results may not generalize to other populations.
- Model performance should be interpreted alongside the confusion matrix and ROC curve.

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

*Portfolio project built to demonstrate end-to-end data analysis and machine learning skills.*


