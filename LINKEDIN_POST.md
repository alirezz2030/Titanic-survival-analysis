Just completed my Titanic Survival Analysis project — an end-to-end data analysis and machine learning portfolio project built with Python and Scikit-Learn. 🚢📊

🔍 What I did:
- Cleaned and explored the Titanic dataset (891 passengers, 15 features)
- Handled missing values (age 19.87% → median imputation; deck 77.22% → dropped)
- Ran statistical tests: Chi-Square (gender & class vs survival, p < 0.001), Mann-Whitney U (fare), Welch t-test (age)
- Engineered features: family size, traveling-alone status
- Compared 5 classifiers with stratified 5-fold CV
- Tuned Random Forest hyperparameters and saved the final pipeline as joblib

📈 Key results:
- Best model: Tuned Random Forest (ROC AUC 0.87 CV, 0.83 test)
- Test accuracy: 82% | Precision: 82% | Recall: 67% | F1: 0.74
- Survival insights: women 74% vs men 19%; 1st class 63% vs 3rd class 24%; traveling with family boosted survival to 51% vs 30% alone

📂 Full project on GitHub: github.com/alirezz2030/Titanic-survival-analysis
Includes 5 Jupyter notebooks, a reusable preprocessing module, 9 visualizations, and statistical reports.

#DataScience #MachineLearning #Python #Titanic #ScikitLearn #EDA #PortfolioProject #AI #DataAnalysis #LinkedIn
