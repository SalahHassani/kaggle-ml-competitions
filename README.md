# Kaggle Machine Learning Competitions

Practical machine learning projects built for Kaggle competitions. Each notebook follows the same structured workflow: data inspection, a leakage-safe train/hold-out split, exploratory analysis, statistical testing, feature engineering, scikit-learn pipelines, model comparison, hyperparameter tuning, hold-out evaluation and a final submission.

## Projects

| # | Competition | Problem type | Metric | Notebook |
|---|---|---|---|---|
| 01 | [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) | Binary classification | Accuracy | `titanic-machine-learning-from-disaster.ipynb` |
| 02 | [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) | Regression | RMSE of log price | `house-prices-advanced-regression-techniques.ipynb` |
| 03 | [Housing Prices Competition for Kaggle Learn Users](https://www.kaggle.com/competitions/home-data-for-ml-course) | Regression | MAE (USD) | `housing-prices-competition-kaggle-learn.ipynb` |

---

### 01. Titanic - Machine Learning from Disaster

**Goal:** predict which passengers survived the Titanic (891 training rows, 418 test rows).

- **EDA:** survival by sex, class, age, fare, family size and port; missing-value patterns
- **Statistical tests:** chi-square tests with Cramer's V, Mann-Whitney U, train/test distribution checks (KS tests, adversarial validation)
- **Features:** title from name, family size, travelling alone, cabin known, deck, log fare, child flag; age imputed by title and class inside the pipeline
- **Models:** Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Gradient Boosting, Hist Gradient Boosting, tuned with RandomizedSearchCV
- **Evaluation:** repeated stratified 5-fold CV, single hold-out check, confusion matrix, ROC curves, permutation importance

### 02. House Prices - Advanced Regression Techniques

**Goal:** predict sale prices of homes in Ames, Iowa from 79 features (1,460 training houses, 1,459 test houses).

- **Target:** modelled as log(SalePrice), which matches the competition metric
- **Data cleaning:** "NA = absent" handling (no garage, no pool, ...), lot frontage imputed by neighbourhood, documented outliers (GrLivArea > 4000) removed from training data only
- **Statistical tests:** Spearman correlations, Kruskal-Wallis with eta-squared for categorical features, train/test shift checks
- **Features:** total area, total bathrooms, house age, remodel flags, quality x area interactions, ordinal quality encoding, skew correction
- **Models:** Ridge, Lasso, ElasticNet, SVR, Kernel Ridge, Random Forest, Gradient Boosting, XGBoost (GPU when available), LightGBM
- **Ensembling:** blend and stacking of the best tuned models

### 03. Housing Prices Competition for Kaggle Learn Users

**Goal:** same Ames dataset, scored by mean absolute error in dollars.

- Reuses the House Prices pipeline (cleaning, features, leakage-safe preprocessing)
- Focuses on the **three strongest model families**: ElasticNet, Gradient Boosting and XGBoost, plus an average of the three
- Trains on log price but selects and reports models by **MAE in USD**

---

## Methodology

- **Split before exploring:** a stratified hold-out set is locked away before any analysis and used only once
- **No data leakage:** every fitted step (imputation, scaling, encoding, engineered statistics) lives inside a scikit-learn `Pipeline`, so it is refitted in every CV fold
- **Model selection by cross-validation**, not by hold-out or leaderboard score
- **Reproducible:** fixed random seeds; notebooks find the Kaggle data automatically (Kaggle, Colab or local `data/` folder)

## Technologies

Python, Jupyter Notebook, pandas, NumPy, Matplotlib, Seaborn, SciPy, scikit-learn, XGBoost, LightGBM, Kaggle Notebooks

## Repository Structure

    kaggle-ml-competitions/
    ├── README.md
    ├── .gitignore
    ├── titanic-machine-learning-from-disaster.ipynb
    ├── house-prices-advanced-regression-techniques.ipynb
    └── housing-prices-competition-kaggle-learn.ipynb

## How to Run

1. Open a notebook on Kaggle (add the competition data as input), in Google Colab, or locally.
2. Locally or in Colab, put `train.csv` and `test.csv` in a `data/` folder next to the notebook.
3. Run all cells. The final cell writes `submission.csv` in the competition's format.

---

**Author:** Wasay
