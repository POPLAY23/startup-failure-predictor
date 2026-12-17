# Startup Failure Risk Predictor

A tabular machine learning project for predicting startup failure risk by combining founder psychological/burnout indicators with operational and financial startup metrics, backed by an interactive multi-model Streamlit application.

---

## 1. Project Overview

Most startup risk analyses focus narrowly on financial and funding indicators while overlooking the human operational state of the founder. This project addresses **binary startup failure prediction** (`Startup_Failure_Flag`: `0` = Survived / Low Risk, `1` = Failed / High Risk) on a 50,000-row tabular dataset (`startup_founder_burnout_2026_final.csv`, loaded as `startup.csv` in the notebook) that combines:

- **Founder & firmographic attributes** (`Founder_Type`, `Founder_Age`, `Founder_Experience_Years`, `Industry`, `Funding_Stage`, `Work_Mode`, `Team_Size`, `Startup_Age_Months`, `Economic_Climate`)
- **Lifestyle & behavioral metrics** (`Weekly_Work_Hours`, `Sleep_Hours`, `Exercise_Days_Per_Week`, `Vacation_Days_Taken`)
- **Psychological & burnout indicators** (`Investor_Pressure_Score`, `Cofounder_Conflict_Score`, `Stress_Score`, `Decision_Fatigue_Score`, `Burnout_Score`, `Burnout_Level`, `Founder_Burnout_Flag`, `Work_Life_Balance_Score`, `Seeks_Mental_Health_Support`)
- **Business performance metrics** (`Monthly_Revenue_Growth_Percent`, `Runway_Months_Remaining`, `Product_Market_Fit_Score`, `Employee_Turnover_Percent`)

The project delivers an end-to-end exploratory analysis, preprocessing pipeline, controlled 8-model benchmark (comparing original imbalanced training vs. `SMOTETomek` resampling), and an interactive Streamlit inference interface (`app/stream.py`).

---

## 2. Project Architecture & Main Parts

### Repository Structure

```text
startup-failure-predictor/
├── app/
│   └── stream.py                                          # Multi-model Streamlit inference web app (26 input features)
├── notebooks/
│   └── PROJECT_final.ipynb                                # End-to-end EDA, preprocessing, resampling & 8-model benchmark
├── docs/
│   ├── Startup-Failure-Risk-Predictor.pptx                # Project presentation slides & evaluation takeaways
│   └── Startup_Founder_Burnout_Dataset_Documentation.pdf  # Synthetic dataset methodology & 29-column schema reference
├── requirements.txt                                       # Python package dependencies
├── .gitignore                                             # Ignores caches, virtualenvs, local CSVs, and .pkl artifacts
└── README.md
```

### End-to-End Pipeline Stages (`notebooks/PROJECT_final.ipynb`)

1. **Data Loading & Integrity Audit (Cells 1–9):**
   - Loads `startup.csv` (`50,000` rows × `29` columns).
   - Verifies **0 missing values** and **0 duplicate rows**; inspects dtypes (`15` float64, `6` int64, `8` string/categorical), summary statistics, and feature value distributions.
   - Identifies class imbalance in `Startup_Failure_Flag`: **76.27% Class `0`** (`38,133` rows) vs. **23.73% Class `1`** (`11,867` rows).

2. **Exploratory Data Analysis (Cells 10–23, 28):**
   - Visualizes numerical feature histograms, boxplots, a full correlation heatmap, bivariate scatter plots (`Stress_Score` vs. `Burnout_Score`, `Weekly_Work_Hours` vs. `Sleep_Hours`, `Startup_Age_Months` vs. `Team_Size` / `Founder_Experience_Years`), categorical countplots, target-stratified boxplots, and normalized stacked bar charts by `Industry`, `Funding_Stage`, `Work_Mode`, and `Economic_Climate`.
   - Top numerical predictors correlated with `Startup_Failure_Flag` (after leakage removal): `Burnout_Score` (`|r| = 0.506`), `Work_Life_Balance_Score` (`0.471`), `Employee_Turnover_Percent` (`0.450`), `Decision_Fatigue_Score` (`0.439`), `Stress_Score` (`0.425`), `Cofounder_Conflict_Score` (`0.415`), `Product_Market_Fit_Score` (`0.387`), and `Runway_Months_Remaining` (`0.384`).

3. **Outlier Capping & Data Leakage Removal (Cells 24, 35):**
   - Caps extreme `Team_Size` outliers (`max = 799`, Q1 = `6`, Q3 = `54`, IQR = `48`) using the `1.5 × IQR` rule (`upper = 126.0`, `lower = max(Q1 - 1.5*IQR, min)`), reducing `Team_Size` max to `126` and standard deviation from `112.42` to `40.08`.
   - Drops `Shutdown_Probability` (0.82 correlation with target — modeled shutdown probability) and `Shutdown_Risk` (risk category derived directly from `Shutdown_Probability`) to eliminate target leakage, leaving 26 predictor features.

4. **Categorical Encoding & Stratified Split (Cells 36–37):**
   - Encodes categorical predictors using `pd.get_dummies(X, drop_first=True, dtype=float)`.
   - Performs an **80/20 stratified train/test split** (`train_test_split(..., test_size=0.2, random_state=42, stratify=y)`) yielding `40,000` training rows and `10,000` held-out test rows.

5. **Skewness Analysis & Log Transformation (Cells 31–32, 38):**
   - Inspects per-feature skewness and KDE distributions on `x_train`.
   - Identifies right-skewed continuous features `Team_Size` (`skew = 1.30`) and `Founder_Experience_Years` (`skew = 1.12`) and applies `np.log1p` to both in `x_train` and `x_test` after splitting.

6. **Feature Scaling (Cells 39–40):**
   - Fits `RobustScaler()` exclusively on `x_train` across the 18 continuous numerical features (excluding binary `Founder_Burnout_Flag` and one-hot encoded dummies) and transforms `x_test` using the fitted scaler.

7. **Class-Imbalance Resampling (Cell 41):**
   - Applies `SMOTETomek(random_state=42)` strictly to `x_train, y_train`, balancing the training set to **30,458 samples per class** (`60,916` total) while keeping `x_test, y_test` untouched at the original class distribution.

8. **Model Training, Ensembling & Evaluation (Cells 42–48):**
   - Trains and evaluates **8 classifiers** spanning linear, single-tree, bagging ensemble, boosting ensembles, instance-based, and neural network families under **two controlled setups** on the identical held-out `x_test`:
     - **Setup A (Cell 43):** Trained on `SMOTETomek`-resampled data (`x_train_smt`, `y_train_smt`).
     - **Setup B (Cells 44–46):** Trained on the original imbalanced `x_train, y_train`, reporting separate `Recall (Major - 0)`, `Recall (Minor - 1)`, `Precision (Minor - 1)`, `F1 (Minor - 1)`, `Accuracy`, and `ROC-AUC`.
   - Computes training-set metrics (Cell 47) to compare against test performance for overfitting diagnostics.

9. **Pipeline Serialization & Streamlit Inference App (`app/stream.py` + Cell 51):**
   - Cell 51 contains a commented-out `Pipeline` + `ColumnTransformer` (`RobustScaler` + `OneHotEncoder(handle_unknown='ignore')`) export script that trains and serializes 4 models via `joblib.dump`: `logistic_regression.pkl`, `adaboost.pkl`, `xgboost.pkl`, and `mlp_neural_network.pkl`.
   - `app/stream.py` loads the selected `.pkl` pipeline with `@st.cache_resource` and `joblib.load`, renders a 3-column form covering all 26 raw features, and returns real-time binary risk predictions (`Startup Failure: YES` / `NO`).

### Verified Benchmark Results (Held-Out Test Set, `n = 10,000`)

#### With `SMOTETomek` Resampling (Cell 43)

| Model | Family | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **AdaBoost** | Boosting Ensemble | 0.8820 | 0.7227 | 0.8158 | **0.7664** | 0.9447 |
| **Logistic Regression** | Linear | 0.8725 | 0.6807 | 0.8715 | 0.7644 | **0.9489** |
| **Gradient Boosting** | Boosting Ensemble | 0.8801 | 0.7185 | 0.8133 | 0.7630 | 0.9459 |
| **Random Forest** | Bagging Ensemble | 0.8811 | 0.7370 | 0.7758 | 0.7559 | 0.9380 |
| **XGBoost** | Gradient Boosted Trees | **0.8821** | **0.7558** | 0.7434 | 0.7495 | 0.9422 |
| **Neural Network (MLP)** | Feedforward NN | 0.8648 | 0.6806 | 0.8108 | 0.7400 | 0.9323 |
| **Decision Tree** | Single Tree | 0.8346 | 0.6141 | 0.8154 | 0.7006 | 0.9099 |
| **K-Nearest Neighbors** | Instance-Based | 0.7822 | 0.5246 | **0.8778** | 0.6567 | 0.8793 |

#### Without Resampling — Original Imbalanced Training Set (Cells 44–46)

| Model | Accuracy | Recall (Class 0) | Recall (Class 1) | Precision (Class 1) | F1 (Class 1) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Neural Network (MLP)** | 0.890 | 0.931 | **0.758** | 0.774 | **0.766** | 0.948 |
| **AdaBoost** | 0.889 | 0.939 | 0.731 | 0.788 | 0.758 | 0.946 |
| **Logistic Regression** | 0.890 | 0.939 | 0.730 | 0.789 | 0.759 | **0.949** |
| **XGBoost** | 0.886 | 0.935 | 0.729 | 0.777 | 0.752 | 0.942 |
| **Gradient Boosting** | **0.892** | 0.944 | 0.724 | 0.802 | 0.761 | 0.948 |
| **Decision Tree** | 0.865 | 0.928 | 0.662 | 0.741 | 0.699 | 0.909 |
| **Random Forest** | 0.882 | **0.951** | 0.661 | **0.809** | 0.728 | 0.938 |
| **K-Nearest Neighbors** | 0.860 | 0.933 | 0.624 | 0.745 | 0.679 | 0.883 |

---

## 3. Tech Stack & Libraries

| Library / Tool | Where Used | Role in Codebase |
| :--- | :--- | :--- |
| **Python 3** | Notebook & App | Core programming language for data processing, modeling, and app logic |
| **pandas** | `PROJECT_final.ipynb`, `stream.py` | CSV ingestion, schema/missing/duplicate audits, IQR clipping, skewness/correlation computation, `get_dummies` encoding, and inference `DataFrame` construction |
| **NumPy** | `PROJECT_final.ipynb` | Numerical operations and `np.log1p` transformation of right-skewed features |
| **Matplotlib & Seaborn** | `PROJECT_final.ipynb` | Histograms with KDE, correlation heatmaps, boxplots, scatter plots, countplots, and target-normalized stacked bar charts |
| **scikit-learn** | `PROJECT_final.ipynb` | `train_test_split`, `RobustScaler`, `OneHotEncoder`, `ColumnTransformer`/`Pipeline` (Cell 51 export script), 7 classifiers (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, `AdaBoostClassifier`, `KNeighborsClassifier`, `MLPClassifier`), and classification metrics (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `confusion_matrix`, `roc_curve`) |
| **XGBoost** | `PROJECT_final.ipynb` | `xgb.XGBClassifier(eval_metric='logloss')` gradient-boosted tree modeling |
| **imbalanced-learn** | `PROJECT_final.ipynb` | `SMOTETomek` hybrid oversampling + undersampling for training-set class balancing |
| **Joblib** | `PROJECT_final.ipynb`, `stream.py` | Model pipeline serialization (`joblib.dump`) and loading (`joblib.load`) |
| **Streamlit** | `app/stream.py` | Interactive multi-model web UI with sidebar model selector and `@st.cache_resource` model caching |
| **Jupyter Notebook** | `notebooks/PROJECT_final.ipynb` | Reproducible experimentation, visualization, and tabular metric reporting |

---

## 4. Key Engineering & Modeling Decisions (Why)

- **Explicit Data Leakage Removal (`Shutdown_Probability` & `Shutdown_Risk`):**
  - `Shutdown_Probability` had a `0.82` correlation with `Startup_Failure_Flag`, and `Shutdown_Risk` is a direct bucketed derivative of that probability. Keeping either would produce artificially inflated offline scores that fail in real-world forecasting where future shutdown probability is unknown at prediction time.
- **IQR Capping + `np.log1p` for Skewed Features (`Team_Size`, `Founder_Experience_Years`):**
  - `Team_Size` spanned `1` to `799` with heavy right skew (`1.30`), and `Founder_Experience_Years` had right skew (`1.12`). Capping `Team_Size` via the `1.5 × IQR` upper bound (`126`) followed by `np.log1p` (safe for zero values such as `0` years of experience) compresses extreme tails and stabilizes linear, distance-based (KNN), and neural network (MLP) models. Binary `Founder_Burnout_Flag` (`skew = 2.52`) was intentionally excluded from log transformation and scaling.
- **Why `RobustScaler` (Fit Only on `x_train`):**
  - `RobustScaler` centers features using the median and scales by the interquartile range (IQR), making it resistant to residual outliers compared to `StandardScaler` or `MinMaxScaler`. Fitting strictly on `x_train` and calling `.transform()` on `x_test` prevents test-distribution leakage.
- **Why `SMOTETomek` & Dual-Setup Benchmarking:**
  - Because failed startups represent only ~23.7% of records, relying on raw accuracy masks missed failure cases. `SMOTETomek` combines synthetic minority oversampling (SMOTE) with Tomek Link boundary cleaning to sharpen class separation.
  - Running both **resampled** and **non-resampled** evaluations on the **same unmodified test set** explicitly exposes the precision–recall trade-off: `SMOTETomek` raises minority-class recall across every model (e.g., Logistic Regression `0.730 → 0.872`, AdaBoost `0.731 → 0.816`) at a modest precision cost—critical when false negatives (failing to flag a high-risk startup) are more costly than false positives.
- **Diverse 8-Model Selection & Ensembling Strategy:**
  - Benchmarking linear (`LogisticRegression`), single-tree (`DecisionTreeClassifier`, depth-limited to `max_depth=6`), distance-based (`KNeighborsClassifier`, `k=5`), neural (`MLPClassifier`, `(64, 32)` hidden layers with `early_stopping=True`), **bagging** (`RandomForestClassifier`), and **boosting** (`AdaBoostClassifier`, `GradientBoostingClassifier`, `XGBClassifier`) models tests both linear and nonlinear decision boundaries.
  - Ensembling is implemented through tree-based **bagging** and **boosting** ensembles rather than a custom stacking/voting meta-ensemble. The results show that linear + boosting models (`LogisticRegression`, `AdaBoost`, `GradientBoosting`) achieve the best generalization (`0.945–0.949` ROC-AUC), whereas deeper unregularized tree ensembles (`RandomForest`, `XGBoost`) show larger train–test gaps.
- **Validation Strategy & Known Scope Boundaries:**
  - Validation uses a **stratified 80/20 holdout split** (`random_state=42`) plus internal validation via `MLPClassifier(early_stopping=True)`—no k-fold cross-validation or hyperparameter grid search is run in the current notebook.
  - Note on pipeline parity: active notebook evaluation uses `pd.get_dummies(drop_first=True)`, while the commented-out Cell 51 deployment export wraps `RobustScaler` and `OneHotEncoder(handle_unknown='ignore')` in a scikit-learn `Pipeline` + `ColumnTransformer` so `app/stream.py` can ingest raw categorical form inputs safely.

---

## 5. How to Run

### 1. Clone the Repository & Create a Virtual Environment

```bash
git clone https://github.com/POPLAY23/startup-failure-predictor.git
cd startup-failure-predictor

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Add the Dataset

Download the *Startup Founder Burnout & Failure Risk Dataset* (`startup_founder_burnout_2026_final.csv`, documented in [`docs/Startup_Founder_Burnout_Dataset_Documentation.pdf`](docs/Startup_Founder_Burnout_Dataset_Documentation.pdf)) and save it as `startup.csv` in the directory from which you execute the notebook.

### 3. Run the Analysis & Benchmarking Notebook

```bash
jupyter notebook notebooks/PROJECT_final.ipynb
```

> **Note:** To generate the 4 serialized model pipelines required by the Streamlit app (`logistic_regression.pkl`, `adaboost.pkl`, `xgboost.pkl`, `mlp_neural_network.pkl`), uncomment and run **Cell 51** in `notebooks/PROJECT_final.ipynb` with `startup.csv` in the working directory.

### 4. Launch the Streamlit Prediction App

Ensure the 4 `.pkl` files are in your current working directory, then run:

```bash
streamlit run app/stream.py
```

---

## 6. Skills Demonstrated

- **Python Programming:** Clean tabular data manipulation, iterative multi-model benchmarking loops, and interactive UI scripting (`pandas`, `numpy`, `streamlit`, `joblib`).
- **Exploratory Data Analysis & Visualization:** Multi-variable distribution, correlation, multicollinearity, outlier, and class-imbalance diagnostics (`matplotlib`, `seaborn`).
- **Data Preprocessing & Leakage Prevention:** Identifying and removing target leakage (`Shutdown_Probability`, `Shutdown_Risk`), IQR outlier capping, log1p skewness correction, one-hot encoding, and leakage-free `RobustScaler` fitting.
- **Imbalanced Classification Engineering:** Applying `SMOTETomek` strictly on training partitions and quantifying precision–recall trade-offs against an unresampled baseline.
- **Machine Learning & Ensembling:** Training and comparing 8 distinct algorithms across linear, tree, bagging (`RandomForest`), boosting (`AdaBoost`, `GradientBoosting`, `XGBoost`), KNN, and neural network (`MLPClassifier`) paradigms.
- **Model Evaluation & Diagnostics:** Going beyond raw accuracy using class-specific Recall, Precision, F1-Score, ROC-AUC, and train-vs.-test generalization checks.
- **ML Deployment & Documentation:** Packaging preprocessing + inference into scikit-learn `Pipeline` / `ColumnTransformer` artifacts served through a cached Streamlit app, backed by structured dataset documentation and presentation slides.
