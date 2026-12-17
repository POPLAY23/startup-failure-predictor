# 🚀 Startup Failure Risk Predictor

An end-to-end Machine Learning classification project that predicts startup failure risk based on founder burnout, psychological indicators, operational metrics, and company financial health—complete with exploratory data analysis (EDA), class-imbalance handling, multi-model benchmarking, documentation, and an interactive **Streamlit** web application.

---

## 📁 Project Structure

```text
startup-failure-predictor/
├── app/
│   └── stream.py                                          # Interactive multi-model Streamlit web app
├── notebooks/
│   └── PROJECT_final.ipynb                                # Full EDA, preprocessing, SMOTE-Tomek & model benchmarking
├── docs/
│   ├── Startup-Failure-Risk-Predictor.pptx                # Project presentation slides
│   └── Startup_Founder_Burnout_Dataset_Documentation.pdf  # Dataset schema & feature documentation
├── requirements.txt                                       # Python dependencies
├── .gitignore
└── README.md
```

---

## 📊 Dataset Overview

- **Size:** 50,000 startup records across **29 columns** (founder profile, work-life & burnout scores, funding stage, runway, revenue growth, employee turnover, and economic climate).
- **Target Variable:** `Startup_Failure_Flag` (`0` = Survived / Low Risk, `1` = Failed / High Risk).
- **Class Distribution:** Imbalanced (~76% Class `0` / ~24% Class `1`).
- See [Dataset Documentation](docs/Startup_Founder_Burnout_Dataset_Documentation.pdf) for full feature descriptions.

---

## 🔍 Key EDA & Preprocessing Highlights

1. **Data Leakage Prevention:** Identified and dropped `Shutdown_Probability` (0.82 correlation with the target) to prevent target leakage.
2. **Outlier Handling:** Detected extreme outliers in `Team_Size` (up to 800) and capped them using the IQR method.
3. **Feature Scaling & Encoding:** Applied `RobustScaler` for numerical features and `OneHotEncoder` for categorical variables.
4. **Multicollinearity Analysis:** Analyzed strong inter-correlations among `Stress_Score`, `Decision_Fatigue_Score`, `Burnout_Score`, `Work_Life_Balance_Score`, and `Employee_Turnover_Percent`.
5. **Class Imbalance Mitigation:** Applied **SMOTE + Tomek Links (`SMOTETomek`)** on the training set (balancing to 30,458 samples per class) and compared model performance before and after resampling.

---

## 📈 Model Benchmarking Results

Eight classifiers were trained and evaluated on the held-out test set using **Accuracy, Precision, Recall, F1-Score, and ROC-AUC** (after `SMOTETomek` resampling):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AdaBoost** | 0.8820 | 0.7227 | 0.8158 | **0.7664** | 0.9447 |
| **Logistic Regression** | 0.8725 | 0.6807 | 0.8715 | 0.7644 | **0.9489** |
| **Gradient Boosting** | 0.8801 | 0.7185 | 0.8133 | 0.7630 | 0.9459 |
| **Random Forest** | 0.8811 | 0.7370 | 0.7758 | 0.7559 | 0.9380 |
| **XGBoost** | **0.8821** | **0.7558** | 0.7434 | 0.7495 | 0.9422 |
| **Neural Network (MLP)** | 0.8648 | 0.6806 | 0.8108 | 0.7400 | 0.9323 |
| **Decision Tree** | 0.8346 | 0.6141 | 0.8154 | 0.7006 | 0.9099 |
| **K-Nearest Neighbors** | 0.7822 | 0.5246 | **0.8778** | 0.6567 | 0.8793 |

- **Best overall F1-Score:** AdaBoost (`0.7664` F1, `0.9447` ROC-AUC)
- **Best ROC-AUC & high Recall:** Logistic Regression (`0.9489` ROC-AUC, `87.2%` Recall)
- **Best Precision & Accuracy:** XGBoost (`0.7558` Precision, `88.2%` Accuracy)

---

## 🖥️ Streamlit Web Application

The interactive app in [`app/stream.py`](app/stream.py) allows users to select between 4 trained models (**Logistic Regression**, **AdaBoost**, **XGBoost**, **MLP Neural Network**) and input 26 founder, startup, and psychological metrics for instant failure-risk prediction.

---

## ⚙️ Getting Started

### 1. Clone the repository & install dependencies
```bash
git clone https://github.com/POPLAY23/startup-failure-predictor.git
cd startup-failure-predictor
pip install -r requirements.txt
```

### 2. Explore or run the notebook
Place `startup.csv` in the working directory and open the notebook:
```bash
jupyter notebook notebooks/PROJECT_final.ipynb
```

### 3. Run the Streamlit app
Make sure the exported model files (`logistic_regression.pkl`, `adaboost.pkl`, `xgboost.pkl`, `mlp_neural_network.pkl`) are present in your working directory, then run:
```bash
streamlit run app/stream.py
```

---

## 📎 Presentation & Documentation

- **Slides:** [`docs/Startup-Failure-Risk-Predictor.pptx`](docs/Startup-Failure-Risk-Predictor.pptx)
- **Dataset Documentation:** [`docs/Startup_Founder_Burnout_Dataset_Documentation.pdf`](docs/Startup_Founder_Burnout_Dataset_Documentation.pdf)
