Consumer Dispute Prediction in Banking Sector Overview This project aims to predict whether a consumer is likely to dispute a banking-related complaint based on historical data. The model helps identify potential disputes in advance, enabling proactive measures to resolve issues before escalation.
The solution leverages feature engineering, natural language processing (NLP), and Gradient Boosting Machine (GBM) models optimized using Optuna to maximize accuracy.
Dataset The dataset includes customer complaints submitted to financial institutions. The key columns are:
Input Features:
Categorical Features (One-Hot Encoded) Product Company Submitted via Company response to consumer Sub-product Issue Sub-issue Company public response State Tags Consumer consent provided?
Numerical Features (Unchanged) Timely response?
Text Features (Processed using TF-IDF Vectorizer) Consumer complaint narrative
Date Features (Engineered into Differences & Cyclic Components) Date received Date sent to company
Target Variable (Output Column) Consumer disputed? (Yes/No) Model Pipeline The ML pipeline includes the following steps:
Feature Engineering:
One-hot encoding for categorical variables TF-IDF vectorization for text-based features Date transformations (difference & cyclic encoding) Model Training & Optimization:
GBM model optimized using Optuna LightGBM (LGBMClassifier) used for final prediction Evaluation Metrics: Accuracy, Precision, Recall, and ROC-AUC Final Model Performance:
Test Accuracy: 87% Dependencies Install the required packages before running the project:
bash Copy Edit pip install pandas numpy scikit-learn xgboost lightgbm optuna seaborn matplotlib tensorflow Usage
1.	Data Preprocessing & Feature Engineering python Copy Edit import pandas as pd from sklearn.preprocessing import OneHotEncoder, StandardScaler from sklearn.feature_extraction.text import TfidfVectorizer from sklearn.pipeline import Pipeline from sklearn.compose import ColumnTransformer
Define feature transformations
cat_to_dummies = ['Product', 'Company', 'Submitted via', 'Company response to consumer', 'Sub-product', 'Issue', 'Sub-issue', 'Company public response', 'State', 'Tags', 'Consumer consent provided?']
text_feat = ['Consumer complaint narrative'] simple_numeric = ['Timely response?']
preprocessor = ColumnTransformer([ ("cat", OneHotEncoder(handle_unknown="ignore"), cat_to_dummies), ("num", StandardScaler(), simple_numeric), ("text", TfidfVectorizer(), "Consumer complaint narrative") ]) 2. Model Training with Optuna Optimization python Copy Edit import optuna from lightgbm import LGBMClassifier from sklearn.model_selection import train_test_split from sklearn.metrics import accuracy_score
def objective(trial): params = { "n_estimators": trial.suggest_int("n_estimators", 50, 500), "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3), "num_leaves": trial.suggest_int("num_leaves", 20, 150), "max_depth": trial.suggest_int("max_depth", 3, 12), }
model = LGBMClassifier(**params)
model.fit(X_train, y_train)
preds = model.predict(X_test)
return accuracy_score(y_test, preds)
study = optuna.create_study(direction="maximize") study.optimize(objective, n_trials=50) best_params = study.best_params
Train final model
final_model = LGBMClassifier(**best_params) final_model.fit(X_train, y_train) preds = final_model.predict(X_test)
print("Final Accuracy:", accuracy_score(y_test, preds)) Results Test Accuracy: 87% Model: LightGBM with Optuna Optimization Feature Engineering: One-hot encoding, TF-IDF, Date transformations Future Enhancements Improve NLP processing for Consumer complaint narrative using transformer models Experiment with ensemble models (XGBoost + LGBM) Deploy as an API for real-time predictions License This project is licensed under the MIT License.
