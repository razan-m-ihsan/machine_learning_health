# file: neonatal_rf_pipeline.py
import pandas as pd
import numpy as np
from collections import Counter
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay

# Optional: SMOTE if you want to oversample minority class
# pip install imbalanced-learn
try:
    from imblearn.over_sampling import SMOTE
    use_smote = True
except Exception:
    use_smote = False

# 1) Load data (use path relative to this script so it works on Windows)
data_path = Path(__file__).resolve().parent / 'neonatal_mortality_dataset.csv'
df = pd.read_csv(data_path)
print("Shape:", df.shape)
print(df.head())

# 2) Basic info
print(df.info())
print(df.describe(include='all').T)
print("Missing values per column:\n", df.isnull().sum())

# 3) Identify target and features
target_col = 'Neonatal_Outcome'
X = df.drop(columns=[target_col])
y = df[target_col].copy()

le = LabelEncoder()
y_enc = le.fit_transform(y)
print("Target classes mapping:", dict(zip(le.classes_, le.transform(le.classes_))))
print("Class distribution:", Counter(y_enc))

# 4) Feature grouping
num_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object','category']).columns.tolist()
print("Numerical cols:", num_cols)
print("Categorical cols:", cat_cols)

# 5) Pipelines
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)
])

# 6) Option: handle imbalance (choose one strategy)
# - use class_weight='balanced' in RandomForest OR
# - use SMOTE inside a pipeline (requires imblearn)
# I'll show class_weight example (robust and simple).
rf = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1)

# If you want to use SMOTE, you can insert it between preprocessing and classifier (requires imblearn pipeline)
# from imblearn.pipeline import Pipeline as ImbPipeline
# pipeline = ImbPipeline([('pre', preprocessor), ('smote', SMOTE(random_state=42)), ('clf', rf)])

pipeline = Pipeline([('pre', preprocessor), ('clf', rf)])

# 7) Train/test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
print("Train distribution:", Counter(y_train), "Test distribution:", Counter(y_test))

# 8) Baseline fit
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]
print("BASELINE Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))
print("BASELINE ROC AUC:", roc_auc_score(y_test, y_proba))

# 9) Feature importances (recover feature names)
# After preprocessor fit, get ohe names:
ohe = pipeline.named_steps['pre'].named_transformers_['cat'].named_steps['onehot']
ohe_names = list(ohe.get_feature_names_out(cat_cols))
feat_names = num_cols + ohe_names
importances = pipeline.named_steps['clf'].feature_importances_
feat_imp = pd.DataFrame({'feature': feat_names, 'importance': importances}).sort_values('importance', ascending=False)
print("Top features:\n", feat_imp.head(20))

# 10) ROC curve and Confusion Matrix
RocCurveDisplay.from_estimator(pipeline, X_test, y_test)
plt.title("ROC Curve - Baseline RF")
plt.show()

ConfusionMatrixDisplay.from_estimator(pipeline, X_test, y_test, display_labels=le.classes_)
plt.title("Confusion Matrix - Baseline RF")
plt.show()

# 11) Hyperparameter tuning (RandomizedSearchCV - faster than Grid)
param_dist = {
    'clf__n_estimators': [100, 200, 300],
    'clf__max_depth': [None, 6, 12, 20],
    'clf__min_samples_split': [2, 5, 10],
    'clf__max_features': ['sqrt', 'log2', None]
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rand = RandomizedSearchCV(pipeline, param_dist, n_iter=16, scoring='roc_auc', cv=cv, random_state=42, n_jobs=-1, verbose=1)
rand.fit(X_train, y_train)
print("Best params (RandomizedSearch):", rand.best_params_)
print("Best CV ROC AUC:", rand.best_score_)

best_model = rand.best_estimator_
y_pred_best = best_model.predict(X_test)
y_proba_best = best_model.predict_proba(X_test)[:,1]
print("BEST Classification Report:")
print(classification_report(y_test, y_pred_best, target_names=le.classes_))
print("BEST Test ROC AUC:", roc_auc_score(y_test, y_proba_best))

# 12) Save model and label encoder
out_model_path = Path(__file__).resolve().parent / 'rf_neonatal_model_final.pkl'
joblib.dump({'model': best_model, 'label_encoder': le}, out_model_path)
print(f"Saved model to {out_model_path}")

# 13) Extra recommendations (shap, calibration, threshold tuning) - not executed here
# - Calibrate probabilities (CalibratedClassifierCV) if you need well-calibrated risk scores
# - Use SHAP (pip install shap) for feature contributions per patient
# - Use nested CV for robust generalization estimate
# - If possible, validate on an external dataset
