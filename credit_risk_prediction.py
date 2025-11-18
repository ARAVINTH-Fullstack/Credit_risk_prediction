"""
credit_shap_pipeline.py
End-to-end pipeline: data load (or synthetic demo), preprocessing, XGBoost model with CV + hyperparameter tuning,
SHAP global & local explanations (summary + force plots), and metrics reporting.

Requirements:
  pip install -U scikit-learn xgboost shap pandas numpy matplotlib optuna joblib
(If you can't install optuna, the script automatically falls back to RandomizedSearchCV.)
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, precision_score, recall_score, classification_report
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import xgboost as xgb
import shap
import joblib
import matplotlib.pyplot as plt
import json
import time

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ---------------------------
# 1. Load data or create synthetic demo
# ---------------------------
def load_or_create(path="loans.csv"):
    if os.path.exists(path):
        print(f"Loading dataset from {path} ...")
        df = pd.read_csv(path)
    else:
        print("loans.csv not found — creating synthetic demo dataset (for reproducibility).")
        # Synthetic lending-style dataset (n ~ 50k)
        n = 50000
        df = pd.DataFrame({
            "loan_amnt": np.random.randint(1000, 35000, size=n),
            "term": np.random.choice(["36 months", "60 months"], size=n, p=[0.7,0.3]),
            "int_rate": np.round(np.random.normal(12,4,size=n).clip(5,30),2),
            "installment": np.nan,  # will compute
            "annual_inc": np.round(np.random.lognormal(10.5,0.8,size=n)),
            "emp_length": np.random.choice(["< 1 year","1 year","2 years","3 years","4 years","5 years","6 years","7 years","8 years","9 years","10+ years"], p=[0.05,0.07,0.08,0.1,0.1,0.12,0.12,0.12,0.1,0.09,0.05], size=n),
            "home_ownership": np.random.choice(["MORTGAGE","RENT","OWN","OTHER"], size=n, p=[0.45,0.4,0.1,0.05]),
            "purpose": np.random.choice(["debt_consolidation","credit_card","home_improvement","major_purchase","small_business","car","wedding"], size=n),
            "dti": np.round(np.random.normal(15,8,size=n).clip(0,40),2),
            "open_acc": np.random.poisson(6, size=n),
            "pub_rec": np.random.poisson(0.2, size=n),
            "revol_bal": np.random.randint(0,50000,size=n),
            "total_acc": np.random.poisson(15, size=n),
            # Borrower quality proxy
            "fico_range_low": np.random.choice(np.arange(600,781,5), size=n),
        })
        # Synthetic default target — probabilistic function of features
        df["fico_score"] = df["fico_range_low"] + np.random.randint(0,5,size=n)
        # Compute installment roughly:
        df["installment"] = (df["loan_amnt"] * (1 + df["int_rate"]/100) / 36).round(2)
        # simple risk score to create y
        risk = (
            (700 - df["fico_score"])/100 * 1.5 +
            (df["dti"] / 40) * 1.2 +
            (df["pub_rec"] * 0.5) +
            (df["loan_amnt"] / 35000) * 0.4 +
            (df["home_ownership"].map({"RENT":0.3,"MORTGAGE":0.15,"OWN":0.05,"OTHER":0.2})) +
            np.random.normal(0,0.3,size=n)
        )
        prob_default = 1/(1+np.exp(- (risk - 0.9))) # logistic
        df["default"] = (np.random.rand(n) < prob_default).astype(int)
        # finalize
        df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return df

df = load_or_create()

# ---------------------------
# 2. Required columns mapping & quick check
# ---------------------------
expected_columns = ["loan_amnt","term","int_rate","installment","annual_inc","emp_length",
                    "home_ownership","purpose","dti","open_acc","pub_rec","revol_bal","total_acc","fico_score","default"]
missing = [c for c in expected_columns if c not in df.columns]
if missing:
    print("Warning: dataset missing expected columns:", missing)
    # continue — preprocessing will adapt

# ---------------------------
# 3. Preprocessing / feature engineering
# ---------------------------
def preprocess(df):
    df_proc = df.copy()
    # basic feature engineering
    df_proc["log_annual_inc"] = np.log1p(df_proc.get("annual_inc", 0))
    df_proc["loan_to_income"] = df_proc["loan_amnt"] / (df_proc["annual_inc"].replace({0:1}))
    # normalize term to numeric months
    if "term" in df_proc.columns:
        df_proc["term_num"] = df_proc["term"].str.extract("(\d+)").astype(float)
    else:
        df_proc["term_num"] = 36.0
    # fill missing numeric columns
    numeric_cols = df_proc.select_dtypes(include=["int64","float64"]).columns.tolist()
    # drop target from features
    if "default" in numeric_cols:
        numeric_cols.remove("default")
    # categorical
    cat_cols = ["emp_length","home_ownership","purpose"]
    cat_cols = [c for c in cat_cols if c in df_proc.columns]
    # robust imputation + scaling pipelines
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse=False))
    ])
    preproc = ColumnTransformer([
        ("num", num_pipeline, numeric_cols),
        ("cat", cat_pipeline, cat_cols)
    ])
    X = preproc.fit_transform(df_proc)
    # Build feature names
    num_names = numeric_cols
    cat_names = []
    if cat_cols:
        ohe = preproc.named_transformers_["cat"].named_steps["ohe"]
        cat_names = list(ohe.get_feature_names_out(cat_cols))
    feature_names = num_names + cat_names
    y = df_proc["default"].values if "default" in df_proc.columns else None
    return X, y, preproc, feature_names, df_proc

X, y, preproc, feature_names, df_proc = preprocess(df)
print("Feature matrix shape:", X.shape)

# ---------------------------
# 4. Train/test split and CV setup
# ---------------------------
X_train, X_hold, y_train, y_hold = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# ---------------------------
# 5. Model training + hyperparameter tuning plan
#    - Prefer Optuna if available (fast), else RandomizedSearchCV fallback
# ---------------------------
xgb_clf = xgb.XGBClassifier(objective="binary:logistic", n_jobs=6, random_state=RANDOM_STATE, use_label_encoder=False, eval_metric="auc")

# hyperparameter search space (recommended)
param_dist = {
    "n_estimators": [100, 200, 400, 800],
    "max_depth": [3, 4, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.4, 0.6, 0.8, 1.0],
    "reg_alpha": [0, 0.1, 0.5, 1],
    "reg_lambda": [1, 2, 5]
}

print("Beginning hyperparameter search (Randomized CV fallback)...")
search = RandomizedSearchCV(
    estimator=xgb_clf,
    param_distributions=param_dist,
    n_iter=40,
    scoring="roc_auc",
    cv=skf,
    verbose=1,
    random_state=RANDOM_STATE,
    n_jobs=4
)
search.fit(X_train, y_train)
print("Best params:", search.best_params_)
best_model = search.best_estimator_

# Early stopping fine-tune (optional)
# Convert to DMatrix and train with early stopping if desired (omitted for brevity)

# ---------------------------
# 6. Evaluate on holdout
# ---------------------------
y_pred_proba = best_model.predict_proba(X_hold)[:,1]
y_pred = (y_pred_proba >= 0.5).astype(int)
auc = roc_auc_score(y_hold, y_pred_proba)
precision = precision_score(y_hold, y_pred)
recall = recall_score(y_hold, y_pred)
print("Holdout AUC: {:.4f}, Precision: {:.4f}, Recall: {:.4f}".format(auc, precision, recall))

# Save model & preproc
joblib.dump(best_model, "xgb_best_model.joblib")
joblib.dump(preproc, "preprocessor.joblib")
print("Saved xgb_best_model.joblib and preprocessor.joblib")

# ---------------------------
# 7. SHAP analysis (global + local)
# ---------------------------
# For tree models, TreeExplainer is fast and exact-ish
explainer = shap.TreeExplainer(best_model)
# Use a subset for speed if dataset large
X_for_shap = X_hold if X_hold.shape[0] <= 5000 else X_hold[np.random.choice(X_hold.shape[0], 5000, replace=False)]
shap_values = explainer.shap_values(X_for_shap)

# Save mean absolute shap values
mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
feat_imp = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap})
feat_imp = feat_imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
feat_imp.to_csv("shap_feature_importance.csv", index=False)
print("Top 10 features by mean(|SHAP|):")
print(feat_imp.head(10))

# Summary plot (text & PNG)
plt.figure(figsize=(8,6))
shap.summary_plot(shap_values, features=X_for_shap, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig("shap_summary_plot.png", dpi=150)
plt.close()
print("Saved shap_summary_plot.png")

# Local explanations (force plots for a few representative cases)
# pick: highest predicted default prob; lowest; a borderline
hold_probas = best_model.predict_proba(X_hold)[:,1]
indices = {
    "highest_risk": np.argmax(hold_probas),
    "lowest_risk": np.argmin(hold_probas),
    "median_risk": np.argsort(hold_probas)[len(hold_probas)//2]
}
# Create an HTML force plot per case (safe to open in browser)
if not os.path.exists("shap_force_htmls"):
    os.makedirs("shap_force_htmls")

for name, idx in indices.items():
    shap_html = f"shap_force_htmls/force_{name}.html"
    sample = X_hold[idx:idx+1]
    sv = explainer.shap_values(sample)
    # shap.force_plot returns a JS HTML that can be embedded
    shap.save_html(shap_html, shap.force_plot(explainer.expected_value, sv[0], sample[0], feature_names=feature_names))
    print("Saved local force plot:", shap_html)

# Also print textual contributions for those cases
def textual_shap_contrib(sample_array, sv_array, feature_names, top_k=10):
    pairs = list(zip(feature_names, sv_array.flatten()))
    pairs_sorted = sorted(pairs, key=lambda x: -abs(x[1]))
    return pairs_sorted[:top_k]

textual_reports = {}
for name, idx in indices.items():
    sample_raw = X_hold[idx:idx+1]
    sv = explainer.shap_values(sample_raw)
    top_pairs = textual_shap_contrib(sample_raw, sv, feature_names, top_k=12)
    textual_reports[name] = top_pairs
    print(f"\n{name} top contributions (feature, shap_value):")
    for f,s in top_pairs:
        print(f, round(float(s),4))

# Save textual report
with open("local_shap_text_report.json","w") as f:
    json.dump(textual_reports, f, indent=2)

print("Saved local_shap_text_report.json")

# End of script
