# # Customer Churn Prediction - Multi-Model Training
# Trains and compares 7 algorithms with a leak-free preprocessing pipeline,
# cross-validation, light hyperparameter tuning and class-imbalance handling.
# Run top to bottom (works as a plain script, or as notebook cells in VS Code / Jupyter).

# %%
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:  # app still works without xgboost
    HAS_XGB = False

warnings.filterwarnings("ignore")

# >>> Change this to wherever your CSV lives (raw string avoids the "\M" warning)
#CSV_PATH = "WA_Fn-UseC_-Telco-Customer-Churn (1).csv"
RANDOM_STATE = 42
TUNE = True          # set False for a fast run without hyperparameter search

# %% [markdown]
# ## 1. Load & clean data

# %%
df = pd.read_csv("C:/Users/Sajida Shaikh/ML Project/WA_Fn-UseC_-Telco-Customer-Churn (1).csv")
df = df.drop("customerID", axis=1)
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df[df["tenure"] != 0].copy()                       # new customers, no charges yet
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

X = df.drop("Churn", axis=1)
y = df["Churn"]
print("Shape:", X.shape, "| churn rate: %.1f%%" % (y.mean() * 100))

# %% [markdown]
# ## 2. Split FIRST, then preprocess (the original notebook scaled before splitting,
# which leaks test-set statistics into training). Stratify keeps the 73/27 ratio.

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
)

num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = [c for c in X.columns if c not in num_cols]


def make_preprocessor():
    # One-hot (not label encoding) so linear / distance models don't read
    # categories like "Fiber optic" as having a numeric order.
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat_cols),
    ])

# %% [markdown]
# ## 3. Define the algorithms and their (small) search spaces
# Churn is ~27% of rows, so class weights are used to stop models from simply
# predicting "Stay" for everyone.

# %%
neg, pos = (y_train == 0).sum(), (y_train == 1).sum()

candidates = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__C": [0.01, 0.1, 1, 10]},
    ),
    "K-Nearest Neighbors": (
        KNeighborsClassifier(),
        {"clf__n_neighbors": [5, 11, 21, 31], "clf__weights": ["uniform", "distance"]},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__max_depth": [3, 5, 7, 10], "clf__min_samples_leaf": [10, 20, 50]},
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        {"clf__n_estimators": [200, 400], "clf__max_depth": [6, 8, 12, None],
         "clf__min_samples_leaf": [3, 5, 10]},
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.03, 0.05, 0.1],
         "clf__max_depth": [2, 3, 4]},
    ),
    "SVM (RBF)": (
        SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__C": [0.5, 1, 5], "clf__gamma": ["scale", 0.01]},
    ),
}
if HAS_XGB:
    candidates["XGBoost"] = (
        XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE,
                      scale_pos_weight=neg / pos, n_jobs=-1),
        {"clf__n_estimators": [150, 300], "clf__learning_rate": [0.03, 0.05, 0.1],
         "clf__max_depth": [2, 3, 5], "clf__subsample": [0.8, 1.0]},
    )

# %% [markdown]
# ## 4. Train, tune, cross-validate and evaluate every model

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
models, rows, roc_data = {}, [], {}

for name, (clf, grid) in candidates.items():
    pipe = Pipeline([("prep", make_preprocessor()), ("clf", clf)])

    if TUNE:
        search = RandomizedSearchCV(
            pipe, grid, n_iter=min(8, int(np.prod([len(v) for v in grid.values()]))),
            scoring="roc_auc", cv=3, random_state=RANDOM_STATE, n_jobs=-1,
        )
        search.fit(X_train, y_train)
        pipe, best_params = search.best_estimator_, search.best_params_
    else:
        pipe.fit(X_train, y_train)
        best_params = {}

    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
        "CV ROC-AUC (mean)": cv_auc.mean(),
        "CV ROC-AUC (std)": cv_auc.std(),
        "Best Params": {k.replace("clf__", ""): v for k, v in best_params.items()},
    })
    models[name] = pipe
    print(f"{name:22s} acc={rows[-1]['Accuracy']:.3f}  recall={rows[-1]['Recall']:.3f}  "
          f"F1={rows[-1]['F1']:.3f}  AUC={rows[-1]['ROC-AUC']:.3f}  CV-AUC={cv_auc.mean():.3f}")

results = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
best_model_name = results.loc[0, "Model"]
print("\nBest model by ROC-AUC:", best_model_name)
print(results.drop(columns="Best Params").round(3).to_string(index=False))

# %% [markdown]
# ## 5. Save everything the Streamlit app needs

# %%
artifacts = {
    "models": models,                    # fitted full pipelines (preprocess + classifier)
    "results": results,                  # comparison table
    "best_model_name": best_model_name,
    "X_test": X_test,                    # raw (unprocessed) test features
    "y_test": y_test,
    "num_cols": num_cols,
    "cat_cols": cat_cols,
    "feature_columns": X.columns.tolist(),
}
joblib.dump(artifacts, "artifacts.pkl", compress=3)
print("Saved artifacts.pkl")
