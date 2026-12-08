import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

CSV_PATH = "WA_Fn-UseC_-Telco-Customer-Churn (1).csv"

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")
st.title("📊 Customer Churn Prediction System")
st.write("Explore telecom customer data, compare multiple ML algorithms, and predict churn risk.")


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_artifacts():
    return joblib.load("artifacts.pkl")


@st.cache_data
def load_data():
    df = pd.read_csv(CSV_PATH)
    df = df.drop("customerID", axis=1)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df[df["tenure"] != 0]
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    return df


@st.cache_resource
def test_probabilities(_art):
    """Churn probability on the test set for every model (computed once)."""
    return {n: m.predict_proba(_art["X_test"])[:, 1] for n, m in _art["models"].items()}


@st.cache_data
def feature_importance(model_name, _art):
    """Importance per original feature, works for any algorithm.
    Tree models -> built-in importances; Logistic Regression -> |coef|;
    KNN / SVM -> permutation importance."""
    pipe = _art["models"][model_name]
    clf, prep = pipe.named_steps["clf"], pipe.named_steps["prep"]
    if hasattr(clf, "feature_importances_") or hasattr(clf, "coef_"):
        names = prep.get_feature_names_out()
        vals = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])
        s = pd.Series(vals, index=names)
        # roll one-hot columns back up to the original feature name
        s.index = [n.split("__", 1)[1] for n in s.index]
        orig = _art["feature_columns"]
        s.index = [next((o for o in sorted(orig, key=len, reverse=True) if i == o or i.startswith(o + "_")), i)
                   for i in s.index]
        return s.groupby(level=0).sum().sort_values(ascending=False)
    pi = permutation_importance(pipe, _art["X_test"], _art["y_test"], scoring="roc_auc",
                                n_repeats=3, random_state=42, n_jobs=-1)
    return pd.Series(pi.importances_mean, index=_art["X_test"].columns).sort_values(ascending=False)


try:
    art = load_artifacts()
except FileNotFoundError:
    st.error("`artifacts.pkl` not found. Run `python train_models.py` first, then restart the app.")
    st.stop()

try:
    df = load_data()
except FileNotFoundError:
    st.error(f"Dataset `{CSV_PATH}` not found next to this script.")
    st.stop()

models, results = art["models"], art["results"]
X_test, y_test = art["X_test"], art["y_test"]
feature_columns = art["feature_columns"]
best_name = art["best_model_name"]
test_probs = test_probabilities(art)
model_names = list(models.keys())

page = st.sidebar.radio(
    "Choose Page",
    ["Home & Dataset", "Model Comparison", "Model Evaluation", "Prediction", "Batch Prediction"],
)

# ================================================================ PAGE 1
if page == "Home & Dataset":
    st.header("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{len(df):,}")
    c2.metric("Input Features", len(feature_columns))
    c3.metric("Overall Churn Rate", f"{(df['Churn'] == 'Yes').mean():.1%}")
    c4.metric("Avg Monthly Charge", f"${df['MonthlyCharges'].mean():.2f}")

    st.subheader("First 10 Customer Records")
    st.dataframe(df.head(10), use_container_width=True)

    a, b = st.columns(2)
    with a:
        st.subheader("Churn Distribution")
        st.bar_chart(df["Churn"].value_counts())
    with b:
        st.subheader("Churn Rate by Category")
        cat_feats = [c for c in df.select_dtypes(include=["object", "string"]).columns if c != "Churn"]
        feat = st.selectbox("Categorical feature", cat_feats,
                            index=cat_feats.index("Contract") if "Contract" in cat_feats else 0)
        rate = (df.assign(c=(df["Churn"] == "Yes")).groupby(feat)["c"].mean() * 100).sort_values()
        fig, ax = plt.subplots(figsize=(6, 3.6))
        rate.plot(kind="barh", color="#e07a5f", ax=ax)
        ax.set_xlabel("Churn rate (%)")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Numerical Feature Comparison")
    num_feat = st.selectbox("Numerical feature vs Churn:", ["tenure", "MonthlyCharges", "TotalCharges"])
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df, x="Churn", y=num_feat, hue="Churn", palette="Pastel1", legend=False, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

# ================================================================ PAGE 2
elif page == "Model Comparison":
    st.header("Model Comparison")
    st.write(f"{len(models)} algorithms trained on the same 70/30 stratified split with the same preprocessing, "
             "hyperparameter-tuned and cross-validated.")

    best = results.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Best model (ROC-AUC)", best["Model"])
    c2.metric("Its ROC-AUC", f"{best['ROC-AUC']:.3f}")
    c3.metric("Models compared", len(models))

    st.subheader("Leaderboard (threshold = 0.5)")
    show = results.drop(columns="Best Params")
    st.dataframe(
        show.style.format({c: "{:.3f}" for c in show.columns if c != "Model"})
            .highlight_max(subset=[c for c in show.columns if c not in ("Model", "CV ROC-AUC (std)")],
                           color="#cdeccd"),
        use_container_width=True, hide_index=True,
    )
    st.caption("Accuracy alone is misleading here: only ~27% of customers churn, so a model that always "
               "predicts 'Stay' scores ~73%. Recall, F1 and ROC-AUC show how well churners are actually caught.")

    left, right = st.columns(2)
    with left:
        st.subheader("Metric Comparison")
        metrics = st.multiselect("Metrics", ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                                 default=["Accuracy", "Recall", "F1", "ROC-AUC"])
        if metrics:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            results.set_index("Model")[metrics].plot(kind="bar", ax=ax, width=0.8)
            ax.set_ylim(0, 1)
            ax.set_xlabel("")
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            ax.legend(loc="lower right", fontsize=8)
            st.pyplot(fig)
            plt.close(fig)
    with right:
        st.subheader("ROC Curves (all models)")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for n in model_names:
            fpr, tpr, _ = roc_curve(y_test, test_probs[n])
            ax.plot(fpr, tpr, label=f"{n} ({roc_auc_score(y_test, test_probs[n]):.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=7, loc="lower right")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("5-Fold Cross-Validation ROC-AUC")
    cvd = results.sort_values("CV ROC-AUC (mean)")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(cvd["Model"], cvd["CV ROC-AUC (mean)"], xerr=cvd["CV ROC-AUC (std)"], color="teal", capsize=3)
    ax.set_xlim(max(0.5, cvd["CV ROC-AUC (mean)"].min() - 0.05), 1)
    ax.set_xlabel("Mean ROC-AUC (± std)")
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Tuned hyperparameters"):
        st.dataframe(results[["Model", "Best Params"]].astype({"Best Params": str}),
                     use_container_width=True, hide_index=True)

# ================================================================ PAGE 3
elif page == "Model Evaluation":
    st.header("Model Evaluation")
    sel = st.selectbox("Select algorithm", model_names, index=model_names.index(best_name))
    thr = st.slider("Decision threshold (probability above which a customer is flagged as churn)",
                    0.05, 0.95, 0.50, 0.01)

    proba = test_probs[sel]
    y_pred = (proba >= thr).astype(int)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
    c2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.2%}")
    c3.metric("Recall", f"{recall_score(y_test, y_pred):.2%}")
    c4.metric("F1", f"{f1_score(y_test, y_pred):.3f}")
    c5.metric("ROC-AUC", f"{roc_auc_score(y_test, proba):.3f}")
    st.caption("Lower the threshold to catch more churners (higher recall) at the cost of more false alarms.")

    a, b = st.columns(2)
    with a:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"], ax=ax)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        st.pyplot(fig)
        plt.close(fig)
    with b:
        st.subheader("Top 10 Most Important Features")
        imp = feature_importance(sel, art).head(10).sort_values()
        fig, ax = plt.subplots(figsize=(6, 4))
        imp.plot(kind="barh", color="teal", ax=ax)
        ax.set_xlabel("Importance")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Tree models: built-in importance · Logistic Regression: |coefficient| · KNN/SVM: permutation importance.")

    st.subheader("Classification Report")
    rep = classification_report(y_test, y_pred, target_names=["Stay (No)", "Churn (Yes)"],
                                output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(rep).transpose().round(3), use_container_width=True)

# ================================================================ PAGE 4
elif page == "Prediction":
    st.header("Predict Customer Churn")
    st.write("Enter a customer profile. Every algorithm scores it, so you can see where they agree.")

    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.number_input("Tenure (Months)", 1, 72, 12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    with col2:
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = st.number_input("Monthly Charges ($)", min_value=0.0, value=70.0)
        total = st.number_input("Total Charges ($)", min_value=0.0, value=float(round(70.0 * 12, 2)))

    st.divider()
    s1, s2 = st.columns([1, 2])
    chosen = s1.selectbox("Primary model", model_names, index=model_names.index(best_name))
    thr = s2.slider("Decision threshold", 0.05, 0.95, 0.50, 0.01,
                    help="Flag the customer as 'will churn' when churn probability is at or above this value.")

    if st.button("Predict Churn", type="primary"):
        row = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone_service, "MultipleLines": multiple_lines,
            "InternetService": internet_service, "OnlineSecurity": online_security,
            "OnlineBackup": online_backup, "DeviceProtection": device_protection,
            "TechSupport": tech_support, "StreamingTV": streaming_tv, "StreamingMovies": streaming_movies,
            "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment_method,
            "MonthlyCharges": monthly, "TotalCharges": total,
        }])[feature_columns]

        all_probs = {n: float(m.predict_proba(row)[0, 1]) for n, m in models.items()}
        p = all_probs[chosen]

        r1, r2 = st.columns(2)
        with r1:
            st.subheader(f"Result · {chosen}")
            if p >= thr:
                st.error(f"⚠️ High Risk: Customer likely to CHURN ({p:.1%} churn probability)")
            else:
                st.success(f"✅ Low Risk: Customer likely to STAY ({1 - p:.1%} stay probability)")
            votes = sum(v >= thr for v in all_probs.values())
            st.metric("Models predicting churn", f"{votes} of {len(all_probs)}")
            risk = "High" if p >= 0.6 else "Medium" if p >= 0.35 else "Low"
            st.write(f"**Risk band:** {risk}")
        with r2:
            st.subheader("Churn probability by model")
            comp = pd.Series(all_probs, name="Churn probability").sort_values()
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.barh(comp.index, comp.values, color=["#d62828" if v >= thr else "#2a9d8f" for v in comp.values])
            ax.axvline(thr, color="k", ls="--", lw=1)
            ax.set_xlim(0, 1)
            ax.set_xlabel("P(churn)   (dashed line = threshold)")
            st.pyplot(fig)
            plt.close(fig)

        with st.expander("Retention hints from this profile"):
            tips = []
            if contract == "Month-to-month":
                tips.append("Month-to-month contract is the strongest churn driver in this data: offer a discounted 1–2 year plan.")
            if internet_service == "Fiber optic" and tech_support == "No":
                tips.append("Fiber customers without Tech Support churn more: bundle a free support trial.")
            if payment_method == "Electronic check":
                tips.append("Electronic-check payers churn more: nudge toward automatic payment.")
            if tenure <= 12:
                tips.append("First-year customers are the most fragile: schedule an early check-in.")
            st.write("\n".join(f"- {t}" for t in tips) if tips else "No standard risk flags triggered for this profile.")

# ================================================================ PAGE 5
elif page == "Batch Prediction":
    st.header("Batch Prediction")
    st.write("Upload a CSV of customers (same columns as the Telco dataset, `Churn` and `customerID` optional) "
             "to score them all at once.")

    up = st.file_uploader("Upload CSV", type="csv")
    bm = st.selectbox("Model", model_names, index=model_names.index(best_name))
    bthr = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.01, key="bthr")

    if up is not None:
        raw = pd.read_csv(up)
        data = raw.copy()
        if "SeniorCitizen" in data and pd.api.types.is_numeric_dtype(data["SeniorCitizen"]):
            data["SeniorCitizen"] = data["SeniorCitizen"].map({0: "No", 1: "Yes"})
        if "TotalCharges" in data:
            data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
            data["TotalCharges"] = data["TotalCharges"].fillna(data["TotalCharges"].median())
        missing = [c for c in feature_columns if c not in data.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
        else:
            probs = models[bm].predict_proba(data[feature_columns])[:, 1]
            out = raw.copy()
            out["Churn_Probability"] = probs.round(4)
            out["Prediction"] = np.where(probs >= bthr, "Churn", "Stay")
            out["Risk_Band"] = pd.cut(probs, [-0.01, 0.35, 0.6, 1.0], labels=["Low", "Medium", "High"])

            c1, c2, c3 = st.columns(3)
            c1.metric("Customers scored", f"{len(out):,}")
            c2.metric("Predicted to churn", f"{(out['Prediction'] == 'Churn').sum():,}")
            c3.metric("Predicted churn rate", f"{(out['Prediction'] == 'Churn').mean():.1%}")

            st.dataframe(out.sort_values("Churn_Probability", ascending=False),
                         use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download predictions (CSV)", out.to_csv(index=False).encode(),
                               "churn_predictions.csv", "text/csv")

st.sidebar.divider()
st.sidebar.caption("Customer Churn Prediction App")
st.sidebar.caption(f"Compares {len(models)} algorithms · built with Streamlit & scikit-learn")
