"""
app.py — Streamlit Deployment App
Telecom Customer Churn Prediction
===================================
Run with:  streamlit run app.py

Features:
  - Single customer churn prediction
  - Batch CSV prediction
  - EDA Dashboard
  - Model Insights (feature importance & coefficients)
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from io import BytesIO

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, classification_report,
    roc_curve, ConfusionMatrixDisplay,
)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Telecom Churn Predictor",
    page_icon="📡",
    layout="wide",
)

# ── Feature columns (from deployment dataset) ────────────────────────────────
FEATURE_COLS = [
    "account_length", "voice_mail_plan", "voice_mail_messages",
    "international_plan", "day_mins", "day_calls", "day_charge",
    "evening_mins", "evening_calls", "evening_charge",
    "night_mins", "night_calls", "night_charge",
    "international_mins", "international_calls", "international_charge",
    "customer_service_calls", "total_charge",
]
TARGET_COL = "churn"

# Top 9 important features identified by Random Forest in the notebook
TOP_FEATURES = [
    "international_mins", "customer_service_calls", "total_charge",
    "day_charge", "evening_charge", "international_charge",
    "night_charge", "day_mins", "evening_mins",
]

MODEL_PATH = "models/rf_model.pkl"


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING / TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_or_train_model(df: pd.DataFrame):
    """
    Load saved model from disk if available.
    Otherwise train a Logistic Regression pipeline on the uploaded data
    (mirrors the final deployment model from the notebook).
    """
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            return model, None, None, None
        except Exception:
            pass

    # Train fresh model on uploaded data
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=4, stratify=y
    )

    steps = [
        ("scaler", StandardScaler()),
        ("logistic", LogisticRegression(class_weight={0: 0.1, 1: 0.9}, C=1.0,
                                        penalty="l2", max_iter=1000, random_state=4)),
    ]
    model = Pipeline(steps)
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_test


@st.cache_resource(show_spinner=False)
def train_rf_for_importance(df: pd.DataFrame):
    """Train a Random Forest to get feature importances."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.25, random_state=4, stratify=y)
    rf = RandomForestClassifier(
        n_estimators=100, class_weight={0: 0.1, 1: 0.9},
        random_state=4, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("📡 Churn Predictor")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Home", "📊 EDA Dashboard", "🔮 Single Prediction",
         "📂 Batch Prediction", "📈 Model Insights"],
    )
    st.markdown("---")
    uploaded = st.file_uploader(
        "Upload Dataset (CSV or XLSX)", type=["csv", "xlsx"], key="data_upload"
    )
    st.caption("Telecom Customer Churn | Binary Classification")


# ── Load data ─────────────────────────────────────────────────────────────────
df_global = None
if uploaded:
    if uploaded.name.endswith(".csv"):
        df_global = pd.read_csv(uploaded)
    else:
        df_global = pd.read_excel(uploaded)
    # Normalise column names
    df_global.columns = [c.lower().replace(" ", "_").replace(".", "_") for c in df_global.columns]
    st.sidebar.success(f"✅ {len(df_global):,} rows loaded")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("📡 Telecom Customer Churn Prediction")
    st.markdown(
        """
        A **binary classification system** that predicts whether a telecom customer will churn,
        enabling proactive retention campaigns before customers leave.

        ---
        ### 🎯 Business Objective
        Telecom companies face annual churn rates exceeding **10%**. This app helps identify
        at-risk customers using their usage patterns, billing data, and service plan details.

        ### 🤖 Model Pipeline
        - **Preprocessing:** StandardScaler for feature normalisation.
        - **Class Imbalance:** Handled via `class_weight = {0: 0.1, 1: 0.9}`.
        - **Algorithm:** Logistic Regression (best sensitivity/AUC tradeoff vs Random Forest).
        - **Feature Selection:** Top features identified via Random Forest importance scores.

        ### 📂 How to Use
        1. **Upload** the dataset CSV/XLSX from the sidebar.
        2. Explore data via the **EDA Dashboard**.
        3. Use **Single Prediction** to check one customer's churn risk.
        4. Use **Batch Prediction** to score an entire CSV file.
        5. Review **Model Insights** for feature importances and coefficients.
        """
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Rows", "~3,333")
    c2.metric("Features", "18")
    c3.metric("Target", "Churn (Binary)")
    c4.metric("Primary Metric", "ROC-AUC")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EDA DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA Dashboard":
    st.title("📊 EDA Dashboard")
    if df_global is None:
        st.info("👆 Upload the dataset from the sidebar to begin.")
        st.stop()

    df = df_global.copy()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Churn Overview", "Feature Distributions", "Correlation Heatmap", "Churn by Feature"]
    )

    with tab1:
        st.subheader("Churn Distribution")
        col1, col2 = st.columns([1, 2])
        churn_counts = df[TARGET_COL].value_counts()
        with col1:
            st.metric("Total Customers", f"{len(df):,}")
            st.metric("Churned", f"{churn_counts.get(1, 0):,} ({churn_counts.get(1,0)/len(df)*100:.1f}%)")
            st.metric("Retained", f"{churn_counts.get(0, 0):,} ({churn_counts.get(0,0)/len(df)*100:.1f}%)")
        with col2:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].bar(["Retained (0)", "Churned (1)"], churn_counts.values,
                        color=["steelblue", "tomato"], edgecolor="black", alpha=0.8)
            axes[0].set_title("Churn Count")
            axes[0].set_ylabel("Count")
            axes[1].pie(churn_counts.values, labels=["Retained", "Churned"],
                        autopct="%1.1f%%", colors=["steelblue", "tomato"], startangle=90)
            axes[1].set_title("Churn Proportion")
            st.pyplot(fig)

    with tab2:
        st.subheader("Feature Distribution")
        num_cols = [c for c in FEATURE_COLS if c in df.columns]
        feat = st.selectbox("Select Feature", num_cols)
        fig2, axes2 = plt.subplots(1, 2, figsize=(14, 4))
        axes2[0].hist(df[feat], bins=40, color="steelblue", edgecolor="black", alpha=0.7)
        axes2[0].axvline(df[feat].mean(), color="red", linestyle="--", label="Mean")
        axes2[0].axvline(df[feat].median(), color="green", linestyle="--", label="Median")
        axes2[0].set_title(f"Distribution of {feat}")
        axes2[0].legend()
        axes2[1].boxplot(df[feat], vert=True, patch_artist=True,
                         boxprops=dict(facecolor="lightblue"))
        axes2[1].set_title(f"Boxplot of {feat}")
        st.pyplot(fig2)
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean", f"{df[feat].mean():.3f}")
        c2.metric("Skewness", f"{df[feat].skew():.3f}")
        c3.metric("Std Dev", f"{df[feat].std():.3f}")

    with tab3:
        st.subheader("Correlation Heatmap")
        num_df = df[[c for c in FEATURE_COLS if c in df.columns] + [TARGET_COL]]
        corr = num_df.corr()
        fig3, ax3 = plt.subplots(figsize=(14, 10))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    linewidths=0.4, ax=ax3, square=True)
        ax3.set_title("Feature Correlation Heatmap")
        st.pyplot(fig3)

    with tab4:
        st.subheader("Mean Feature Value: Churned vs Retained")
        compare_feat = st.selectbox("Select Feature", num_cols, key="cmp")
        fig4, ax4 = plt.subplots(figsize=(8, 5))
        df.groupby(TARGET_COL)[compare_feat].mean().plot(
            kind="bar", ax=ax4, color=["steelblue", "tomato"],
            edgecolor="black", alpha=0.8
        )
        ax4.set_xticklabels(["Retained (0)", "Churned (1)"], rotation=0)
        ax4.set_title(f"Avg {compare_feat} by Churn Status")
        ax4.set_ylabel("Mean Value")
        st.pyplot(fig4)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: SINGLE PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Single Prediction":
    st.title("🔮 Single Customer Churn Prediction")
    st.markdown("Enter the customer's details below to predict churn probability.")

    if df_global is None:
        st.info("👆 Upload the dataset from the sidebar to train the model.")
        st.stop()

    with st.spinner("Loading/training model…"):
        model, _, _, _ = load_or_train_model(df_global)

    # ── Input Form ────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Account & Plan**")
        account_length = st.number_input("Account Length (days)", 0, 500, 100)
        voice_mail_plan = st.selectbox("Voice Mail Plan", [0, 1], format_func=lambda x: "Yes" if x else "No")
        voice_mail_messages = st.number_input("Voice Mail Messages", 0, 50, 0)
        international_plan = st.selectbox("International Plan", [0, 1], format_func=lambda x: "Yes" if x else "No")
        customer_service_calls = st.number_input("Customer Service Calls", 0, 10, 1)

    with col2:
        st.markdown("**Usage — Day & Evening**")
        day_mins = st.number_input("Day Minutes", 0.0, 400.0, 180.0)
        day_calls = st.number_input("Day Calls", 0, 200, 100)
        day_charge = st.number_input("Day Charge ($)", 0.0, 70.0, 30.0)
        evening_mins = st.number_input("Evening Minutes", 0.0, 400.0, 200.0)
        evening_calls = st.number_input("Evening Calls", 0, 200, 100)
        evening_charge = st.number_input("Evening Charge ($)", 0.0, 35.0, 17.0)

    with col3:
        st.markdown("**Usage — Night & International**")
        night_mins = st.number_input("Night Minutes", 0.0, 400.0, 200.0)
        night_calls = st.number_input("Night Calls", 0, 200, 100)
        night_charge = st.number_input("Night Charge ($)", 0.0, 18.0, 9.0)
        international_mins = st.number_input("International Minutes", 0.0, 30.0, 10.0)
        international_calls = st.number_input("International Calls", 0, 20, 4)
        international_charge = st.number_input("International Charge ($)", 0.0, 8.0, 2.7)
        total_charge = st.number_input("Total Charge ($)", 0.0, 120.0, 58.0)

    if st.button("🔮 Predict Churn", type="primary"):
        input_data = pd.DataFrame([{
            "account_length": account_length,
            "voice_mail_plan": voice_mail_plan,
            "voice_mail_messages": voice_mail_messages,
            "international_plan": international_plan,
            "day_mins": day_mins,
            "day_calls": day_calls,
            "day_charge": day_charge,
            "evening_mins": evening_mins,
            "evening_calls": evening_calls,
            "evening_charge": evening_charge,
            "night_mins": night_mins,
            "night_calls": night_calls,
            "night_charge": night_charge,
            "international_mins": international_mins,
            "international_calls": international_calls,
            "international_charge": international_charge,
            "customer_service_calls": customer_service_calls,
            "total_charge": total_charge,
        }])

        try:
            churn_prob = model.predict_proba(input_data)[0][1]
            churn_pred = model.predict(input_data)[0]
        except Exception:
            input_data = input_data[[c for c in FEATURE_COLS if c in input_data.columns]]
            churn_prob = model.predict_proba(input_data)[0][1]
            churn_pred = model.predict(input_data)[0]

        st.markdown("---")
        if churn_pred == 1:
            st.error(f"### ⚠️ High Churn Risk — Probability: **{churn_prob:.1%}**")
            st.markdown("**Recommended Action:** Immediately assign a retention agent and offer a personalised plan.")
        else:
            st.success(f"### ✅ Low Churn Risk — Probability: **{churn_prob:.1%}**")
            st.markdown("**Status:** Customer is likely to remain loyal. Monitor for changes.")

        # Gauge bar
        fig, ax = plt.subplots(figsize=(6, 1.2))
        ax.barh(["Churn Risk"], [churn_prob], color="tomato" if churn_prob > 0.5 else "steelblue", height=0.4)
        ax.barh(["Churn Risk"], [1 - churn_prob], left=[churn_prob],
                color="lightgrey", height=0.4)
        ax.set_xlim(0, 1)
        ax.axvline(0.5, color="black", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Churn Probability")
        ax.set_title(f"Churn Probability: {churn_prob:.1%}")
        st.pyplot(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: BATCH PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📂 Batch Prediction":
    st.title("📂 Batch Customer Churn Prediction")
    st.markdown(
        "Upload a CSV file (without the `churn` column) to get churn predictions for all customers."
    )

    if df_global is None:
        st.info("👆 Upload the training dataset from the sidebar first.")
        st.stop()

    batch_file = st.file_uploader("Upload Batch CSV", type=["csv"], key="batch_upload")

    if batch_file:
        batch_df = pd.read_csv(batch_file)
        batch_df.columns = [c.lower().replace(" ", "_").replace(".", "_") for c in batch_df.columns]
        st.success(f"✅ {len(batch_df):,} customer records loaded.")

        with st.spinner("Loading model and scoring customers…"):
            model, _, _, _ = load_or_train_model(df_global)

        available_features = [c for c in FEATURE_COLS if c in batch_df.columns]
        input_batch = batch_df[available_features]

        churn_probs = model.predict_proba(input_batch)[:, 1]
        churn_preds = model.predict(input_batch)

        result_df = batch_df.copy()
        result_df["churn_probability"] = np.round(churn_probs, 4)
        result_df["churn_prediction"] = churn_preds
        result_df["risk_label"] = result_df["churn_prediction"].map(
            {0: "✅ Low Risk", 1: "⚠️ High Risk"}
        )

        # Summary
        high_risk = (churn_preds == 1).sum()
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Customers", f"{len(result_df):,}")
        col2.metric("High Churn Risk", f"{high_risk:,} ({high_risk/len(result_df)*100:.1f}%)")
        col3.metric("Low Churn Risk", f"{len(result_df) - high_risk:,}")

        st.dataframe(
            result_df[["churn_probability", "churn_prediction", "risk_label"] + available_features]
            .sort_values("churn_probability", ascending=False),
            use_container_width=True, height=400,
        )

        # Distribution of churn probabilities
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.hist(churn_probs, bins=40, color="tomato", edgecolor="black", alpha=0.7)
        ax.axvline(0.5, color="black", linestyle="--", label="Decision threshold (0.5)")
        ax.set_title("Distribution of Churn Probabilities")
        ax.set_xlabel("Churn Probability")
        ax.set_ylabel("Count")
        ax.legend()
        st.pyplot(fig)

        # Download
        csv_bytes = result_df.to_csv(index=False).encode()
        st.download_button(
            "⬇️ Download Predictions CSV",
            data=csv_bytes,
            file_name="churn_predictions.csv",
            mime="text/csv",
        )
    else:
        st.info("👆 Upload a batch CSV to score.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Insights":
    st.title("📈 Model Insights")
    if df_global is None:
        st.info("👆 Upload the dataset from the sidebar to begin.")
        st.stop()

    tab1, tab2, tab3 = st.tabs(["Feature Importance", "Model Performance", "Logistic Coefficients"])

    with tab1:
        st.subheader("Random Forest Feature Importances")
        with st.spinner("Training Random Forest for feature importances…"):
            rf = train_rf_for_importance(df_global)

        feat_names = [c for c in FEATURE_COLS if c in df_global.columns]
        importances = rf.feature_importances_
        fi_df = pd.DataFrame({
            "Feature": feat_names,
            "Importance (%)": importances * 100
        }).sort_values("Importance (%)", ascending=False).reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(fi_df["Feature"], fi_df["Importance (%)"], color="steelblue", edgecolor="black")
        ax.set_title("Feature Importances — Random Forest")
        ax.set_xlabel("Importance (%)")
        ax.invert_yaxis()
        st.pyplot(fig)

        st.dataframe(fi_df.style.format({"Importance (%)": "{:.2f}"}), use_container_width=True)

    with tab2:
        st.subheader("Model Evaluation on Test Set")
        with st.spinner("Training and evaluating model…"):
            model, X_train, X_test, y_test = load_or_train_model(df_global)

        if X_test is not None:
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_prob)

            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained", "Churned"])
            disp.plot(ax=axes2[0], cmap="Blues", colorbar=False)
            axes2[0].set_title("Confusion Matrix")

            fpr, tpr, _ = roc_curve(y_test, y_prob)
            axes2[1].plot(fpr, tpr, color="tomato", lw=2, label=f"AUC = {auc:.3f}")
            axes2[1].plot([0, 1], [0, 1], "k--", lw=1)
            axes2[1].set_xlabel("False Positive Rate")
            axes2[1].set_ylabel("True Positive Rate (Sensitivity)")
            axes2[1].set_title("ROC Curve")
            axes2[1].legend()
            st.pyplot(fig2)

            st.metric("ROC-AUC", f"{auc:.3f}")
            st.text(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))
        else:
            st.info("Model was loaded from disk — test set not available. Re-upload data to generate metrics.")

    with tab3:
        st.subheader("Logistic Regression Coefficients")
        with st.spinner("Training model…"):
            model, X_train, _, _ = load_or_train_model(df_global)

        try:
            lr = model.named_steps["logistic"]
            feat_names_used = [c for c in FEATURE_COLS if c in df_global.columns]
            coef_df = pd.DataFrame({
                "Feature": feat_names_used,
                "Coefficient": lr.coef_[0],
                "Abs Coefficient": np.abs(lr.coef_[0]),
            }).sort_values("Abs Coefficient", ascending=False).reset_index(drop=True)

            fig3, ax3 = plt.subplots(figsize=(10, 7))
            colors = ["tomato" if c > 0 else "steelblue" for c in coef_df["Coefficient"]]
            ax3.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors, edgecolor="black")
            ax3.axvline(0, color="black", linewidth=0.8)
            ax3.set_title("Logistic Regression Coefficients\n(Red = increases churn risk, Blue = decreases)")
            ax3.invert_yaxis()
            st.pyplot(fig3)

            st.dataframe(
                coef_df[["Feature", "Coefficient"]].style.format({"Coefficient": "{:.4f}"}),
                use_container_width=True,
            )
        except Exception as e:
            st.warning(f"Could not extract coefficients: {e}")
