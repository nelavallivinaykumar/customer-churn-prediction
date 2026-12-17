"""Customer Churn Predictor. Start with python -m streamlit run app.py."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

# Resolve assets beside this script, even if Streamlit starts in another directory.
APP_DIR = Path(__file__).resolve().parent
MODEL_FILE = APP_DIR / "churn_model.pkl"
DATA_FILE = APP_DIR / "customer_churn_dataset.csv"

# -----------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📡",
    layout="wide",
)

# -----------------------------------------------------------------
# The fitted pipeline includes all feature transformations.
# -----------------------------------------------------------------
@st.cache_resource
def load_artifact(path, modified_ns):
    # The timestamp in the cache key lets Streamlit notice a rebuilt model.
    with path.open("rb") as file:
        artifact = pickle.load(file)
    if not isinstance(artifact, dict) or artifact.get("format_version") != 2:
        raise ValueError("This model uses an older file format.")
    return artifact


@st.cache_data
def load_data(path, modified_ns):
    return pd.read_csv(path)


try:
    artifact = load_artifact(MODEL_FILE, MODEL_FILE.stat().st_mtime_ns)
    model = artifact["model"]
    model_name = artifact["model_name"]
    target_encoder = artifact["target_encoder"]
    results_table = artifact["results_table"]
except FileNotFoundError:
    st.error(
        "Missing churn_model.pkl. Extract the entire ZIP and keep the model next "
        "to app.py. To rebuild it, follow the training steps in README.md."
    )
    st.stop()
except (OSError, ImportError, EOFError, pickle.UnpicklingError, AttributeError,
        KeyError, TypeError, ValueError) as exc:
    st.error(
        "Could not load churn_model.pkl. Use the model and requirements.txt "
        "from the same ZIP as app.py, then restart Streamlit."
    )
    st.caption(str(exc))
    st.stop()

# -----------------------------------------------------------------
# Title & intro
# -----------------------------------------------------------------
st.title("📡 Customer Churn Predictor")
st.caption("A simple end-to-end machine learning app — predict whether a telecom customer will churn.")

st.info(
    f"🏆 Currently serving predictions using **{model_name}**, the best model "
    f"found during training (out of 8 models compared)."
)

tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Model Performance", "🗂️ Explore Dataset"])

# ===================================================================
# TAB 1: PREDICTION
# ===================================================================
with tab1:
    st.subheader("Enter customer details")
    st.write("Fill in the details below and click **Predict** to see if this customer is likely to churn.")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.slider("Age", 18, 70, 35)
            tenure = st.slider("Tenure (months with company)", 0, 72, 12)
            monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 200.0, 70.0, step=1.0)

        with col2:
            total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 800.0, step=10.0)
            num_support_calls = st.slider("Number of Support Calls", 0, 15, 2)
            contract_type = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

        with col3:
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            tech_support = st.radio("Has Tech Support?", ["Yes", "No"], horizontal=True)
            payment_method = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
            )

        submitted = st.form_submit_button("🔮 Predict Churn", width="stretch")

    if submitted:
        with st.spinner("Analyzing customer profile..."):
            # Build a raw input row matching the ORIGINAL training columns
            raw_input = pd.DataFrame([{
                "Age": age,
                "Tenure_Months": tenure,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                "NumSupportCalls": num_support_calls,
                "ContractType": contract_type,
                "InternetService": internet_service,
                "TechSupport": tech_support,
                "PaymentMethod": payment_method,
            }])

            # Pass raw values to the same fitted pipeline used during evaluation.
            prediction = model.predict(raw_input)[0]
            probability = float(model.predict_proba(raw_input)[0, 1])
            result_label = target_encoder.inverse_transform([prediction])[0]

        st.divider()
        if result_label == "Yes":
            st.warning(f"⚠️ This customer is **likely to churn** (probability: {probability:.1%})")
        else:
            st.success(f"✅ This customer is **likely to stay** (churn probability: {probability:.1%})")

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Churn Probability", f"{probability:.1%}")
        col_b.metric("Prediction", result_label)
        col_c.metric("Model Used", model_name)

        st.progress(min(max(probability, 0.0), 1.0))
        st.caption("The bar above shows the churn risk level — closer to full means higher risk.")

# ===================================================================
# TAB 2: MODEL PERFORMANCE
# ===================================================================
with tab2:
    st.subheader("How well do our models perform?")
    st.write(
        "We trained **8 different classification algorithms** and compared them. "
        "Here's how they stack up on unseen test data:"
    )

    st.dataframe(
        results_table.style.highlight_max(
            subset=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"], color="lightgreen"
        ),
        width="stretch",
    )

    best_row = results_table.iloc[0]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{best_row['Accuracy']:.1%}")
    m2.metric("Precision", f"{best_row['Precision']:.1%}")
    m3.metric("Recall", f"{best_row['Recall']:.1%}")
    m4.metric("F1 Score", f"{best_row['F1 Score']:.1%}")
    m5.metric("ROC-AUC", f"{best_row['ROC-AUC']:.1%}")

    st.divider()
    st.subheader("Accuracy Comparison Across Models")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=results_table, x="Accuracy", y="Model", hue="Model",
                legend=False, palette="mako", ax=ax)
    ax.set_xlim(0, 1)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("ℹ️ What do these metrics mean?"):
        st.markdown("""
- **Accuracy** — Overall, what % of predictions were correct?
- **Precision** — Of the customers we *predicted* would churn, how many actually did?
- **Recall** — Of the customers who *actually* churned, how many did we correctly catch?
- **F1 Score** — A balance between Precision and Recall.
- **ROC-AUC** — How well the model separates churners from non-churners (closer to 1.0 is better).
        """)

# ===================================================================
# TAB 3: EXPLORE DATASET
# ===================================================================
with tab3:
    st.subheader("Take a peek at the training dataset")
    try:
        df = load_data(DATA_FILE, DATA_FILE.stat().st_mtime_ns)
        if df.empty or not {"Churn", "MonthlyCharges", "ContractType"}.issubset(df):
            raise ValueError("Missing rows or required columns.")
    except (OSError, ValueError) as exc:
        st.warning(
            "To explore the dataset, place the original customer_churn_dataset.csv "
            "beside app.py. You can still make predictions."
        )
        st.caption(str(exc))
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dataset rows", len(df))
        c2.metric("Churned", int((df["Churn"] == "Yes").sum()))
        c3.metric("Stayed", int((df["Churn"] == "No").sum()))
        c4.metric("Features", df.shape[1] - 2)

        st.dataframe(df.head(20), width="stretch")

        st.divider()
        col_x, col_y = st.columns(2)

        with col_x:
            st.write("**Churn by Contract Type**")
            fig1, ax1 = plt.subplots()
            sns.countplot(data=df, x="ContractType", hue="Churn", palette="Set2", ax=ax1)
            ax1.tick_params(axis="x", labelrotation=15)
            st.pyplot(fig1)
            plt.close(fig1)

        with col_y:
            st.write("**Monthly Charges Distribution**")
            fig2, ax2 = plt.subplots()
            sns.histplot(data=df, x="MonthlyCharges", hue="Churn", kde=True, palette="Set2", ax=ax2)
            st.pyplot(fig2)
            plt.close(fig2)

        st.success("Tip: Head to the **Predict** tab to try the model on your own custom customer profile!")

# -----------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ About this app")
    st.write(
        "This is a simple end-to-end machine learning demo: a telecom company's "
        "customer data is used to predict which customers are likely to churn."
    )
    st.markdown("**Pipeline steps covered:**")
    st.markdown("""
    - Data loading & cleaning
    - Missing value handling
    - Feature scaling & categorical encoding
    - Training 8 ML models
    - Evaluating & picking the best one
    - Deploying with Streamlit
    """)
    st.divider()
    st.caption("Built with ❤️ using Streamlit + scikit-learn")
