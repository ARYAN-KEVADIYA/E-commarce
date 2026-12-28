
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="E-Commerce Return Prediction",
    page_icon="🛒",
    layout="wide"
)

MODEL_PATH = "best_ecommerce_model.pkl"
DATA_PATH = "ecommerce_clean_feature_engineered.csv"

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)

model = load_model()
data = load_data()

# ---------------- HEADER ----------------
st.title("🛒 E-Commerce Return Prediction")
st.caption("Machine Learning | EDA | Feature Engineering | Return Prediction")

if model is None:
    st.error("Model file not found. Add best_ecommerce_model.pkl to the project folder.")
    st.stop()

if data is None:
    st.error("Cleaned dataset not found. Add ecommerce_clean_feature_engineered.csv.")
    st.stop()

# ---------------- SIDEBAR ----------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Data Analysis",
        "Single Prediction",
        "Batch Prediction",
        "About Project"
    ]
)

# ---------------- DASHBOARD ----------------
if page == "Dashboard":

    st.header("📊 E-Commerce Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{len(data):,}")
    col2.metric("Total Features", len(data.columns))

    if "total_amount" in data.columns:
        col3.metric(
            "Total Sales",
            f"{data['total_amount'].sum():,.2f}"
        )
    else:
        col3.metric("Total Sales", "N/A")

    if "is_returned" in data.columns:
        return_rate = data["is_returned"].mean() * 100
        col4.metric("Return Rate", f"{return_rate:.2f}%")
    else:
        col4.metric("Return Rate", "N/A")

    st.subheader("Dataset Preview")
    st.dataframe(data.head(100), use_container_width=True)

    if "is_returned" in data.columns:
        st.subheader("Return Distribution")

        counts = data["is_returned"].value_counts().rename(
            index={0: "Not Returned", 1: "Returned"}
        )

        st.bar_chart(counts)

# ---------------- DATA ANALYSIS ----------------
elif page == "Data Analysis":

    st.header("📈 Data Analysis")

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    col1.write("Dataset Shape")
    col1.write(data.shape)

    col2.write("Missing Values")
    col2.write(int(data.isnull().sum().sum()))

    st.subheader("Statistical Summary")
    st.dataframe(
        data.describe(include="all").T,
        use_container_width=True
    )

    st.subheader("Select Column")

    selected_column = st.selectbox(
        "Choose a column",
        data.columns
    )

    st.write("Value Counts")
    st.dataframe(
        data[selected_column].value_counts(dropna=False).head(30)
    )

    if pd.api.types.is_numeric_dtype(data[selected_column]):
        st.subheader("Distribution")
        st.bar_chart(data[selected_column].dropna().value_counts().sort_index())

# ---------------- PREDICTION FEATURES ----------------
elif page == "Single Prediction":

    st.header("🔮 Predict Order Return")

    # These are the same columns used during model training.
    drop_columns = [
        "order_id",
        "customer_id",
        "email",
        "order_notes",
        "order_date",
        "is_returned"
    ]

    feature_columns = [
        col for col in data.columns
        if col not in drop_columns
    ]

    sample = data[feature_columns].iloc[0]

    categorical_columns = data[feature_columns].select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    numeric_columns = data[feature_columns].select_dtypes(
        include=np.number
    ).columns.tolist()

    with st.form("prediction_form"):

        st.subheader("Enter Order Details")

        user_input = {}

        col1, col2 = st.columns(2)

        for index, column in enumerate(feature_columns):

            container = col1 if index % 2 == 0 else col2

            with container:

                if column in categorical_columns:

                    options = (
                        data[column]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    options = sorted(options)

                    default_value = str(sample[column])

                    if not options:
                        user_input[column] = st.text_input(
                            column,
                            value=default_value
                        )
                    else:
                        default_index = (
                            options.index(default_value)
                            if default_value in options
                            else 0
                        )

                        user_input[column] = st.selectbox(
                            column.replace("_", " ").title(),
                            options,
                            index=default_index
                        )

                elif column in numeric_columns:

                    default_value = sample[column]

                    if pd.isna(default_value):
                        default_value = 0

                    user_input[column] = st.number_input(
                        column.replace("_", " ").title(),
                        value=float(default_value)
                    )

                else:
                    user_input[column] = st.text_input(
                        column,
                        value=str(sample[column])
                    )

        submitted = st.form_submit_button(
            "Predict Return",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [user_input],
            columns=feature_columns
        )

        try:
            prediction = model.predict(input_df)[0]

            st.subheader("Prediction Result")

            if int(prediction) == 1:
                st.error("⚠️ Prediction: Order may be RETURNED")
            else:
                st.success("✅ Prediction: Order may NOT be returned")

            if hasattr(model, "predict_proba"):
                probability = model.predict_proba(input_df)[0]

                st.write(
                    f"Not Returned Probability: {probability[0] * 100:.2f}%"
                )

                st.write(
                    f"Returned Probability: {probability[1] * 100:.2f}%"
                )

                st.progress(float(probability[1]))

        except Exception as error:
            st.error(f"Prediction error: {error}")

# ---------------- BATCH PREDICTION ----------------
elif page == "Batch Prediction":

    st.header("📂 Batch Return Prediction")

    st.write(
        "Upload a CSV containing the same feature columns used during model training."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        batch_data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data")
        st.dataframe(batch_data.head(), use_container_width=True)

        drop_columns = [
            "order_id",
            "customer_id",
            "email",
            "order_notes",
            "order_date",
            "is_returned"
        ]

        feature_columns = [
            col for col in data.columns
            if col not in drop_columns
        ]

        missing_columns = [
            col for col in feature_columns
            if col not in batch_data.columns
        ]

        if missing_columns:

            st.error(
                "Missing required columns: " +
                ", ".join(missing_columns)
            )

        else:

            if st.button("Run Batch Prediction"):

                try:
                    X_batch = batch_data[feature_columns]

                    predictions = model.predict(X_batch)

                    result = batch_data.copy()

                    result["predicted_is_returned"] = predictions

                    result["prediction_label"] = np.where(
                        predictions == 1,
                        "Returned",
                        "Not Returned"
                    )

                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(X_batch)

                        result["return_probability"] = probabilities[:, 1]

                    st.success("Batch prediction completed!")

                    st.dataframe(
                        result.head(100),
                        use_container_width=True
                    )

                    csv = result.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Download Prediction CSV",
                        data=csv,
                        file_name="ecommerce_predictions.csv",
                        mime="text/csv"
                    )

                except Exception as error:
                    st.error(f"Batch prediction error: {error}")

# ---------------- ABOUT ----------------
elif page == "About Project":

    st.header("ℹ️ About Project")

    st.write("""
    ### E-Commerce Return Prediction

    This project uses Machine Learning to predict whether
    an e-commerce order may be returned.

    **Technologies used:**
    - Python
    - Pandas and NumPy
    - Matplotlib and Seaborn
    - Scikit-learn
    - Joblib
    - Streamlit

    **Machine Learning workflow:**
    - Data Cleaning
    - Exploratory Data Analysis
    - Feature Engineering
    - Model Training
    - Model Evaluation
    - Model Deployment
    """)

    st.info(
        "This is a practice dataset. Predictions are for demonstration "
        "and should not be used for real business decisions."
    )
