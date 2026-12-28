
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="E-Commerce Return Prediction",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "best_ecommerce_model.pkl"
DATA_PATH = "ecommerce_clean_feature_engineered.csv"

DROP_COLUMNS = [
    "order_id",
    "customer_id",
    "email",
    "order_notes",
    "order_date",
    "is_returned"
]

# =====================================================
# 2. LOAD MACHINE LEARNING MODEL
# =====================================================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None

    try:
        return joblib.load(MODEL_PATH)
    except Exception as error:
        st.error(f"Model loading error: {error}")
        return None


# =====================================================
# 3. LOAD DEFAULT DATASET
# =====================================================

@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None

    try:
        return pd.read_csv(DATA_PATH)
    except Exception as error:
        st.error(f"Dataset loading error: {error}")
        return None


model = load_model()
data = load_data()

# =====================================================
# 4. HEADER
# =====================================================

st.title("🛒 E-Commerce Return Prediction")

st.caption(
    "Machine Learning | Data Analysis | "
    "Feature Engineering | Return Prediction"
)

st.divider()

# =====================================================
# 5. MODEL CHECK
# =====================================================

if model is None:
    st.error(
        "Model file not found or could not be loaded. "
        "Please add best_ecommerce_model.pkl "
        "to your project folder."
    )
    st.stop()


# =====================================================
# 6. SIDEBAR DATASET UPLOAD
# =====================================================

st.sidebar.title("📌 Navigation")

st.sidebar.subheader("📂 Dataset Upload")

uploaded_dataset = st.sidebar.file_uploader(
    "Upload Cleaned Feature-Engineered CSV",
    type=["csv"],
    key="main_dataset"
)

if uploaded_dataset is not None:
    try:
        data = pd.read_csv(uploaded_dataset)
        st.sidebar.success("Dataset uploaded successfully!")
    except Exception as error:
        st.sidebar.error(f"CSV error: {error}")
        data = None

elif data is not None:
    st.sidebar.success("Default dataset loaded!")

else:
    st.sidebar.warning("Please upload your cleaned CSV.")


if data is None:
    st.info(
        "Upload ecommerce_clean_feature_engineered.csv "
        "from the sidebar to use the dashboard and prediction pages."
    )
    st.stop()


# =====================================================
# 7. FEATURE COLUMNS
# =====================================================

feature_columns = [
    column
    for column in data.columns
    if column not in DROP_COLUMNS
]

if not feature_columns:
    st.error("No model feature columns found in the dataset.")
    st.stop()


# =====================================================
# 8. NAVIGATION
# =====================================================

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


# =====================================================
# 9. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.header("📊 E-Commerce Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{len(data):,}"
    )

    col2.metric(
        "Total Features",
        len(data.columns)
    )

    if "total_amount" in data.columns:
        total_sales = pd.to_numeric(
            data["total_amount"],
            errors="coerce"
        ).sum()

        col3.metric(
            "Total Sales",
            f"{total_sales:,.2f}"
        )
    else:
        col3.metric("Total Sales", "N/A")

    if "is_returned" in data.columns:
        target = pd.to_numeric(
            data["is_returned"],
            errors="coerce"
        )

        return_rate = target.mean() * 100

        col4.metric(
            "Return Rate",
            f"{return_rate:.2f}%"
        )
    else:
        col4.metric("Return Rate", "N/A")

    st.divider()

    # Dataset Preview
    st.subheader("📋 Dataset Preview")

    st.dataframe(
        data.head(100),
        use_container_width=True
    )

    # Return Distribution
    if "is_returned" in data.columns:

        st.subheader("📈 Return Distribution")

        counts = data["is_returned"].value_counts(
            dropna=False
        )

        st.bar_chart(counts)

    # Category Analysis
    if "product_category" in data.columns:

        st.subheader("🛍️ Product Category Analysis")

        category_sales = data.groupby(
            "product_category"
        ).size()

        st.bar_chart(category_sales)

    # Sales by City
    if "city" in data.columns:

        st.subheader("🌆 Orders by City")

        city_orders = data["city"].value_counts().head(10)

        st.bar_chart(city_orders)


# =====================================================
# 10. DATA ANALYSIS
# =====================================================

elif page == "Data Analysis":

    st.header("📈 Data Analysis")

    # Dataset Information
    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Rows",
        f"{data.shape[0]:,}"
    )

    col2.metric(
        "Columns",
        data.shape[1]
    )

    col3.metric(
        "Missing Values",
        int(data.isnull().sum().sum())
    )

    st.divider()

    # Missing Values
    st.subheader("Missing Values Analysis")

    missing_data = data.isnull().sum()

    missing_data = missing_data[
        missing_data > 0
    ].sort_values(ascending=False)

    if len(missing_data) > 0:
        st.bar_chart(missing_data)
    else:
        st.success("No missing values found!")

    st.divider()

    # Statistical Summary
    st.subheader("📊 Statistical Summary")

    st.dataframe(
        data.describe(include="all").T,
        use_container_width=True
    )

    st.divider()

    # Column Analysis
    st.subheader("Column Analysis")

    selected_column = st.selectbox(
        "Select Column",
        data.columns
    )

    st.write("Value Counts")

    st.dataframe(
        data[selected_column]
        .value_counts(dropna=False)
        .head(30),
        use_container_width=True
    )

    if pd.api.types.is_numeric_dtype(
        data[selected_column]
    ):

        st.subheader("Numerical Distribution")

        st.bar_chart(
            data[selected_column]
            .dropna()
            .value_counts()
            .sort_index()
        )


# =====================================================
# 11. SINGLE PREDICTION
# =====================================================

elif page == "Single Prediction":

    st.header("🔮 Single Order Return Prediction")

    st.write(
        "Enter order details below to predict "
        "whether the order may be returned."
    )

    # Feature dataset
    X_data = data[feature_columns]

    # Identify categorical columns
    categorical_columns = X_data.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    # Identify numerical columns
    numeric_columns = X_data.select_dtypes(
        include=np.number
    ).columns.tolist()

    # First row used for default input values
    sample = X_data.iloc[0]

    with st.form("prediction_form"):

        st.subheader("Enter Order Details")

        user_input = {}

        col1, col2 = st.columns(2)

        for index, column in enumerate(feature_columns):

            container = col1 if index % 2 == 0 else col2

            with container:

                # Categorical Features
                if column in categorical_columns:

                    options = (
                        X_data[column]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    options = sorted(options)

                    default_value = (
                        str(sample[column])
                        if pd.notna(sample[column])
                        else ""
                    )

                    if not options:

                        user_input[column] = st.text_input(
                            column.replace("_", " ").title(),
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

                # Numerical Features
                elif column in numeric_columns:

                    default_value = sample[column]

                    if pd.isna(default_value):
                        default_value = 0

                    user_input[column] = st.number_input(
                        column.replace("_", " ").title(),
                        value=float(default_value)
                    )

                # Other Features
                else:

                    user_input[column] = st.text_input(
                        column.replace("_", " ").title(),
                        value=str(sample[column])
                    )

        submitted = st.form_submit_button(
            "🔮 Predict Return",
            use_container_width=True
        )

    # Prediction
    if submitted:

        input_df = pd.DataFrame(
            [user_input],
            columns=feature_columns
        )

        try:

            prediction = model.predict(input_df)[0]

            st.divider()

            st.subheader("Prediction Result")

            if int(prediction) == 1:

                st.error(
                    "⚠️ Prediction: Order may be RETURNED"
                )

            else:

                st.success(
                    "✅ Prediction: Order may NOT be returned"
                )

            # Prediction Probability
            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_df
                )[0]

                classes = list(model.classes_)

                if 0 in classes and 1 in classes:

                    not_returned_probability = (
                        probabilities[classes.index(0)]
                    )

                    returned_probability = (
                        probabilities[classes.index(1)]
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Not Returned Probability",
                        f"{not_returned_probability * 100:.2f}%"
                    )

                    col2.metric(
                        "Returned Probability",
                        f"{returned_probability * 100:.2f}%"
                    )

                    st.write("Return Probability")

                    st.progress(
                        float(returned_probability)
                    )

        except Exception as error:

            st.error(
                f"Prediction Error: {error}"
            )


# =====================================================
# 12. BATCH PREDICTION
# =====================================================

elif page == "Batch Prediction":

    st.header("📂 Batch Return Prediction")

    st.write(
        "Upload a CSV file containing the same feature "
        "columns that were used during model training."
    )

    batch_file = st.file_uploader(
        "Upload CSV for Batch Prediction",
        type=["csv"],
        key="batch_file"
    )

    if batch_file is not None:

        try:

            batch_data = pd.read_csv(batch_file)

            st.subheader("Uploaded Dataset Preview")

            st.dataframe(
                batch_data.head(100),
                use_container_width=True
            )

            # Check required columns
            missing_columns = [
                column
                for column in feature_columns
                if column not in batch_data.columns
            ]

            if missing_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            else:

                if st.button(
                    "🚀 Run Batch Prediction",
                    use_container_width=True
                ):

                    X_batch = batch_data[
                        feature_columns
                    ]

                    predictions = model.predict(
                        X_batch
                    )

                    result = batch_data.copy()

                    result["predicted_is_returned"] = predictions

                    result["prediction_label"] = np.where(
                        predictions == 1,
                        "Returned",
                        "Not Returned"
                    )

                    # Probabilities
                    if hasattr(model, "predict_proba"):

                        probabilities = model.predict_proba(
                            X_batch
                        )

                        classes = list(model.classes_)

                        if 1 in classes:

                            return_index = classes.index(1)

                            result["return_probability"] = (
                                probabilities[:, return_index]
                            )

                    st.success(
                        "Batch Prediction Completed Successfully!"
                    )

                    # Summary
                    st.subheader("Prediction Summary")

                    col1, col2, col3 = st.columns(3)

                    total_predictions = len(result)

                    returned_count = (
                        result["predicted_is_returned"] == 1
                    ).sum()

                    not_returned_count = (
                        result["predicted_is_returned"] == 0
                    ).sum()

                    col1.metric(
                        "Total Orders",
                        f"{total_predictions:,}"
                    )

                    col2.metric(
                        "Predicted Returned",
                        f"{returned_count:,}"
                    )

                    col3.metric(
                        "Predicted Not Returned",
                        f"{not_returned_count:,}"
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(
                        result.head(100),
                        use_container_width=True
                    )

                    # Download Result
                    csv = result.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="⬇️ Download Prediction CSV",
                        data=csv,
                        file_name="ecommerce_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as error:

            st.error(
                f"Batch Prediction Error: {error}"
            )


# =====================================================
# 13. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.header("ℹ️ About Project")

    st.subheader(
        "E-Commerce Return Prediction"
    )

    st.write("""
    This project uses Machine Learning to predict
    whether an e-commerce order may be returned.

    ### Technologies Used

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Joblib
    - Streamlit

    ### Machine Learning Workflow

    1. Data Collection
    2. Data Cleaning
    3. Handling Missing Values
    4. Outlier Analysis
    5. Exploratory Data Analysis
    6. Feature Engineering
    7. Model Training
    8. Model Evaluation
    9. Model Comparison
    10. Model Deployment

    ### Application Features

    - E-Commerce Dashboard
    - Data Analysis
    - Single Order Prediction
    - Batch Order Prediction
    - Download Prediction Results
    """)

    st.divider()

    st.subheader("Project Information")

    st.write(
        f"Total Dataset Records: {len(data):,}"
    )

    st.write(
        f"Total Dataset Columns: {len(data.columns)}"
    )

    st.write(
        f"Model File: {MODEL_PATH}"
    )

    st.info(
        "This is a practice dataset. Predictions are for "
        "demonstration and should not be used for real "
        "business decisions."
    )


# =====================================================
# 14. FOOTER
# =====================================================

st.divider()

st.caption(
    "E-Commerce Return Prediction | "
    "Machine Learning Project | Built with Streamlit"
)
