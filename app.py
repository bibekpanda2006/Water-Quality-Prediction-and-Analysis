
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Water Quality Prediction",
    page_icon="💧",
    layout="wide"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_water_potability_model.joblib"
DATA_PATH = BASE_DIR / "water_potability.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

# Load saved model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

# Load dataset
@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)

# Dashboard heading
st.title("💧 Water Quality Prediction and Analysis")
st.write(
    "An interactive machine learning application "
    "to predict water potability."
)

st.info(
    "Enter the nine water-quality parameters below "
    "to generate a model prediction."
)

# Check model availability
if not MODEL_PATH.exists():
    st.error("Trained model not found. Check the models folder.")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load the model: {e}")
    st.stop()

# Water quality input section
st.header("Enter Water Quality Parameters")

col1, col2, col3 = st.columns(3)

with col1:
    ph = st.number_input(
        "pH", min_value=0.0, max_value=14.0, value=7.0
    )
    hardness = st.number_input(
        "Hardness", min_value=0.0, max_value=350.0, value=196.0
    )
    solids = st.number_input(
        "Solids", min_value=0.0, max_value=65000.0, value=22000.0
    )

with col2:
    chloramines = st.number_input(
        "Chloramines", min_value=0.0, max_value=15.0, value=7.0
    )
    sulfate = st.number_input(
        "Sulfate", min_value=0.0, max_value=500.0, value=333.0
    )
    conductivity = st.number_input(
        "Conductivity", min_value=0.0, max_value=800.0, value=420.0
    )

with col3:
    organic_carbon = st.number_input(
        "Organic Carbon", min_value=0.0, max_value=30.0, value=14.0
    )
    trihalomethanes = st.number_input(
        "Trihalomethanes", min_value=0.0, max_value=130.0, value=66.0
    )
    turbidity = st.number_input(
        "Turbidity", min_value=0.0, max_value=10.0, value=3.9
    )

# Prediction
if st.button("Predict Water Potability", type="primary"):

    input_data = pd.DataFrame([{
        "ph": ph,
        "Hardness": hardness,
        "Solids": solids,
        "Chloramines": chloramines,
        "Sulfate": sulfate,
        "Conductivity": conductivity,
        "Organic_carbon": organic_carbon,
        "Trihalomethanes": trihalomethanes,
        "Turbidity": turbidity
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Model Prediction: Potable")
        else:
            st.error("Model Prediction: Non-potable")

        st.caption(
            "This is a machine learning prediction only. "
            "It does not confirm that water is safe to drink. "
            "Laboratory testing is necessary for safety assessment."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# Model comparison
st.divider()
st.header("Machine Learning Model Comparison")

st.write("Selected model: Decision Tree Classifier")

results = pd.DataFrame({
    "Model": [
        "Decision Tree",
        "Logistic Regression",
        "Random Forest"
    ],
    "Accuracy": ["59.45%", "52.44%", "64.33%"],
    "F1-score": ["0.4701", "0.4658", "0.4608"]
})

st.dataframe(results, use_container_width=True, hide_index=True)

# Dataset explorer
st.divider()
st.header("Dataset Explorer")

if DATA_PATH.exists():
    try:
        data = load_dataset()

        col1, col2 = st.columns(2)
        col1.metric("Total Records", data.shape[0])
        col2.metric("Total Columns", data.shape[1])

        st.subheader("Dataset Preview")
        st.dataframe(data.head(10), use_container_width=True)

        st.subheader("Missing Values")
        missing = data.isnull().sum().reset_index()
        missing.columns = ["Column", "Missing Values"]
        st.dataframe(missing, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Unable to load dataset: {e}")
else:
    st.warning("Dataset file not found.")

# Project visualizations
st.divider()
st.header("Project Visualizations")

image_files = [
    ("Target Distribution", "target_distribution.png"),
    ("Correlation Heatmap", "correlation_heatmap.png"),
    ("Feature Importance", "feature_importance.png"),
    ("Missing Values", "missing_values.png"),
    ("Decision Tree Confusion Matrix", "decision_tree_confusion_matrix.png")
]

for title, filename in image_files:
    image_path = OUTPUT_DIR / filename

    if image_path.exists():
        st.subheader(title)
        st.image(str(image_path), use_container_width=True)

st.divider()

st.caption(
    "Water Quality Prediction and Analysis | "
    "VOIS For Tech AI/ML Internship Project | Bibek Panda"
)
