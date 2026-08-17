import streamlit as st
import pandas as pd
from src.data_loader import DataLoader
from src.bias_detector import BiasDetector
from src.visualizer import Visualizer
from src.model import ModelTrainer

st.set_page_config(page_title="Bias Evaluation Tracker", layout="wide")

page_style = """
<style>
    .appview-container, .main, .block-container, [data-testid="stAppViewContainer"] {
        background: #eef3f8 !important;
        color: #1e3040 !important;
    }
    [data-testid="stSidebar"] {
        background: #ffffff !important;
        color: #1e3040 !important;
        border-right: 1px solid #d6dce7;
    }
    [data-testid="stHeader"] {
        background: transparent !important;
    }
    .css-1d391kg, .css-1offfwp, .css-1v3fvcr, .css-1adrfps,
    .css-ocqkz7, .css-1lcbmhc, .css-14xtw13 {
        background: #f8fbff !important;
        color: #1e3040 !important;
    }
    .stButton>button {
        background: #4c72b0 !important;
        color: white !important;
        border: none !important;
    }
    .stButton>button:hover {
        background: #37558e !important;
        color: white !important;
    }
    .stText, .stMarkdown, .css-10trblm, .css-qbe2hs, .css-1v0mbdj {
        color: #1e3040 !important;
    }
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, h1, h2, h3, p, span, div {
        color: #1e3040 !important;
    }
    .css-1offfwp .element-container {
        background: #f8fbff !important;
    }
</style>
"""

st.markdown(page_style, unsafe_allow_html=True)
st.title("Bias Evaluation Tracker")
st.markdown("Analyze dataset fairness, detect bias patterns, and compare model predictions in a modern dashboard.")

sidebar = st.sidebar
sidebar.title("Data & Model Settings")
uploaded_file = sidebar.file_uploader("Upload your CSV dataset", type="csv")

if uploaded_file is not None:
    loader = DataLoader()
    data = loader.load_csv(uploaded_file)
    data = loader.clean_data()

    with st.expander("Dataset Preview", expanded=True):
        st.dataframe(data.head())

    with st.expander("Dataset Summary", expanded=False):
        st.write(data.describe(include='all'))
        st.write(f"Rows: {data.shape[0]} | Columns: {data.shape[1]}")

    sensitive_attr = sidebar.selectbox("Sensitive Attribute", data.columns, index=0)
    outcome_attr = sidebar.selectbox("Outcome Attribute", data.columns, index=min(1, len(data.columns)-1))

    if data[outcome_attr].dtype == 'object':
        converted_outcome = pd.to_numeric(data[outcome_attr], errors='coerce')
        if converted_outcome.notna().all():
            data[outcome_attr] = converted_outcome
        else:
            st.error(f"Outcome attribute '{outcome_attr}' must be numeric (0/1). Please select a different column or convert the values in your CSV.")
            st.stop()

    cat_cols = sidebar.multiselect("Encode Categorical Columns", [col for col in data.columns if data[col].dtype == 'object'])
    if cat_cols:
        loader.encode_categorical(cat_cols)
        data = loader.get_data()

    detector = BiasDetector(data, sensitive_attr, outcome_attr)
    detector.group_by_sensitive()
    di = detector.disparate_impact()
    spd = detector.statistical_parity_difference()
    imbalance = detector.class_imbalance()
    bias_score = detector.bias_score({'disparate_impact': di})

    st.header("Fairness Overview")
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    metric_col1.metric("Bias Score", bias_score.title())
    metric_col2.metric("Disparate Impact", ", ".join([f"{k}: {v:.2f}" for k, v in di.items()]))
    metric_col3.metric("Parity Difference", ", ".join([f"{k}: {v:.2f}" for k, v in spd.items()]))
    metric_col4.metric("Group Counts", ", ".join([f"{k}: {v}" for k, v in imbalance.items()]))

    st.markdown("---")
    st.header("Bias Visualizations")
    viz = Visualizer(data, sensitive_attr, outcome_attr)
    vis_col1, vis_col2 = st.columns(2)

    with vis_col1:
        st.subheader("Outcome Rate by Group")
        st.pyplot(viz.plot_outcome_distribution())

    with vis_col2:
        st.subheader("Group Count")
        st.pyplot(viz.plot_group_counts())

    vis_col3, vis_col4 = st.columns(2)
    with vis_col3:
        st.subheader("Disparate Impact")
        st.pyplot(viz.plot_disparate_impact(di))

    with vis_col4:
        st.subheader("Fairness Dashboard")
        st.pyplot(viz.fairness_dashboard({'disparate_impact': di, 'bias_score': bias_score}))

    st.markdown("---")
    st.header("Model Training & Bias Evaluation")
    feature_options = [col for col in data.columns if col not in [outcome_attr]]
    features = sidebar.multiselect("Feature Columns", feature_options, default=[col for col in feature_options if data[col].dtype != 'object'])
    model_type = sidebar.selectbox("Select Model", ["Logistic Regression", "Decision Tree"])
    train_button = sidebar.button("Train Model")

    if features and train_button:
        trainer = ModelTrainer(data, features, outcome_attr)
        feature_categoricals = [col for col in features if data[col].dtype == 'object']
        if feature_categoricals:
            loader.encode_categorical(feature_categoricals)
            data = loader.get_data()
            trainer.data = data

        if model_type == "Logistic Regression":
            accuracy = trainer.train_logistic_regression()
        else:
            accuracy = trainer.train_decision_tree()

        st.success(f"Model trained successfully with accuracy {accuracy:.2f}")
        pred_bias = trainer.evaluate_bias_in_predictions(sensitive_attr)

        st.subheader("Prediction Bias Results")
        st.write(pred_bias)

else:
    st.info("Upload a CSV file in the sidebar to begin bias analysis.")