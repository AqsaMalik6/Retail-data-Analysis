import streamlit as st
import pandas as pd
from backend import (
    upload_file,
    clean_data,
    descriptive_statistics,
    correlation_analysis,
    prediction_modeling,
    pattern_recognition,
    visualize_data,
)

# Title and description
st.title("Data Analytics Platform")
st.write("Upload your dataset and get actionable insights!")

# File upload
uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx"])

# Cleaning strategy selection
cleaning_strategy = st.selectbox(
    "Select cleaning strategy for missing values", ["mean", "median", "mode"]
)

# If a file is uploaded
if uploaded_file:
    # Process file
    data = upload_file(uploaded_file)
    st.write("Uploaded Data:")
    st.write(data.head())

    cleaned_data = clean_data(data, strategy=cleaning_strategy)
    st.write("Cleaned Data:")
    st.write(cleaned_data.head())

    # Descriptive Statistics
    if st.button("Show Descriptive Statistics"):
        stats = descriptive_statistics(cleaned_data)
        st.write("Descriptive Statistics:")
        st.write(stats)

    # Correlation Analysis
    if st.button("Show Correlation Analysis"):
        corr = correlation_analysis(cleaned_data)
        st.write("Correlation Matrix:")
        st.write(corr)

    # Pattern Recognition
    if st.button("Identify Patterns"):
        patterns = pattern_recognition(cleaned_data)
        st.write("Data with Patterns:")
        st.write(patterns.head())

    # Visualization
    plot_type = st.selectbox("Select plot type", ["scatter", "line", "hist", "box"])
    columns = st.multiselect(
        "Select columns for visualization", cleaned_data.columns.tolist()
    )

    if st.button("Visualize Data") and len(columns) == 2:
        visualize_data(cleaned_data, plot_type, columns)

    # Predictive Modeling
    target_column = st.selectbox(
        "Select target column for prediction", cleaned_data.columns.tolist()
    )

    if st.button("Train Model"):
        if target_column:
            model, mse = prediction_modeling(cleaned_data, target_column)
            st.write("Model trained. Mean Squared Error:", mse)
        else:
            st.write("Please select a target column for prediction.")
