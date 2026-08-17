# Bias Evaluation Tracker

A comprehensive tool to detect, measure, and visualize bias in datasets and AI model outputs.

## Overview

This project evaluates bias in data or predictions across sensitive attributes like gender, age, and location. It computes fairness metrics, visualizes distributions, and checks for bias in machine learning models.

## Features

- Data loading and preprocessing
- Bias detection metrics (Disparate Impact, Statistical Parity Difference, etc.)
- Visualizations (bar charts, distributions)
- Machine learning model training and bias evaluation
- Interactive dashboard with Streamlit

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Streamlit

## Installation

1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the dashboard: `streamlit run src/app.py`
4. Or run the script: `python src/main.py`

## Usage

Upload a CSV dataset via the dashboard, select sensitive and outcome attributes, and view bias metrics and visualizations.

## Sample Dataset

A sample hiring dataset is provided in `data/sample_hiring_data.csv`.

## Project Structure

- `data/`: Sample datasets
- `src/`: Source code modules
- `docs/`: Documentation
- `tests/`: Unit tests
- `requirements.txt`: Dependencies
- `README.md`: This file

- # Bias Evaluation Tracker

### Live Demo
🔗 [Click here to use the live application](https://biasevaluationtracker-9qnwgbyqwwug6udmkvddxi.streamlit.app/)

### About the Project
Bias Evaluation Tracker is a Streamlit web application designed to analyze, detect, and visualize bias in datasets and machine learning models.
