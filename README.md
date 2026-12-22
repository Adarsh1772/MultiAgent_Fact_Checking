# MultiAgent_Fact_Checking
Multi-Agent Fact Checking System

## Overview

The Multi-Agent Fact Checking System is a machine learning-based project designed to classify textual claims into three categories: SUPPORTS, REFUTES, and NOT ENOUGH INFO.

The project implements and compares two machine learning algorithms, Multinomial Naive Bayes and Logistic Regression, to evaluate their performance in automated claim classification.

It uses the FEVER (Fact Extraction and VERification) dataset and TF-IDF vectorization to convert textual claims into numerical features before classification.

## Objectives

- Develop a machine learning-based fact-checking baseline.
- Classify claims into three verification categories.
- Compare Multinomial Naive Bayes and Logistic Regression.
- Evaluate model performance using standard classification metrics.
- Identify the better-performing model for further research and development.

Technologies Used

- Programming Language: Python
- Machine Learning: Scikit-learn
- Data Processing: Pandas, NumPy
- Feature Extraction: TF-IDF Vectorization
- Data Visualization: Matplotlib, Seaborn
- Model Serialization: Joblib
- Dataset: FEVER Dataset

Methodology

The project follows these major steps:

1. Dataset Loading: Loads the FEVER training and development datasets in JSONL format.
2. Data Preprocessing: Selects the required columns, handles missing values, removes duplicate IDs and filters the required labels.
3. Sampling: Selects 20,000 training records using stratified sampling to maintain class proportions.
4. Feature Extraction: Uses TF-IDF with unigram and bigram features to convert text into numerical representations.
5. Model Training: Trains two classifiers independently:
   - Multinomial Naive Bayes
   - Logistic Regression
6. Model Evaluation: Evaluates the models using accuracy, precision, recall, F1-score and confusion matrices.
7. Model Comparison: Compares both classifiers to identify their performance differences.
8. Prediction: Loads a saved model to classify new textual claims.

Classification Categories

Label| Description
SUPPORTS| The claim is supported by the learned classification patterns.
REFUTES| The claim is classified as contradicted.
NOT ENOUGH INFO| The available textual information is insufficient for a definitive classification.

Project Structure

Multi_Agent_Fact_Checking/
│
├── data/
│   ├── train.jsonl
│   └── dev.jsonl
│
├── models/
│   ├── Naive_Bayes.pkl
│   └── Logistic_Regression.pkl
│
├── results/
│   ├── model_comparison.csv
│   └── confusion_matrix/
│
├── src/
│   ├── data_loader.py
│   ├── train_models.py
│   ├── evaluate.py
│   └── predict.py
│
├── requirements.txt
└── README.md

Installation and Setup

1. Clone the repository

git clone <repository-url>
cd Multi_Agent_Fact_Checking

2. Create a virtual environment

python -m venv venv

3. Activate the environment

Windows:

venv\Scripts\activate

Linux/macOS:

source venv/bin/activate

4. Install dependencies

pip install -r requirements.txt

5. Prepare the dataset

Place the FEVER training and development JSONL files inside the "data/" directory.

Running the Project

Run the scripts from the project root directory in the following order:

1. Load and preprocess the dataset

python src/data_loader.py

2. Train the machine learning models

python src/train_models.py

3. Evaluate model performance

python src/evaluate.py

4. Predict a new claim

python src/predict.py

Experimental Results

The following results were obtained from the saved model comparison:

Evaluation Metric| Naive Bayes| Logistic Regression
Accuracy| 35.00%| 44.13%
Macro Precision| 57.40%| 44.93%
Macro Recall| 35.00%| 44.13%
Macro F1-Score| 20.70%| 43.76%

Logistic Regression achieved better accuracy, recall and macro F1-score than Multinomial Naive Bayes in this experiment.

Limitations

- The current implementation relies on textual patterns learned from the training dataset.
- It does not independently retrieve or verify supporting evidence from external sources.
- Classification performance can be affected by the quality and distribution of training data.
- The current models serve as baseline approaches for further research.

Future Scope

- Integrate evidence retrieval from reliable external sources.
- Explore LLM-based evidence analysis and claim verification.
- Develop an evidence-based retrieval and verification pipeline.
- Extend the baseline classifiers into a more comprehensive multi-agent fact-checking framework.
- Improve classification performance through contextual language models and advanced retrieval techniques.

Conclusion

This project establishes a baseline for automated fact-checking using traditional machine learning algorithms. By comparing Multinomial Naive Bayes and Logistic Regression on the FEVER dataset, it provides an initial understanding of claim classification and model performance.

The experimental findings can serve as a foundation for developing a more advanced evidence-based fact-checking system.
