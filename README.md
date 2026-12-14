# jrba-aiml-412623243042

# JRBA AI/ML Developer Assignment

## Project Overview
This project focuses on customer churn prediction and support ticket classification for a telecom company.

## Tasks Completed

### Task 1: Data Preparation
- Cleaned the customer dataset.
- Handled missing and duplicate records.
- Prepared data for machine learning.

### Task 2: Customer Churn Prediction
- Trained Dummy Classifier.
- Trained Logistic Regression.
- Trained Balanced Logistic Regression.
- Trained Decision Tree.
- Evaluated models using accuracy, precision, recall and F1-score.
- Performed cross-validation and fairness analysis.

### Task 3: Support Ticket Classification
- Built a ticket classification system.
- Predicts support ticket categories using text.

### Task 4: ML Utility Functions
- Fixed six bugs in ml_utils.py.
- Added 15 unit tests using pytest.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Pytest
- Git and GitHub

## Project Structure
- prep.py: Data cleaning
- train.py: Model training and evaluation
- tickets.py: Support ticket classification
- ml_utils.py: Machine learning helper functions
- MODEL_CARD.md: Model documentation
- BUGS.md: Bug report
- tests/: Unit tests
- data/: Input datasets

## Installation

Install dependencies:

pip install -r requirements.txt

## Run the Project

python prep.py

python train.py

python tickets.py "My internet connection is slow"

## Run Tests

python -m pytest tests/ -v
