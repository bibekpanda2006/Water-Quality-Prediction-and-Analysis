
# Water Quality Prediction and Analysis

## Project Overview
This project uses Machine Learning to predict water potability based on nine physical and chemical water-quality parameters.

## Dataset
- Dataset: water_potability.csv
- Total records: 3276
- Input features: 9
- Target column: Potability
- 0 = Non-potable
- 1 = Potable

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Jupyter Notebook

## Machine Learning Algorithms
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

## Project Features
- Data cleaning
- Missing-value handling
- Exploratory Data Analysis
- Data visualization
- Model training
- Model comparison
- Confusion matrices
- Feature importance
- Sample prediction
- Model saving

## How to Run

Install the required libraries:

pip install -r requirements.txt

Train the models:

python train_model.py

Run sample prediction:

python predict.py

## Model Evaluation
Models are evaluated using:
- Accuracy
- Precision
- Recall
- F1-score

The model with the highest F1-score is selected.

## Disclaimer
This project is for educational purposes only.
Predictions do not replace laboratory water-quality testing.
