# Water Quality Prediction and Analysis

## Project Overview
This project uses Machine Learning to predict water potability based on nine physical and chemical water-quality parameters.

## Dataset
- Dataset: `water_potability.csv`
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
- Streamlit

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
- Interactive Streamlit application
- Dataset preview and missing-value analysis

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Train the models:

```bash
python train_model.py
```

Run sample prediction:

```bash
python predict.py
```

## Run the Web Application

Start the Streamlit application:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Model Evaluation

Models are evaluated using:
- Accuracy
- Precision
- Recall
- F1-score

The model with the highest F1-score is selected.

## Disclaimer

This project is developed for educational purposes only. Machine learning predictions do not confirm that water is safe to drink. Laboratory testing is necessary for actual water-safety assessment.

## Developer
**Bibek Panda**  
B.Tech – Computer Science and Engineering  
Siksha 'O' Anusandhan (SOA) Deemed to be University
