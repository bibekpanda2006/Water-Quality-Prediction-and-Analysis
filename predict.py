
import joblib
import pandas as pd

# Load saved model
model = joblib.load(
    "models/best_water_potability_model.joblib"
)

# Sample water-quality values
sample = pd.DataFrame([{
    "ph": 7.0,
    "Hardness": 200.0,
    "Solids": 15000.0,
    "Chloramines": 7.0,
    "Sulfate": 350.0,
    "Conductivity": 400.0,
    "Organic_carbon": 10.0,
    "Trihalomethanes": 60.0,
    "Turbidity": 3.0
}])

# Predict
prediction = model.predict(sample)

print("Water Quality Prediction:")

if prediction[0] == 1:
    print("Predicted Potable")
else:
    print("Predicted Non-potable")
    
print("\nPrediction completed successfully!")
