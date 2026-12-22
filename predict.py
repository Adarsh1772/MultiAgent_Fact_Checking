
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parents[1]

model = joblib.load(
    BASE_DIR / "models" / "Logistic_Regression.pkl"
)

while True:
    claim = input("\nEnter a claim (or type exit): ")

    if claim.lower() == "exit":
        break

    prediction = model.predict([claim])[0]
    probabilities = model.predict_proba([claim])[0]

    print("\nPredicted Label:", prediction)
    print("Class Probabilities:")

    for label, probability in zip(model.classes_, probabilities):
        print(f"{label}: {probability * 100:.2f}%")
