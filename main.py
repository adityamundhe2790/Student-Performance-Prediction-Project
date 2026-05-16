import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset
df = pd.read_csv("data/students.csv")

print("\nDataset Preview:\n")
print(df.head())

# Features
X = df[["study_hours", "attendance", "previous_marks", "assignments"]]

# Target
y = df["performance"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "models/student_model.pkl")

print("\nModel saved successfully!")

# Sample Prediction
sample_student = [[6, 85, 75, 80]]

prediction = model.predict(sample_student)

if prediction[0] == 1:
    print("\nPrediction: Student will PERFORM WELL")
else:
    print("\nPrediction: Student may PERFORM POORLY")