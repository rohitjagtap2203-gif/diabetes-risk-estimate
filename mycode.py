import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(r"D:\ML MINI PROJECT\diabetes.csv")

print("\n--- Dataset Head ---")
print(df.head())

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Null Values ---")
print(df.isnull().sum())

# Split data
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=5)

# Model
model = RandomForestClassifier(n_estimators=200, random_state=5)
model.fit(X_train, y_train)

# Prediction & metrics
pred = model.predict(X_test)
acc = accuracy_score(y_test,pred)

print("\nModel Accuracy:", acc)
print("\nClassification Report:\n", classification_report(y_test,pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test,pred))

# Feature importance graph
plt.figure(figsize=(8,5))
plt.title("Feature Importance")
plt.barh(X.columns, model.feature_importances_)
plt.show()

# Single Prediction Testing
print("\n--- Test Prediction ---")
new = [[4,120,70,20,80,27.5,0.45,32]]  
print("Predicted Output (1=Diabetic / 0=Non-Diabetic):", model.predict(new))