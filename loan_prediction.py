# Loan Approval Prediction using Machine Learning

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load dataset
data = pd.read_csv("dataset/loan_data.csv")

# 🔥 FIX: remove spaces from column names
data.columns = data.columns.str.strip()

print("Dataset loaded successfully")
print(data.head())
print(data.columns)

# 2. Drop unnecessary column
data.drop('loan_id', axis=1, inplace=True)

# 3. Handle missing values
data = data.ffill()

# 4. Encode categorical columns
le = LabelEncoder()

data['education'] = le.fit_transform(data['education'])
data['self_employed'] = le.fit_transform(data['self_employed'])
data['loan_status'] = le.fit_transform(data['loan_status'])

# 5. Split input & output
X = data.drop('loan_status', axis=1)
y = data['loan_status']

# 6. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Train model
model = LogisticRegression(max_iter=3000)
model.fit(X_train, y_train)

# 8. Prediction
y_pred = model.predict(X_test)

# 9. Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy * 100, "%")

# 10. Test with sample input
sample = np.array([[2, 1, 0, 5000000, 2000000, 12, 750,
                    2000000, 1000000, 500000, 300000]])

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Loan Approved")
else:
    print("Loan Rejected")
