import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

df = pd.read_csv('anemia_cbc_data.csv')

features = ['age','gender','hemoglobin','rbc','hematocrit','mcv','mch','mchc','rdw']
X = df[features]
y = df['anemic']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

svm = SVC(probability=True, random_state=42)
svm.fit(X_train_scaled, y_train)

lr = LogisticRegression(random_state=42)
lr.fit(X_train_scaled, y_train)

os.makedirs("models", exist_ok=True)
joblib.dump(svm, "models/svm_model.pkl")
joblib.dump(lr, "models/lr_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("Models trained and saved successfully")