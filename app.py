from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
import os

app = Flask(__name__)

# Auto-generate data and train models
if not os.path.exists('anemia_cbc_data.csv'):
    print("Generating CBC data...")
    np.random.seed(42)
    n_samples = 1000
    data = {
        'age': np.random.randint(18, 80, n_samples),
        'gender': np.random.choice([0,1], n_samples),
        'hemoglobin': np.random.normal(13.5, 2, n_samples),
        'rbc': np.random.normal(4.8, 0.8, n_samples),
        'hematocrit': np.random.normal(42, 5, n_samples),
        'mcv': np.random.normal(90, 8, n_samples),
        'mch': np.random.normal(30, 3, n_samples),
        'mchc': np.random.normal(33, 2, n_samples),
        'rdw': np.random.normal(13, 1.5, n_samples)
    }
    df = pd.DataFrame(data)
    low_hb = np.where(df['gender']==0, df['hemoglobin'] < 13, df['hemoglobin'] < 12)
    df['anemic'] = (low_hb | (df['rbc'] < 4.2) | (df['hematocrit'] < 37)).astype(int)
    df.to_csv('anemia_cbc_data.csv', index=False)

df = pd.read_csv('anemia_cbc_data.csv')
features = ['age', 'gender', 'hemoglobin', 'rbc', 'hematocrit', 'mcv', 'mch', 'mchc', 'rdw']
X = df[features]
y = df['anemic']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

try:
    svm_model = joblib.load('svm_model.pkl')
    lr_model = joblib.load('lr_model.pkl')
except:
    print("Training models...")
    svm_model = SVC(probability=True, random_state=42)
    svm_model.fit(X_train_scaled, y_train)
    lr_model = LogisticRegression(random_state=42, max_iter=200)
    lr_model.fit(X_train_scaled, y_train)
    joblib.dump(svm_model, 'svm_model.pkl')
    joblib.dump(lr_model, 'lr_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')

svm_acc = accuracy_score(y_test, svm_model.predict(X_test_scaled))
lr_acc = accuracy_score(y_test, lr_model.predict(X_test_scaled))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    input_df = pd.DataFrame([data])
    input_scaled = scaler.transform(input_df[features])
    
    svm_pred = svm_model.predict(input_scaled)[0]
    svm_prob = svm_model.predict_proba(input_scaled)[0, 1]
    lr_pred = lr_model.predict(input_scaled)[0]
    lr_prob = lr_model.predict_proba(input_scaled)[0, 1]
    
    print(f"Prediction: SVM={svm_pred} ({svm_prob:.2f}), LR={lr_pred} ({lr_prob:.2f})")
    return jsonify({
        'pred_svm': int(svm_pred), 
        'prob_svm': float(svm_prob), 
        'pred_lr': int(lr_pred), 
        'prob_lr': float(lr_prob)
    })

@app.route('/performance')
def performance():
    # Calculate detailed metrics
    svm_pred = svm_model.predict(X_test_scaled)
    lr_pred = lr_model.predict(X_test_scaled)
    
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
    
    svm_report = classification_report(y_test, svm_pred, output_dict=True)
    lr_report = classification_report(y_test, lr_pred, output_dict=True)
    svm_auc = roc_auc_score(y_test, svm_model.predict_proba(X_test_scaled)[:,1])
    lr_auc = roc_auc_score(y_test, lr_model.predict_proba(X_test_scaled)[:,1])
    
    return jsonify({
        'svm': {
            'accuracy': float(svm_acc),
            'precision': float(svm_report['1']['precision']),
            'recall': float(svm_report['1']['recall']),
            'f1': float(svm_report['1']['f1-score']),
            'auc': float(svm_auc)
        },
        'lr': {
            'accuracy': float(lr_acc),
            'precision': float(lr_report['1']['precision']),
            'recall': float(lr_report['1']['recall']),
            'f1': float(lr_report['1']['f1-score']),
            'auc': float(lr_auc)
        },
        'n_samples': len(df),
        'test_size': len(X_test),
        'benchmarks': {
            'literature_svm': '82-99% accuracy on CBC data[web:23][web:28][web:30]',
            'literature_lr': '75-98% accuracy[web:24][web:26]',
            'our_data_note': 'Synthetic CBC → ~75-85% expected (real data: 90%+ possible)'
        }
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
