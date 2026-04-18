import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

def generate_synthetic_data(num_samples=600):
    np.random.seed(42)
    features = [
        'stress_level', 'sleep_quality', 'anxiety_level', 'mood_fluctuations', 
        'social_interaction', 'energy_level', 'appetite_changes', 
        'focus_concentration', 'feeling_overwhelmed', 'physical_health'
    ]
    
    # Generate balanced classes
    # Class 0: Low, Class 1: Moderate, Class 2: High
    samples_per_class = num_samples // 3
    
    data = []
    
    # Low Risk (mostly 0 and 1 responses)
    for _ in range(samples_per_class):
        row = np.random.randint(0, 2, size=len(features))
        # ensure it's not all zeros, maybe some 2s occasionally
        row[np.random.randint(0, len(features))] = np.random.randint(0, 3) 
        data.append(list(row) + ['low risk'])
        
    # Moderate Risk (mostly 1 and 2 responses)
    for _ in range(samples_per_class):
        row = np.random.randint(1, 3, size=len(features))
        row[np.random.randint(0, len(features))] = np.random.randint(0, 4) if np.random.randint(0,2) else row[np.random.randint(0, len(features))]
        row = np.clip(row, 0, 3)
        data.append(list(row) + ['medium'])
        
    # High Risk (mostly 2 and 3 responses)
    for _ in range(samples_per_class):
        row = np.random.randint(2, 4, size=len(features))
        row[np.random.randint(0, len(features))] = np.random.randint(1, 4)
        row = np.clip(row, 0, 3)
        data.append(list(row) + ['high'])
        
    df = pd.DataFrame(data, columns=features + ['risk_level'])
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

def train_models():
    print("Generating synthetic dataset...")
    df = generate_synthetic_data()
    df.to_csv('dataset.csv', index=False)
    print("Dataset saved to dataset.csv")
    
    X = df.drop('risk_level', axis=1)
    y = df['risk_level']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\n--- Training Logistic Regression ---")
    log_reg = LogisticRegression(max_iter=1000)
    log_reg.fit(X_train_scaled, y_train)
    y_pred_log = log_reg.predict(X_test_scaled)
    
    print(f"Accuracy: {accuracy_score(y_test, y_pred_log):.4f}")
    print(f"Precision (macro): {precision_score(y_test, y_pred_log, average='macro'):.4f}")
    print(f"Recall (macro): {recall_score(y_test, y_pred_log, average='macro'):.4f}")
    print(f"F1-Score (macro): {f1_score(y_test, y_pred_log, average='macro'):.4f}")
    
    print("\n--- Training Random Forest (Primary Model) ---")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_scaled, y_train)
    y_pred_rf = rf.predict(X_test_scaled)
    
    print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
    print(f"Precision (macro): {precision_score(y_test, y_pred_rf, average='macro'):.4f}")
    print(f"Recall (macro): {recall_score(y_test, y_pred_rf, average='macro'):.4f}")
    print(f"F1-Score (macro): {f1_score(y_test, y_pred_rf, average='macro'):.4f}")
    
    # Save the Random Forest model and the scaler
    print("\nSaving Random Forest model and scaler...")
    joblib.dump(rf, 'model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    print("Model saved to model.pkl and scaler.pkl")

if __name__ == "__main__":
    train_models()
