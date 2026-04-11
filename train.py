import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

# ── 1. Load dataset ──────────────────────────────────────────────
df = pd.read_csv('data/dataset.csv')

# ── 2. Clean up ──────────────────────────────────────────────────
df['Disease'] = df['Disease'].str.strip()

symptom_cols = [c for c in df.columns if c.startswith('Symptom_')]

for col in symptom_cols:
    df[col] = (df[col]
               .str.strip()
               .str.replace(' ', '_')
               .str.lower()
               .str.replace('_+', '_', regex=True)
               .str.strip('_'))

# ── 3. Build a unique symptom list ───────────────────────────────
all_symptoms = set()
for col in symptom_cols:
    all_symptoms.update(df[col].dropna().unique())

all_symptoms = sorted(all_symptoms)
print(f"Total unique symptoms: {len(all_symptoms)}")

# ── 4. One-hot encode symptoms ───────────────────────────────────
def encode_row(row):
    present = set()
    for col in symptom_cols:
        val = row[col]
        if pd.notna(val):
            present.add(val)
    return [1 if s in present else 0 for s in all_symptoms]

X = np.array([encode_row(row) for _, row in df.iterrows()])
y = df['Disease'].values

print(f"Dataset shape: {X.shape}")
print(f"Diseases: {sorted(set(y))}")

# ── 5. Train/test split ───────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 6. Train the model ───────────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ── 7. Evaluate ───────────────────────────────────────────────────
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {accuracy:.2%}")

# ── 8. Save model and symptom list ───────────────────────────────
os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/disease_model.pkl')
joblib.dump(all_symptoms, 'model/symptoms_list.pkl')

print("Model saved to model/disease_model.pkl")
print("Symptoms list saved to model/symptoms_list.pkl")