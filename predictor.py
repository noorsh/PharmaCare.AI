import joblib
import numpy as np
import re
from difflib import get_close_matches

model = joblib.load('model/disease_model.pkl')
all_symptoms = joblib.load('model/symptoms_list.pkl')


def normalize_symptom(s: str) -> str:
    s = s.strip().lower().replace(' ', '_')
    s = re.sub(r'_+', '_', s).strip('_')
    return s


def fuzzy_match(symptom: str, threshold: float = 0.8) -> str | None:
    """Returns the closest known symptom if similarity >= threshold, else None."""
    matches = get_close_matches(symptom, all_symptoms, n=1, cutoff=threshold)
    return matches[0] if matches else None


def predict_disease(symptoms: list[str]) -> dict:
    normalized = [normalize_symptom(s) for s in symptoms]

    matched = []
    fuzzy_matched = []
    unrecognized = []

    for s in normalized:
        if s in all_symptoms:
            matched.append(s)
        else:
            close = fuzzy_match(s)
            if close:
                fuzzy_matched.append({'input': s, 'matched_to': close})
                matched.append(close)
            else:
                unrecognized.append(s)

    vector = np.array([[1 if s in matched else 0 for s in all_symptoms]])

    disease = model.predict(vector)[0]
    proba = model.predict_proba(vector)[0]
    confidence = round(float(max(proba)), 4)

    return {
        'disease': disease,
        'confidence': confidence,
        'matched_symptoms': matched,
        'fuzzy_matched': fuzzy_matched,
        'unrecognized_symptoms': unrecognized
    }