from flask import Flask, request, jsonify
from predictor import predict_disease

app = Flask(__name__)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'PharmaCare AI service is running'}), 200


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    if not data or 'symptoms' not in data:
        return jsonify({'error': 'Missing symptoms field'}), 400

    symptoms = data['symptoms']

    if not isinstance(symptoms, list) or len(symptoms) == 0:
        return jsonify({'error': 'symptoms must be a non-empty list'}), 400

    result = predict_disease(symptoms)
    return jsonify(result), 200


@app.route('/symptoms', methods=['GET'])
def list_symptoms():
    """Returns the full list of recognized symptoms — useful for the .NET frontend."""
    import joblib
    symptoms = joblib.load('model/symptoms_list.pkl')
    return jsonify({'symptoms': symptoms}), 200


if __name__ == '__main__':
    app.run(port=5001, debug=True)