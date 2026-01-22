from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from PIL import Image

# Dummy ML model class for demonstration.
class SkinCancerModel:
    def __init__(self):
        pass

    def analyze_image(self, image_np, model_type):
        return {
            "model": model_type,
            "prediction": "benign",
            "confidence": 0.97
        }

app = Flask(__name__)
CORS(app)
ml_model = SkinCancerModel()

@app.route('/api/analyze', methods=['POST'])
def analyze_image_route():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        image_file = request.files['image']
        model_type = request.form.get('model', 'efficientnet')
        image = Image.open(image_file.stream)
        image_np = np.array(image)
        result = ml_model.analyze_image(image_np, model_type)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/advanced-analyze', methods=['POST'])
def advanced_analyze():
    try:
        if 'images' not in request.files:
            return jsonify({'error': 'No images provided'}), 400
        image_files = request.files.getlist('images')
        model_type = request.form.get('model', 'efficientnet')
        results = []
        for image_file in image_files:
            image = Image.open(image_file.stream)
            image_np = np.array(image)
            result = ml_model.analyze_image(image_np, model_type)
            results.append(result)
        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/compare-models', methods=['POST'])
def compare_models():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        image_file = request.files['image']
        image = Image.open(image_file.stream)
        image_np = np.array(image)
        models = ['efficientnet', 'vision-transformer', 'ensemble']
        results = {}
        for model in models:
            result = ml_model.analyze_image(image_np, model)
            results[model] = result
        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_analysis_history():
    return jsonify([])

# IMPORTANT: flask run start
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
