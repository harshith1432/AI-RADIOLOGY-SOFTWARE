import os
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, jsonify
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
from tensorflow.keras.models import load_model
from tensorflow.keras import backend as K
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'default-key-for-dev')

# --- Database Configuration ---
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
    "connect_args": {"sslmode": "require"},
    "pool_pre_ping": True,
    "pool_recycle": 300,
}
db = SQLAlchemy(app)

# --- Model Configuration ---
MODEL_PATH = 'model.h5'
model = None

if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
    print("AI Model loaded successfully.")
else:
    print("WARNING: model.h5 not found. Run model_training.py first.")

# --- Database Model ---
class AnalysisResult(db.Model):
    __tablename__ = 'analysis_results'
    id = db.Column(db.Integer, primary_key=True)
    image_name = db.Column(db.String(255), nullable=False)
    prediction = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    observation_text = db.Column(db.Text, nullable=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

with app.app_context():
    db.create_all()

# --- AI Insight Logic ---
def get_ai_insight(prediction, confidence):
    """
    Generates a descriptive observation based on the prediction and confidence.
    """
    if prediction == "Pneumonia":
        if confidence > 90:
            return "The AI has detected high-confidence indicators of Pneumonia. This suggests significant opacification in the lung fields, which is often associated with acute infection. Immediate clinical correlation and consultation with a radiologist are strongly recommended."
        elif confidence > 75:
            return "The AI indicates a likely presence of Pneumonia. Patterns found in the lung tissue suggest potential fluid accumulation or inflammation. A follow-up scan or further diagnostic testing (like a blood test or sputum culture) is advised."
        else:
            return "The AI has detected some patterns associated with Pneumonia, though with lower confidence. This might represent early-stage infection or overlap with other pulmonary conditions. Please review the highlighted regions in the heatmap for clinical context."
    else:
        if confidence > 90:
            return "The AI indicates a very clear and healthy lung structure. No significant abnormalities, opacities, or consolidations were detected. The patient's respiratory indicators appear normal based on this image."
        elif confidence > 75:
            return "The AI suggests the lungs are likely normal. While some minor textures were analyzed, they do not align with typical diagnostic criteria for Pneumonia. General clinical oversight is still recommended."
        else:
            return "The AI predicts a normal scan, but with low confidence. This could be due to image quality issues or minor atypical shadows that don't match standard disease patterns. Re-evaluation by a professional is suggested."
    return "The AI has analyzed the image. Please correlate the findings with clinical symptoms and professional radiological review."

def find_last_conv_layer(model):
    """
    Finds the name of the last convolutional layer in the model.
    """
    for layer in reversed(model.layers):
        if 'Conv2D' in layer.__class__.__name__:
            return layer.name
    return None

def get_medical_references(prediction):
    """
    Simulates 'Google Docking' (Dorking) to find clinical references.
    """
    query = f'site:radiopaedia.org "chest x-ray" "{prediction}"'
    if prediction == "Pneumonia":
        query += ' inurl:findings'
    
    # Using the search_web tool would be better but for the app logic we'll provide some curated links
    # or we can integrate a call if the environment allows. 
    # For now, let's provide curated high-quality links based on prediction.
    references = []
    if prediction == "Pneumonia":
        references = [
            {"title": "Pneumonia - Clinical Summary (Radiopaedia)", "url": "https://radiopaedia.org/articles/pneumonia"},
            {"title": "Typical Imaging Findings of Pneumonia", "url": "https://www.ncbi.nlm.nih.gov/books/NBK534295/"},
            {"title": "Chest X-ray: Patterns of Pneumonia", "url": "https://www.radiologyassistant.nl/en/p4414c995cf024/chest-x-ray-lung-disease.html"}
        ]
    else:
        references = [
            {"title": "Normal Chest X-ray - Systematic Approach", "url": "https://radiopaedia.org/articles/normal-chest-x-ray-a-systematic-approach"},
            {"title": "Anatomy of the Normal Chest X-ray", "url": "https://rebelem.com/rebel-core-cast-87-anatomy-of-the-normal-chest-x-ray/"}
        ]
    return references

# --- Grad-CAM Logic ---
def generate_gradcam(img_array, model, last_conv_layer_name):
    """
    Generates a Grad-CAM heatmap for a given image.
    """
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        class_channel = preds[:, 0]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def apply_heatmap(heatmap, original_img_path, output_path):
    img = cv2.imread(original_img_path)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed_img = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
    cv2.imwrite(output_path, superimposed_img)

# --- Routes ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)

    if file:
        filename = datetime.now().strftime("%Y%m%d_%H%M%S_") + file.filename
        filepath = os.path.join('static/uploads', filename)
        file.save(filepath)

        # Preprocessing
        img = cv2.imread(filepath)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224))
        img_array = np.expand_dims(img_resized, axis=0) / 255.0

        # Prediction
        prediction_prob = model.predict(img_array)[0][0]
        prediction_label = "Pneumonia" if prediction_prob > 0.5 else "Normal"
        confidence = float(prediction_prob if prediction_prob > 0.5 else 1 - prediction_prob) * 100

        # Grad-CAM Heatmap
        try:
            last_conv_layer = find_last_conv_layer(model)
            if last_conv_layer:
                heatmap = generate_gradcam(img_array, model, last_conv_layer)
                heatmap_path = os.path.join('static/heatmaps', 'heatmap_' + filename)
                apply_heatmap(heatmap, filepath, heatmap_path)
            else:
                print("No Conv2D layer found for heatmap generation.")
                heatmap_path = None
        except Exception as e:
            print(f"Heatmap generation failed: {e}")
            heatmap_path = None

        # Generate Descriptive Insight
        observation = get_ai_insight(prediction_label, confidence)
        
        # Medical References (Google Docking)
        references = get_medical_references(prediction_label)

        # Store in DB
        result = AnalysisResult(
            image_name=filename,
            prediction=prediction_label,
            confidence=confidence,
            observation_text=observation
        )
        db.session.add(result)
        db.session.commit()

        return render_template('result.html', 
                               prediction=prediction_label, 
                               confidence=round(confidence, 2),
                               observation=observation,
                               references=references,
                               original_img='uploads/' + filename,
                               heatmap_img='heatmaps/heatmap_' + filename if heatmap_path else None)

@app.route('/history')
def history():
    results = AnalysisResult.query.order_by(AnalysisResult.timestamp.desc()).all()
    return render_template('history.html', results=results)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
