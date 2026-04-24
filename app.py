"""
Flask Web Application for Image Classification
===============================================
A web app that allows users to upload images and get predictions
using the trained Decision Tree model.
"""

import os
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np

# Import from model module
from model import load_model, preprocess_image

# Configuration
app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Change this for production

# Upload folder
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def allowed_file(filename):
    """
    Check if the file has an allowed extension.
    
    Args:
        filename: Name of the file
        
    Returns:
        True if allowed, False otherwise
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(image_path):
    """
    Predict the class of an image using the trained model.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Predicted class label
    """
    try:
        # Load the trained model
        model, class_labels = load_model()
        
        # Preprocess the image
        features = preprocess_image(image_path)
        
        # Reshape for prediction (1 sample)
        features = features.reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features)
        predicted_class = class_labels[prediction[0]]
        
        return predicted_class
    
    except Exception as e:
        raise Exception(f"Error during prediction: {str(e)}")


@app.route('/')
def index():
    """
    Home page with image upload form.
    """
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle image upload and prediction.
    """
    # Check if file was uploaded
    if 'image' not in request.files:
        flash('No file selected')
        return redirect(url_for('index'))
    
    file = request.files['image']
    
    # Check if file was selected
    if file.filename == '':
        flash('No file selected')
        return redirect(url_for('index'))
    
    # Validate file
    if not allowed_file(file.filename):
        flash('Invalid file type. Please upload a JPG or PNG image.')
        return redirect(url_for('index'))
    
    try:
        # Save the uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Make prediction
        predicted_class = predict_image(filepath)
        
        # Render result page
        return render_template('result.html',
                             image_path=filepath,
                             prediction=predicted_class)
    
    except FileNotFoundError as e:
        flash('Model not found. Please run train.py first.')
        return redirect(url_for('index'))
    
    except Exception as e:
        flash(f'Error: {str(e)}')
        return redirect(url_for('index'))


@app.errorhandler(413)
def request_entity_too_large(error):
    """
    Handle file too large error.
    """
    flash('File too large. Please upload an image smaller than 16MB.')
    return redirect(url_for('index'))


# Run the application
if __name__ == '__main__':
    print("="*60)
    print("Starting Image Classification Web App")
    print("="*60)
    print("\nMake sure you have run 'python train.py' first!")
    print("Then open http://localhost:5000 in your browser")
    print("="*60)
    
    app.run(debug=True)