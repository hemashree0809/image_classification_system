"""
Image Classification Model using Decision Tree Algorithm
=========================================================
This module handles data loading, preprocessing, training, and prediction.
"""

import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle
import matplotlib.pyplot as plt
import seaborn as sns


# Configuration
IMAGE_SIZE = 64  # Resize images to 64x64
DATASET_PATH = "."  # Current directory contains class folders
MODEL_PATH = "model.pkl"

# Define valid dataset folders (exclude system folders)
VALID_CLASSES = ['cats_set', 'dogs_set']

# Limit images per class for faster training (set to None for all images)
MAX_IMAGES_PER_CLASS = 200


def load_dataset():
    """
    Load images from dataset folder automatically.
    Each subfolder represents a class label.
    
    Returns:
        X: Feature array (flattened images)
        y: Label array
        class_labels: List of class names
    """
    print("Loading dataset...")
    
    X = []
    y = []
    class_labels = []
    
    # Process only valid dataset folders
    for folder_name in VALID_CLASSES:
        folder_path = os.path.join(DATASET_PATH, folder_name)
        
        # Skip if directory doesn't exist
        if not os.path.isdir(folder_path):
            print(f"Warning: {folder_name} not found, skipping...")
            continue
        
        # Add class label
        class_labels.append(folder_name)
        class_index = len(class_labels) - 1
        
        print(f"Processing class: {folder_name}")
        
        # Load images in the folder (with limit)
        image_count = 0
        for image_name in os.listdir(folder_path):
            # Check limit
            if MAX_IMAGES_PER_CLASS and image_count >= MAX_IMAGES_PER_CLASS:
                break
            
            image_path = os.path.join(folder_path, image_name)
            
            # Skip non-image files
            if not image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            
            try:
                # Preprocess image
                features = preprocess_image(image_path)
                X.append(features)
                y.append(class_index)
                image_count += 1
            except Exception as e:
                print(f"Error loading {image_path}: {e}")
    
    return np.array(X), np.array(y), class_labels


def preprocess_image(image_path):
    """
    Preprocess a single image:
    - Convert to grayscale
    - Resize to 64x64
    - Flatten to 1D vector
    - Normalize pixel values
    
    Args:
        image_path: Path to image file
        
    Returns:
        Flattened normalized feature vector
    """
    # Open image
    img = Image.open(image_path)
    
    # Convert to grayscale
    img = img.convert('L')
    
    # Resize to 64x64
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    
    # Convert to numpy array and flatten
    img_array = np.array(img).flatten()
    
    # Normalize pixel values (0-255 to 0-1)
    img_array = img_array / 255.0
    
    return img_array


def train_model(X, y, class_labels):
    """
    Train the Decision Tree classifier.
    
    Args:
        X: Feature array
        y: Label array
        class_labels: List of class names
        
    Returns:
        Trained model
    """
    print("\nTraining Decision Tree model...")
    
    # Split data into training and testing sets (80-20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Create and train the model
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate on test set
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n{'='*50}")
    print("MODEL EVALUATION")
    print(f"{'='*50}")
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Confusion Matrix
    print(f"\n{'='*50}")
    print("CONFUSION MATRIX")
    print(f"{'='*50}")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Plot confusion matrix
    plot_confusion_matrix(cm, class_labels)
    
    # Classification Report
    print(f"\n{'='*50}")
    print("CLASSIFICATION REPORT")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred, target_names=class_labels))
    
    return model


def plot_confusion_matrix(cm, class_names):
    """
    Plot confusion matrix using seaborn/matplotlib.
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()
    print("\nConfusion matrix saved as 'confusion_matrix.png'")


def save_model(model, class_labels):
    """
    Save trained model to file using pickle.
    
    Args:
        model: Trained model
        class_labels: List of class names
    """
    model_data = {
        'model': model,
        'class_labels': class_labels,
        'image_size': IMAGE_SIZE
    }
    
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"\nModel saved as '{MODEL_PATH}'")


def load_model():
    """
    Load trained model from file.
    
    Returns:
        Tuple of (model, class_labels)
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found. Please run train.py first.")
    
    with open(MODEL_PATH, 'rb') as f:
        model_data = pickle.load(f)
    
    return model_data['model'], model_data['class_labels']


def predict_image(image_path, model=None, class_labels=None):
    """
    Predict the class of a single image.
    
    Args:
        image_path: Path to image file
        model: Trained model (optional, will load if not provided)
        class_labels: List of class names (optional)
        
    Returns:
        Predicted class label
    """
    # Load model if not provided
    if model is None or class_labels is None:
        model, class_labels = load_model()
    
    # Preprocess the image
    features = preprocess_image(image_path)
    
    # Reshape for prediction (1 sample)
    features = features.reshape(1, -1)
    
    # Predict
    prediction = model.predict(features)
    predicted_class = class_labels[prediction[0]]
    
    return predicted_class


# Main execution
if __name__ == "__main__":
    # Load dataset
    X, y, class_labels = load_dataset()
    
    print(f"\nTotal samples: {len(X)}")
    print(f"Feature vector size: {X.shape[1]}")
    print(f"Classes: {class_labels}")
    
    # Train model
    model = train_model(X, y)
    
    # Save model
    save_model(model, class_labels)
    
    print("\n" + "="*50)
    print("Training complete!")
    print("="*50)