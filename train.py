"""
Training Script for Image Classification Model
================================================
This script loads the dataset, trains the model, and evaluates performance.
Run this before using the Flask app.
"""

from model import load_dataset, train_model, save_model


def main():
    """
    Main training function.
    """
    print("="*60)
    print("IMAGE CLASSIFICATION - DECISION TREE")
    print("="*60)
    
    # Step 1: Load dataset
    X, y, class_labels = load_dataset()
    
    print(f"\nDataset Summary:")
    print(f"  - Total samples: {len(X)}")
    print(f"  - Feature vector size: {X.shape[1]}")
    print(f"  - Classes: {class_labels}")
    
    # Step 2: Train model
    model = train_model(X, y, class_labels)
    
    # Step 3: Save model
    save_model(model, class_labels)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"\nTo use the model, run: python app.py")
    print(f"Then open http://localhost:5000 in your browser")


if __name__ == "__main__":
    main()