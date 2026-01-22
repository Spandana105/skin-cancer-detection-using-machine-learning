import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import cv2
import os
from datetime import datetime

class SkinCancerTrainer:
    def __init__(self):
        self.model = None
        self.history = None
        
    def create_efficientnet_model(self, num_classes=2):
        """Create EfficientNet B7 based model"""
        base_model = keras.applications.EfficientNetB7(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        return model
    
    def create_vision_transformer(self, num_classes=2):
        """Create Vision Transformer model"""
        # This is a simplified ViT implementation
        # For full implementation, you'd use a proper ViT architecture
        
        inputs = layers.Input(shape=(224, 224, 3))
        
        # CNN backbone for feature extraction
        x = layers.Conv2D(32, 3, activation='relu')(inputs)
        x = layers.MaxPooling2D()(x)
        x = layers.Conv2D(64, 3, activation='relu')(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Conv2D(128, 3, activation='relu')(x)
        x = layers.GlobalAveragePooling2D()(x)
        
        # Dense layers
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(num_classes, activation='softmax')(x)
        
        model = keras.Model(inputs, outputs)
        return model
    
    def create_ensemble_model(self, models):
        """Create ensemble of multiple models"""
        model_input = keras.Input(shape=(224, 224, 3))
        outputs = []
        
        for model in models:
            # Make sure each model is callable
            if callable(model):
                output = model(model_input)
                outputs.append(output)
        
        # Average the predictions
        averaged = layers.Average()(outputs)
        
        ensemble_model = keras.Model(inputs=model_input, outputs=averaged)
        return ensemble_model
    
    def load_and_preprocess_data(self, data_dir):
        """Load and preprocess skin cancer dataset"""
        # This is a placeholder for actual data loading
        # In practice, you would load from ISIC dataset or similar
        
        print("Loading and preprocessing data...")
        
        # Mock data generation for demonstration
        # Replace this with actual data loading
        num_samples = 1000
        X = np.random.rand(num_samples, 224, 224, 3).astype(np.float32)
        y = np.random.randint(0, 2, num_samples)
        
        return X, y
    
    def train_model(self, model, X_train, y_train, X_val, y_val, epochs=50):
        """Train the model"""
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max'
            )
        ]
        
        # Train model
        self.history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        return model
    
    def evaluate_model(self, model, X_test, y_test):
        """Evaluate model performance"""
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Metrics
        accuracy = np.mean(y_pred_classes == y_test)
        report = classification_report(y_test, y_pred_classes)
        cm = confusion_matrix(y_test, y_pred_classes)
        
        print(f"Test Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(report)
        
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('confusion_matrix.png')
        plt.close()
        
        return accuracy, report, cm
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        plt.close()

def main():
    """Main training function"""
    trainer = SkinCancerTrainer()
    
    # Load data
    print("Loading data...")
    X, y = trainer.load_and_preprocess_data('data/skin_cancer')
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create and train EfficientNet model
    print("Creating EfficientNet model...")
    efficientnet_model = trainer.create_efficientnet_model()
    
    print("Training EfficientNet model...")
    efficientnet_model = trainer.train_model(
        efficientnet_model, X_train, y_train, X_val, y_val, epochs=50
    )
    
    # Evaluate model
    print("Evaluating model...")
    accuracy, report, cm = trainer.evaluate_model(efficientnet_model, X_test, y_test)
    
    # Plot training history
    trainer.plot_training_history()
    
    # Save model
    efficientnet_model.save('skin_cancer_efficientnet.h5')
    print("Model saved successfully!")
    
    # Print final results
    print("\n" + "="*50)
    print("TRAINING COMPLETED")
    print("="*50)
    print(f"Final Test Accuracy: {accuracy:.4f}")
    print(f"Model saved as: skin_cancer_efficientnet.h5")

if __name__ == "__main__":
    main()