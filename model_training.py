import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import os
import cv2
from PIL import Image
import opendatasets as od

class SkinCancerModel:
    def __init__(self):
        self.model = None
        self.history = None
        self.class_names = ['Benign', 'Malignant']
        
    def download_and_prepare_data(self):
        """Download and prepare HAM10000 dataset"""
        print("Downloading HAM10000 dataset...")
        dataset_url = "https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000"
        od.download(dataset_url)
        
        # Load metadata
        metadata_path = "skin-cancer-mnist-ham10000/HAM10000_metadata.csv"
        self.df = pd.read_csv(metadata_path)
        
        # Map diagnoses to binary classes
        malignant_lesions = ['mel', 'bcc', 'akiec']  # melanoma, basal cell carcinoma, actinic keratosis
        self.df['binary_label'] = self.df['dx'].apply(
            lambda x: 1 if x in malignant_lesions else 0
        )
        self.df['label_name'] = self.df['binary_label'].apply(
            lambda x: 'Malignant' if x == 1 else 'Benign'
        )
        
        print("Class distribution:")
        print(self.df['label_name'].value_counts())
        
    def load_and_preprocess_images(self, img_size=(224, 224)):
        """Load and preprocess images"""
        print("Loading and preprocessing images...")
        images = []
        labels = []
        
        image_paths = [
            "skin-cancer-mnist-ham10000/hmnist_28_28_RGB.csv",
            "skin-cancer-mnist-ham10000/hmnist_28_28_L.csv"
        ]
        
        # Try to load from CSV first (faster)
        for csv_path in image_paths:
            if os.path.exists(csv_path):
                print(f"Loading from {csv_path}")
                df_images = pd.read_csv(csv_path)
                # Use first 1000 samples for demo (remove this limit for full training)
                df_images = df_images.iloc[:1000]
                
                for idx, row in df_images.iterrows():
                    if idx >= len(self.df):
                        break
                    # Get pixel values (excluding label column)
                    pixels = row.values[:-1] if 'label' in row.index else row.values
                    
                    if len(pixels) == 28*28*3:  # RGB
                        img_array = pixels.reshape(28, 28, 3).astype(np.float32)
                    else:  # Grayscale
                        img_array = pixels.reshape(28, 28).astype(np.float32)
                        img_array = np.stack([img_array]*3, axis=-1)
                    
                    # Resize to target size
                    img_array = cv2.resize(img_array, img_size)
                    # Normalize to [0, 1]
                    img_array = img_array / 255.0
                    
                    images.append(img_array)
                    labels.append(self.df.iloc[idx]['binary_label'])
                
                break
        
        # If CSV loading fails, create dummy data for demo
        if len(images) == 0:
            print("Creating demo data...")
            for i in range(1000):
                # Create dummy images
                img_array = np.random.rand(224, 224, 3).astype(np.float32)
                images.append(img_array)
                labels.append(np.random.randint(0, 2))
        
        return np.array(images), np.array(labels)
    
    def create_data_generators(self, X_train, y_train, X_val, y_val):
        """Create data generators with augmentation"""
        train_datagen = keras.preprocessing.image.ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            zoom_range=0.2,
            shear_range=0.2,
            fill_mode='nearest'
        )
        
        val_datagen = keras.preprocessing.image.ImageDataGenerator()
        
        train_generator = train_datagen.flow(X_train, y_train, batch_size=32)
        val_generator = val_datagen.flow(X_val, y_val, batch_size=32)
        
        return train_generator, val_generator
    
    def build_model(self):
        """Build EfficientNetB0 based model"""
        # Load pre-trained EfficientNetB0
        base_model = keras.applications.EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )
        
        # Freeze base model initially
        base_model.trainable = False
        
        # Add custom classification head
        inputs = keras.Input(shape=(224, 224, 3))
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)
        
        self.model = keras.Model(inputs, outputs)
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        print("Model built successfully!")
        return self.model
    
    def train_model(self, epochs=20):
        """Train the model"""
        # Prepare data
        X, y = self.load_and_preprocess_images()
        
        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
        )  # 0.176 * 0.85 ≈ 0.15
        
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Test samples: {len(X_test)}")
        
        # Create data generators
        train_gen, val_gen = self.create_data_generators(X_train, y_train, X_val, y_val)
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                patience=5,
                restore_best_weights=True,
                monitor='val_loss'
            ),
            keras.callbacks.ModelCheckpoint(
                'models/skin_cancer_model.h5',
                save_best_only=True,
                monitor='val_accuracy'
            ),
            keras.callbacks.ReduceLROnPlateau(
                factor=0.2,
                patience=3,
                min_lr=1e-7
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        # Fine-tuning
        print("Starting fine-tuning...")
        base_model = self.model.layers[1]
        base_model.trainable = True
        
        # Fine-tune from this layer onwards
        fine_tune_at = len(base_model.layers) // 2
        
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001/10),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        fine_tune_epochs = 10
        total_epochs = epochs + fine_tune_epochs
        
        self.history_fine = self.model.fit(
            train_gen,
            epochs=total_epochs,
            initial_epoch=self.history.epoch[-1],
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        # Save test data for evaluation
        self.X_test = X_test
        self.y_test = y_test
        
        return self.history
    
    def plot_training_history(self):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0,0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0,0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0,0].set_title('Model Accuracy')
        axes[0,0].set_xlabel('Epoch')
        axes[0,0].set_ylabel('Accuracy')
        axes[0,0].legend()
        
        # Loss
        axes[0,1].plot(self.history.history['loss'], label='Training Loss')
        axes[0,1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0,1].set_title('Model Loss')
        axes[0,1].set_xlabel('Epoch')
        axes[0,1].set_ylabel('Loss')
        axes[0,1].legend()
        
        # Precision
        axes[1,0].plot(self.history.history['precision'], label='Training Precision')
        axes[1,0].plot(self.history.history['val_precision'], label='Validation Precision')
        axes[1,0].set_title('Model Precision')
        axes[1,0].set_xlabel('Epoch')
        axes[1,0].set_ylabel('Precision')
        axes[1,0].legend()
        
        # Recall
        axes[1,1].plot(self.history.history['recall'], label='Training Recall')
        axes[1,1].plot(self.history.history['val_recall'], label='Validation Recall')
        axes[1,1].set_title('Model Recall')
        axes[1,1].set_xlabel('Epoch')
        axes[1,1].set_ylabel('Recall')
        axes[1,1].legend()
        
        plt.tight_layout()
        plt.savefig('static/training_history.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return fig

if __name__ == "__main__":
    # Create models directory
    os.makedirs('models', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    # Train model
    model_trainer = SkinCancerModel()
    model_trainer.download_and_prepare_data()
    model_trainer.build_model()
    model_trainer.train_model(epochs=20)
    model_trainer.plot_training_history()