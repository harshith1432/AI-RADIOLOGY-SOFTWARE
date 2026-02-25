import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

def build_model(input_shape=(224, 224, 3)):
    """
    Builds a simple CNN model for Pneumonia detection.
    In a real production environment, you might use Transfer Learning (e.g., ResNet50).
    """
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid') # Binary classification: Normal vs Pneumonia
    ])

    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

def train_simulated_model():
    """
    Simulates training by creating dummy data and saving the model.
    This ensures the software is runnable immediately.
    """
    print("Initializing model training workflow...")
    
    # Create dummy data for simulation
    num_samples = 100
    img_size = (224, 224, 3)
    X_train = np.random.rand(num_samples, *img_size).astype('float32')
    y_train = np.random.randint(2, size=num_samples).astype('float32')

    model = build_model()
    
    print("Training the model (simulated)...")
    model.fit(X_train, y_train, epochs=1, batch_size=10)
    
    model_path = 'model.h5'
    model.save(model_path)
    print(f"Model saved successfully at {model_path}")

if __name__ == "__main__":
    train_simulated_model()
