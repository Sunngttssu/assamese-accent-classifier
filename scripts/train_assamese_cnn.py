import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder # We don't need this, but good to keep for imports
import matplotlib.pyplot as plt
import math

# --- GPU CONFIGURATION BLOCK ---
def setup_gpu():
    """Configures TensorFlow to use the GPU with memory growth."""
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # Set TensorFlow to only use the first GPU
            tf.config.experimental.set_visible_devices(gpus[0], 'GPU')
            # Enable memory growth to prevent TensorFlow from pre-allocating all memory
            tf.config.experimental.set_memory_growth(gpus[0], True)
            print("--- GPU Setup Complete ---")
            print(f"Using GPU: {gpus[0].name}")
        except RuntimeError as e:
            # Catch errors if GPU setup fails (e.g., if GPU is already initialized)
            print(f"Error setting up GPU: {e}")
    else:
        print("No GPU detected. Training will run on CPU.")
    
# Call the setup function immediately
setup_gpu()
# -------------------------------


# --- Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

FEATURE_FILE = os.path.join(PROJECT_ROOT, "data", "features", "language", "features_normalized.npz")
# *** NEW: Save to a different model file ***
MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "models", "binary_assamese_model.keras")
RESULTS_SAVE_PATH = os.path.join(PROJECT_ROOT, "results", "language", "binary_cnn")

EPOCHS = 50
BATCH_SIZE = 32
# ---------------------

def load_data(feature_path):
    print(f"Loading NORMALIZED features from: {feature_path}")
    try:
        data = np.load(feature_path)
        X = data['X']
        y = data['y']
        
        # --- THIS IS THE CRITICAL CHANGE ---
        # Remap labels: 0 (assamese) -> 1, all others (1,2,3,4) -> 0
        print(f"Original labels (first 10): {y[:10]}")
        y_binary = (y == 0).astype(int) # y == 0 is Assamese (label 0 from our mapping)
        print(f"Binary labels (first 10):   {y_binary[:10]}")
        # -------------------------------------
        
        return X, y_binary
        
    except FileNotFoundError:
        print(f"[Error] Normalized feature file not found.")
        print("Please run normalize_features.py first.")
        return None, None

def build_binary_model(input_shape):
    """Builds a BINARY CNN model"""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3),
        
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.4),
        
        Flatten(),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        
        # --- CRITICAL MODEL CHANGE ---
        # 1 output neuron with a 'sigmoid' activation for binary (0 or 1) output
        Dense(1, activation='sigmoid')
    ])
    
    # --- CRITICAL COMPILE CHANGE ---
    # We use 'binary_crossentropy' for a yes/no problem
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Learning Rate Scheduler (same as before)
def step_decay(epoch):
    initial_lrate = 0.001
    drop = 0.5
    epochs_drop = 10.0
    lrate = initial_lrate * math.pow(drop, math.floor((1+epoch)/epochs_drop))
    return lrate

def main():
    print("--- Starting BINARY CNN Training (Assamese vs. Other) ---")
    
    # 1. Load and Transform Data
    X, y = load_data(FEATURE_FILE)
    if X is None: return

    # 2. Prepare Features (No OneHotEncoder needed)
    X = X[..., np.newaxis] # Add channel dimension for CNN
    
    # 3. Split Data (Stratify on the new binary 'y')
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 4. Train
    print("Building binary model...")
    model = build_binary_model(X_train.shape[1:])
    model.summary()
    
    # --- Updated Callbacks ---
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    lr_scheduler = LearningRateScheduler(step_decay)
    
    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop, lr_scheduler]
    )
    
    # 5. Save
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    model.save(MODEL_SAVE_PATH)
    print(f"Binary CNN Model saved to {MODEL_SAVE_PATH}")

    # 6. Plot
    os.makedirs(RESULTS_SAVE_PATH, exist_ok=True)
    plt.plot(history.history['accuracy'], label='Train')
    plt.plot(history.history['val_accuracy'], label='Val')
    plt.title('Binary CNN Accuracy')
    plt.legend()
    plt.savefig(os.path.join(RESULTS_SAVE_PATH, "binary_cnn_accuracy.png"))
    
    plt.figure()
    plt.plot(history.history['loss'], label='Train')
    plt.plot(history.history['val_loss'], label='Val')
    plt.title('Binary CNN Loss')
    plt.legend()
    plt.savefig(os.path.join(RESULTS_SAVE_PATH, "binary_cnn_loss.png"))
    print(f"Plots saved to {RESULTS_SAVE_PATH}")

if __name__ == "__main__":
    main()