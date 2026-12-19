import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import matplotlib.pyplot as plt
import math

# --- Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

FEATURE_FILE = os.path.join(PROJECT_ROOT, "data", "features", "language", "features_normalized.npz")
MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "models", "cnn_language_model.keras")
RESULTS_SAVE_PATH = os.path.join(PROJECT_ROOT, "results", "language", "cnn")

EPOCHS = 50 # Increased max epochs, EarlyStopping will find the best one
BATCH_SIZE = 32
# ---------------------

def load_data(feature_path):
    print(f"Loading NORMALIZED features from: {feature_path}")
    try:
        data = np.load(feature_path)
        X = data['X']
        y = data['y']
        return X, y
    except FileNotFoundError:
        print(f"[Error] Normalized feature file not found.")
        print("Please run normalize_features.py first.")
        return None, None

def build_cnn_model(input_shape, num_classes):
    """Builds an optimized CNN model"""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3), # Adjusted dropout
        
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.4), # Adjusted dropout
        
        Flatten(),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# --- New Learning Rate Scheduler ---
def step_decay(epoch):
    """Decays the learning rate every 10 epochs"""
    initial_lrate = 0.001
    drop = 0.5
    epochs_drop = 10.0
    lrate = initial_lrate * math.pow(drop, math.floor((1+epoch)/epochs_drop))
    return lrate
# -----------------------------------

def main():
    print("--- Starting OPTIMIZED CNN Training (Plan A) ---")
    
    # 1. Load Data
    X, y = load_data(FEATURE_FILE)
    if X is None: return

    # 2. Prepare Labels & Features
    encoder = OneHotEncoder(sparse_output=False)
    y_onehot = encoder.fit_transform(y.reshape(-1, 1))
    X = X[..., np.newaxis] 
    
    # 3. Split Data
    X_train, X_val, y_train, y_val = train_test_split(X, y_onehot, test_size=0.2, random_state=42, stratify=y_onehot)
    
    # 4. Train
    print("Building model...")
    model = build_cnn_model(X_train.shape[1:], len(y_onehot[0]))
    model.summary()
    
    # --- Updated Callbacks ---
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    lr_scheduler = LearningRateScheduler(step_decay)
    # -------------------------
    
    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop, lr_scheduler] # <-- We use both callbacks
    )
    
    # 5. Save
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    model.save(MODEL_SAVE_PATH)
    print(f"CNN Model saved to {MODEL_SAVE_PATH}")

    # 6. Plot
    os.makedirs(RESULTS_SAVE_PATH, exist_ok=True)
    plt.plot(history.history['accuracy'], label='Train')
    plt.plot(history.history['val_accuracy'], label='Val')
    plt.title('CNN Accuracy')
    plt.legend()
    plt.savefig(os.path.join(RESULTS_SAVE_PATH, "cnn_accuracy.png"))
    
    plt.figure()
    plt.plot(history.history['loss'], label='Train')
    plt.plot(history.history['val_loss'], label='Val')
    plt.title('CNN Loss')
    plt.legend()
    plt.savefig(os.path.join(RESULTS_SAVE_PATH, "cnn_loss.png"))
    print(f"Plots saved to {RESULTS_SAVE_PATH}")

if __name__ == "__main__":
    main()