import os
import numpy as np
from sklearn.preprocessing import StandardScaler

# --- Configuration ---
# Build "absolute" paths from this script's location.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

FEATURE_IN_PATH = os.path.join(PROJECT_ROOT, "data", "features", "language", "features.npz")
FEATURE_OUT_PATH = os.path.join(PROJECT_ROOT, "data", "features", "language", "features_normalized.npz")
# ---------------------

def main():
    print(f"--- Loading features from: {FEATURE_IN_PATH} ---")
    
    try:
        data = np.load(FEATURE_IN_PATH)
        X = data['X']
        y = data['y']
    except FileNotFoundError:
        print(f"[Error] File not found: {FEATURE_IN_PATH}")
        print("Please run extract_features.py first.")
        return

    print(f"Original data shape: {X.shape}") # (n_samples, n_mfcc, n_frames)
    
    # 1. Reshape for Normalization
    # We need to fit the scaler on all MFCC values at once.
    # Reshape from (n_samples, 13, 200) to (n_samples * 200, 13)
    n_samples, n_mfcc, n_frames = X.shape
    X_reshaped = X.transpose(0, 2, 1).reshape(-1, n_mfcc)
    
    print(f"Reshaped data for scaling: {X_reshaped.shape}")

    # 2. Fit the Scaler
    scaler = StandardScaler()
    print("Fitting StandardScaler...")
    scaler.fit(X_reshaped)
    
    # 3. Apply the Scaler
    print("Transforming data...")
    X_scaled_reshaped = scaler.transform(X_reshaped)
    
    print("--- Normalization Parameters ---")
    print(f"GLOBAL_MEAN (mu): {scaler.mean_.mean()}") # Print the average of all feature means
    print(f"GLOBAL_STD (sigma): {scaler.scale_.mean()}")
    
    # 4. Reshape Back to Original Shape
    # (n_samples * 200, 13) -> (n_samples, 200, 13) -> (n_samples, 13, 200)
    X_scaled = X_scaled_reshaped.reshape(n_samples, n_frames, n_mfcc).transpose(0, 2, 1)
    
    print(f"Data successfully scaled. New shape: {X_scaled.shape}")
    
    # 5. Save the new normalized file
    np.savez_compressed(
        FEATURE_OUT_PATH,
        X=X_scaled,  # The normalized features
        y=y          # The original labels
    )
    
    print(f"\n--- Normalized features saved to: {FEATURE_OUT_PATH} ---")
    print("This file is now ready for training the CNN.")

if __name__ == "__main__":
    main()