import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import sounddevice as sd
from scipy.io.wavfile import write
import librosa
import math

# --- Critical Installations ---
# You must run these first: pip install sounddevice scipy librosa
# ------------------------------

# --- Configuration (MUST MATCH YOUR TRAINING SCRIPT) ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "models", "binary_assamese_model.keras")
TEMP_RECORD_FILE = os.path.join(PROJECT_ROOT, "temp_cnn_recording.wav")

TARGET_SR = 16000           # Sample rate (must match training)
N_MFCC = 13                 # Number of MFCC coefficients (must match training)
N_FFT = 1024                # FFT window size (must match training)
HOP_LENGTH = 512            # Hop length (must match training)
MAX_PADDING = 200            # CRITICAL FIX: To match CNN's required 3200 flattened size
RECORDING_DURATION_SEC = 10 # Duration to record from microphone

# ----------------------------------------------------------------------------------
# *** CORRECTED NORMALIZATION CONSTANTS ***
GLOBAL_MEAN = -21.31773015435581
GLOBAL_STD = 28.90910862516807
# ----------------------------------------------------------------------------------

def record_user_voice():
    """Records audio from the microphone for a fixed duration."""
    
    SR = TARGET_SR 
    
    print(f"\n--- Starting 🎤 recording for {RECORDING_DURATION_SEC} seconds ---")
    print("Speak now...")
    
    # Record audio data
    recording = sd.rec(int(RECORDING_DURATION_SEC * SR), samplerate=SR, channels=1, dtype='float32')
    
    # Wait until recording is finished
    sd.wait() 
    
    print("Recording finished. Processing...")
    
    # Save the recorded data to a temporary WAV file
    write(TEMP_RECORD_FILE, SR, recording)
    
    return TEMP_RECORD_FILE

def extract_mfcc(audio_path):
    """Extracts MFCC features, matching training preprocessing, and applies standardization."""
    
    try:
        audio, sr = librosa.load(audio_path, sr=TARGET_SR, mono=True)
    except Exception as e:
        raise ValueError(f"Failed to load audio for MFCC extraction: {e}")

    # Extract MFCCs
    mfccs = librosa.feature.mfcc(
        y=audio, 
        sr=sr, 
        n_mfcc=N_MFCC, 
        n_fft=N_FFT, 
        hop_length=HOP_LENGTH
    )
    
    # Apply padding/truncation to match MAX_PADDING
    if mfccs.shape[1] < MAX_PADDING:
        pad_width = MAX_PADDING - mfccs.shape[1]
        mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        mfccs = mfccs[:, :MAX_PADDING]

    # Add channel dimension and batch dimension: Shape (1, 40, 40, 1)
    mfccs = mfccs[np.newaxis, ..., np.newaxis] 
    
    # *** CRITICAL STEP: Apply Standardization (Normalization) ***
    # Fixes the probability output by matching the training data's scale
    mfccs = (mfccs - GLOBAL_MEAN) / GLOBAL_STD
    
    return mfccs

def main():
    # 1. Load Model
    try:
        print("Loading trained Binary CNN model...")
        model = load_model(MODEL_SAVE_PATH)
        print(f"Binary CNN Model loaded successfully.\n")
        
    except Exception as e:
        print(f"ERROR: Could not load the model from {MODEL_SAVE_PATH}.")
        print(f"Details: {e}")
        return

    # 2. Record User Voice
    try:
        TEST_AUDIO_PATH = record_user_voice()
    except Exception as e:
        print(f"\nERROR: Failed to record from microphone. Ensure your microphone is connected.")
        print(f"Details: {e}")
        return

    # 3. Process and Classify
    print(f"\n--- Classifying Recorded Audio ---")
    
    try:
        X_test = extract_mfcc(TEST_AUDIO_PATH)
        
        # Predict: Output is a single probability (0 to 1) due to sigmoid activation
        probability = model.predict(X_test, verbose=0)[0][0] # verbose=0 hides the progress bar
        
        # Binary Decision: 1 is Assamese, 0 is Not Assamese
        prediction = 1 if probability > 0.5 else 0
        
        # Convert prediction back to labels
        if prediction == 1:
            binary_label = "Class 1: Assamese (Identified)"
        else:
            binary_label = "Class 0: Not Assamese (Identified)"
            
        print(f"Binary Classification: **{binary_label}**")
        print(f"Probability (Assamese): {probability:.4f}")
        print(f"--------------------------------------------------")
        
    except Exception as e:
        print(f"An error occurred during classification: {e}")
        
    finally:
        # Clean up the temporary file
        if os.path.exists(TEMP_RECORD_FILE):
            os.remove(TEMP_RECORD_FILE)

if __name__ == "__main__":
    main()