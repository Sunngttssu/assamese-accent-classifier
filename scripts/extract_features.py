import os
import librosa
import numpy as np
import soundfile as sf
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
import warnings
from datasets import load_dataset

# --- Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PROCESSED_SAVE_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "language_recognition")
FEATURE_SAVE_PATH = os.path.join(PROJECT_ROOT, "data", "features", "language")
FEATURE_FILE = "features.npz"

# We are using 'google/fleurs'. This will work.
LANGUAGES_TO_PROCESS = {
    "assamese": "as_in",
    "bengali": "bn_in",
    "hindi": "hi_in",
    "tamil": "ta_in",
    "telugu": "te_in"
}
SAMPLES_PER_LANGUAGE = 10000  # We set this to 5000
TARGET_SR = 16000 # Standard sampling rate
N_MFCC = 13       
MAX_LEN_FRAMES = 200
# ---------------------

def process_audio_sample(audio_data, target_sr, n_mfcc, max_len):
    try:
        y = audio_data['array']
        sr = audio_data['sampling_rate']
        
        if sr != target_sr:
            y_resampled = librosa.resample(y, orig_sr=sr, target_sr=target_sr)  
        else:
            y_resampled = y
            
        mfccs = librosa.feature.mfcc(y=y_resampled, sr=target_sr, n_mfcc=n_mfcc)    
        
        if mfccs.shape[1] < max_len:
            pad_width = max_len - mfccs.shape[1]
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
        else:
            mfccs = mfccs[:, :max_len]
            
        return y_resampled, mfccs
        
    except Exception as e:
        print(f"  [Warning] Skipping a sample due to error: {e}")
        return None, None

def main():
    print("--- Starting Data Download, Processing, and Feature Extraction ---")
    
    if os.system("ffmpeg -version > NUL 2>&1") != 0:
        print("\n[CRITICAL ERROR] FFmpeg not found. Please install it, restart your terminal, and try again.")
        return

    X = []  # To store features
    y = []  # To store labels
    
    encoder = LabelEncoder()
    encoder.fit(list(LANGUAGES_TO_PROCESS.keys()))

    for lang_full_name, lang_code in LANGUAGES_TO_PROCESS.items():
        print(f"\nProcessing: {lang_full_name.upper()} (Code: {lang_code})")
        lang_wav_save_dir = os.path.join(PROCESSED_SAVE_PATH, lang_full_name)
        os.makedirs(lang_wav_save_dir, exist_ok=True)
            
        try:
            # Load 'google/fleurs'. This will work with our older 'datasets' library
            # and the 'trust_remote_code=True' flag.
            dataset = load_dataset(
                "google/fleurs", 
                lang_code, 
                split='train',
                trust_remote_code=True  # This is now REQUIRED and WILL work
            )
        except Exception as e:
            print(f"  [Error] Could not load dataset for {lang_code}. Error: {e}")
            continue
        
        # We take the first N samples (or all, if fewer are available)
        num_to_save = min(len(dataset), SAMPLES_PER_LANGUAGE)
        print(f"  Found {len(dataset)} samples. Processing and saving {num_to_save}...")
        dataset_subset = dataset.select(range(num_to_save))
            
        saved_count = 0
        for i, item in enumerate(tqdm(dataset_subset, desc=f"Processing {lang_full_name}")):
            try:
                # This will use librosa + FFmpeg, not torchcodec
                y_resampled, features = process_audio_sample(item['audio'], TARGET_SR, N_MFCC, MAX_LEN_FRAMES)
            
                if y_resampled is not None and features is not None:
                    X.append(features)
                    y.append(lang_full_name)
                    wav_filename = os.path.join(lang_wav_save_dir, f"{lang_full_name}_{i}.wav")
                    sf.write(wav_filename, y_resampled, TARGET_SR)
                    saved_count += 1
            except Exception as e:
                print(f"  [Warning] Skipping sample {i} for {lang_full_name} due to error: {e}")

        print(f"  Successfully saved {saved_count} samples.")

    if not X:
        print("\n[Error] No features were extracted. Please check your internet connection or the dataset status.")
        return

    X_array = np.array(X)
    y_array = encoder.transform(y) 
    
    os.makedirs(FEATURE_SAVE_PATH, exist_ok=True)
    save_file_path = os.path.join(FEATURE_SAVE_PATH, FEATURE_FILE)
    
    np.savez_compressed(save_file_path, X=X_array, y=y_array)
    
    print("\n--- Feature Extraction Complete ---")
    print(f"Saved .wav files to: {os.path.abspath(PROCESSED_SAVE_PATH)}")
    print(f"Saved .npz features to: {os.path.abspath(FEATURE_SAVE_PATH)}")
    print(f"Data shape (samples, n_mfcc, frames): {X_array.shape}")
    print("\nLabel mapping:")
    for i, lang in enumerate(encoder.classes_):
        print(f"  {lang}: {i}")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()