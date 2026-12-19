import os
import numpy as np
import evaluate
from datasets import load_dataset, Audio
import torch
from transformers import (
    AutoFeatureExtractor, 
    AutoModelForAudioClassification, 
    TrainingArguments, 
    Trainer,
    EarlyStoppingCallback
)
import matplotlib.pyplot as plt

# --- Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

AUDIO_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "language_recognition")
MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "models", "wav2vec_language_model")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "language", "wav2vec")

MODEL_ID = "facebook/wav2vec2-base"
TARGET_SR = 16000
# ---------------------

def compute_metrics(eval_pred):
    accuracy = evaluate.load("accuracy")
    predictions = np.argmax(eval_pred.predictions, axis=1)
    return accuracy.compute(predictions=predictions, references=eval_pred.label_ids)

def preprocess_function(examples):
    audio_arrays = [x["array"] for x in examples["audio"]]
    inputs = feature_extractor(
        audio_arrays, 
        sampling_rate=feature_extractor.sampling_rate, 
        max_length=16000 * 5, 
        truncation=True
    )
    return inputs

def main():
    print("--- Starting Wav2Vec 2.0 Fine-Tuning ---")
    
    # 0. GPU Check and Device Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"CUDA device name: {torch.cuda.get_device_name(0)}")
        
    # 1. Load Dataset
    print(f"Loading audio files from: {AUDIO_DIR}")
    dataset = load_dataset("audiofolder", data_dir=AUDIO_DIR)
    
    dataset = dataset.cast_column("audio", Audio(sampling_rate=TARGET_SR))
    dataset = dataset["train"].train_test_split(test_size=0.2, seed=42)
    
    labels = dataset["train"].features["label"].names
    label2id, id2label = dict(), dict()
    for i, label in enumerate(labels):
        label2id[label] = str(i)
        id2label[str(i)] = label
    print(f"Labels found: {labels}")

    # 2. Prepare Feature Extractor
    global feature_extractor
    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)

    # 3. Process Data
    print("Preprocessing dataset...")
    encoded_dataset = dataset.map(preprocess_function, remove_columns="audio", batched=True)

    # 4. Load Model
    print("Loading pre-trained model with safetensors preference...")
    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_ID, 
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
        use_safetensors=True # <-- KEY CHANGE TO BYPASS TORCH VULNERABILITY CHECK
    )
    
    # Explicitly move model to the configured device (GPU if available)
    model.to(device) 

    # 5. Training Config
    training_args = TrainingArguments(
        output_dir=RESULTS_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=4, 
        gradient_accumulation_steps=4, 
        per_device_eval_batch_size=4,
        num_train_epochs=40, 
        warmup_ratio=0.1,
        logging_steps=10,
        load_best_model_at_end=True, 
        metric_for_best_model="accuracy",
        save_total_limit=2,
        fp16=torch.cuda.is_available(), 
    )

    # 6. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded_dataset["train"],
        eval_dataset=encoded_dataset["test"],
        tokenizer=feature_extractor,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

    # 7. Train
    print("Starting training... (This may take a while)")
    trainer.train()

    # 8. Save
    trainer.save_model(MODEL_SAVE_PATH)
    trainer.save_state()
    print(f"\nWav2Vec Model saved to {MODEL_SAVE_PATH}")
    
    # 9. Plot
    os.makedirs(RESULTS_DIR, exist_ok=True)
    val_acc = [log['eval_accuracy'] for log in trainer.state.log_history if 'eval_accuracy' in log]
    
    if val_acc:
        plt.figure(figsize=(10, 6))
        plt.plot(val_acc, label='Validation Accuracy', marker='o', linestyle='-')
        plt.title('Wav2Vec Validation Accuracy Over Epochs')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.grid(True)
        plt.legend()
        plt.savefig(os.path.join(RESULTS_DIR, "wav2vec_accuracy.png"))
        print(f"Plots saved to {RESULTS_DIR}")

if __name__ == "__main__":
    main()