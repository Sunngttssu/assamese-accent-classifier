# Accent Recognition on Low-Resource Indian Language (Assamese) Using Deep Learning Models

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c)
![HuggingFace](https://img.shields.io/badge/Hugging%20Face-Wav2Vec2%20%7C%20XLSR--300M-yellow)
![Dataset](https://img.shields.io/badge/Dataset-Google%20FLEURS%20(Assamese)-green)
![SDG 4](https://img.shields.io/badge/UN%20SDG-4%20Quality%20Education-c5192d)

An end-to-end speech processing and deep learning framework for automatically classifying **Upper Assamese** and **Lower Assamese** accents from raw speech recordings.

Because no publicly available accent-labelled corpus currently exists for Assamese—even within large multilingual datasets such as Google FLEURS—this project introduces a **two-stage unsupervised accent labelling pipeline** to generate reliable accent pseudo-labels from scratch, followed by a systematic comparative evaluation of classical, self-supervised transformer, and hybrid prosodic deep learning models.

> **SDG Alignment:** This work aligns with **UN Sustainable Development Goal 4 (Quality Education)** by advancing inclusive, accent-aware speech technologies for underrepresented regional Indian languages.

---

## Table of Contents

- [Problem Statement & Research Gaps](#problem-statement--research-gaps)
- [Objectives](#objectives)
- [Literature Context](#literature-context)
- [System Pipeline & Methodology](#system-pipeline--methodology)
- [Model Architectures](#model-architectures)
- [Results & Performance Analysis](#results--performance-analysis)
- [Repository Structure & External Assets](#repository-structure--external-assets)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)
- [Limitations & Future Scope](#limitations--future-scope)
- [Project Timeline](#project-timeline)
- [References](#references)
- [Authors & Acknowledgments](#authors--acknowledgments)

---

## Problem Statement & Research Gaps

Assamese is a major Indo-Aryan language spoken across Northeast India with pronounced regional variations in **phonemic articulation, pitch contours, intonation patterns, energy distribution, and speech rhythm** between Upper Assam and Lower Assam. Building automated accent classification for Assamese addresses three core research gaps:

1. **Lack of Labelled Benchmark Datasets:** Widely used corpora such as Google FLEURS provide clean Assamese speech but do not include accent-level annotations, making direct supervised training infeasible.
2. **Limited Evaluation of Self-Supervised Transformers on Assamese:** Models such as Wav2Vec2-Base and XLSR-300M excel on high-resource global languages, yet remain largely unexplored for Assamese accent recognition.
3. **Lack of Unified Multimodal Fusion:** Prior Assamese dialect studies relied primarily on traditional machine learning (SVM, KNN, Random Forest), vowel-only acoustic features, or standalone CNNs/LSTMs, without combining contextual transformer embeddings, bidirectional temporal modeling, and explicit prosodic cues.

---

## Objectives

- **Automatic Dataset Construction:** Separate unlabelled Assamese speech into Upper and Lower Assamese accent categories using unsupervised clustering.
- **Multi-Architecture Benchmarking:** Design, train, and compare three architectures:
  1. Classical **MFCC + BiLSTM** baseline
  2. Fine-tuned **Wav2Vec2-Base** transformer
  3. **Hybrid XLSR-300M (Wav2Vec2-Large XLSR) + BiLSTM** with prosodic feature fusion
- **Prosodic Integration:** Incorporate RMS energy, Zero-Crossing Rate (ZCR), mean fundamental frequency (F0), and utterance duration to improve discrimination of subtle regional differences.
- **Generalization & Unified Inference:** Validate performance on unseen external speakers and integrate all models into a single `.wav` inference pipeline.

---

## Literature Context

| Study | Approach & Features | Reported Result | Relevance to This Project |
| :--- | :--- | :---: | :--- |
| **Jassim & Abdulmohsin (2025)** | Fine-tuned Wav2Vec2 Transformer on raw audio | 99.74% (Global languages) | Validates Wav2Vec2 as SOTA benchmark; highlights lack of low-resource Assamese benchmarks |
| **Das & Bhattacharjee (2024)** | Formants + prosodic features (duration, pitch) on Assamese vowels | 77.0% | Confirms prosody as a key differentiator between Upper and Lower Assamese |
| **Das & Sarmah (2024)** | CNN on MFCC spectrograms (up to 4-second segments) | 90.82% | Validates spectral representations for Assamese without self-supervised pretraining |
| **Nath & Deka (2025)** | SVM/KNN/RF vs. CNN-LSTM using MFCC, pitch, duration, ZCR | ~88.6% (CNN-LSTM) | Supports recurrent temporal-prosodic modeling (BiLSTM + RMS/ZCR/F0/Duration) |

---

## System Pipeline & Methodology

### 1. Data Source & Audio Standardization
- **Source:** Native Assamese speech recordings from the **Google FLEURS** dataset.
- **Standardization:** Every recording is resampled to **16 kHz**, converted to **mono**, trimmed to remove leading/trailing silence, and filtered to remove corrupted or excessively short clips.

### 2. Two-Stage Unsupervised Accent Label Generation
1. **Acoustic & Prosodic Feature Clustering:** Extracts normalized MFCC statistics, RMS energy, Zero-Crossing Rate (ZCR), mean fundamental frequency (F0), and utterance duration, applies **PCA** for dimensionality reduction, and clusters utterances with **K-Means** into Upper and Lower Assamese groups.
2. **Transformer Embedding Refinement:** Extracts contextual embeddings from a pretrained **Wav2Vec2** model, applies mean pooling, reduces dimensionality, and re-clusters to sharpen accent boundaries and correct initial misgroupings.
- **Validation Metrics:** Cluster quality and separation are verified using the **Silhouette Score** and **Davies-Bouldin Index**.

### 3. Data Augmentation
Controlled audio augmentations are applied during training to improve generalization while preserving regional accent identity:
- Low-level background noise injection
- Small gain variations
- Subtle pitch shifts
- Short-duration time masking

### 4. Training & Optimization
- **Mixed-Precision Training** and **Gradient Accumulation** for efficient transformer fine-tuning under GPU constraints
- **Cosine Learning-Rate Scheduling**, **Early Stopping**, and **Class Balancing** for stable convergence

### 5. Unified Inference Pipeline
Accepts any external `.wav` file, performs automated 16 kHz preprocessing, runs all three trained models sequentially, and outputs class probabilities alongside final accent predictions.

---

## Model Architectures

### 1. MFCC-Driven BiLSTM (Baseline)
Extracts 40 MFCC coefficients along with first-order (Delta) and second-order (Delta-Delta) derivatives to create a **120-dimensional frame-level feature vector**.

```text
Raw Audio (.wav) -> Resample (16 kHz) -> 40 MFCCs + Delta + Delta-Delta (120-dim)
  -> Padding / Truncation -> BiLSTM Layers -> Last Time-Step Output
  -> Fully Connected Layer -> Softmax -> Upper / Lower Assamese
```

### 2. Fine-Tuned Wav2Vec2-Base
Learns phonetic and contextual representations directly from raw speech waveforms. Lower transformer layers remain frozen while upper layers are selectively fine-tuned on Assamese speech.

```text
Raw Audio (.wav) -> Resample (16 kHz) -> Wav2Vec2 CNN Feature Extractor
  -> Transformer Encoder Layers (Selective Fine-Tuning) -> Mean Pooling
  -> Fully Connected Layers + Dropout -> Softmax -> Upper / Lower Assamese
```

### 3. Hybrid XLSR-300M (Wav2Vec2-Large XLSR) + BiLSTM with Prosodic Fusion
Combines multilingual self-supervised contextual embeddings and sequential BiLSTM modeling with explicit prosodic cues in a dual-path architecture.

```text
                       +-> XLSR-300M Encoder -> BiLSTM -> Mean Pooling --+
Raw Audio -> 16 kHz ---+                                                 +-> Concat -> FC Classifier -> Softmax
                       +-> Prosodic Extractor (RMS, ZCR, Mean F0, Dur.) -+
```

---

## Results & Performance Analysis

### 1. Overall Validation Accuracy

| Model | Feature Representation | Validation Accuracy | Val Support |
| :--- | :--- | :---: | :---: |
| **MFCC + BiLSTM** | 120-dim MFCC + Delta + Delta-Delta | 96.02% | 427 |
| **Wav2Vec2-Base** | Raw Waveform (Self-Supervised) | **97.89%** | 426 |
| **XLSR-300M + BiLSTM (Hybrid)** | Raw Waveform + Prosodic Fusion (RMS, ZCR, F0, Duration) | 97.42% | 426 |

> **Summary:** **Wav2Vec2-Base** achieved the highest numerical validation accuracy (**97.89%**) with fast convergence (~10 epochs), while **XLSR-300M + BiLSTM with Prosodic Fusion** achieved the most stable loss convergence and strongest real-world generalization (**5/5** unseen external speakers classified correctly).

### 2. Classification Reports & Confusion Matrices

#### MFCC + BiLSTM (Validation Accuracy: 96.02%)
*Confusion Matrix: Upper -> 197 correct, 13 misclassified as Lower | Lower -> 213 correct, 4 misclassified as Upper*

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Upper Assamese** | 0.98 | 0.94 | 0.96 | 210 |
| **Lower Assamese** | 0.94 | 0.98 | 0.96 | 217 |
| **Macro Avg** | 0.96 | 0.96 | 0.96 | 427 |
| **Weighted Avg** | 0.96 | 0.96 | 0.96 | 427 |

#### Wav2Vec2-Base (Validation Accuracy: 97.89%)
*Confusion Matrix: Upper -> 190 correct, 5 misclassified as Lower | Lower -> 227 correct, 4 misclassified as Upper*

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Upper Assamese** | 0.98 | 0.97 | 0.98 | 195 |
| **Lower Assamese** | 0.98 | 0.98 | 0.98 | 231 |
| **Macro Avg** | 0.98 | 0.98 | 0.98 | 426 |
| **Weighted Avg** | 0.98 | 0.98 | 0.98 | 426 |

#### XLSR-300M + BiLSTM with Prosodic Fusion (Validation Accuracy: 97.42%)
*Confusion Matrix: Upper -> 187 correct, 8 misclassified as Lower | Lower -> 228 correct, 3 misclassified as Upper*

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Upper Assamese** | 0.98 | 0.96 | 0.97 | 195 |
| **Lower Assamese** | 0.97 | 0.99 | 0.98 | 231 |
| **Macro Avg** | 0.98 | 0.97 | 0.97 | 426 |
| **Weighted Avg** | 0.97 | 0.97 | 0.97 | 426 |

### 3. Generalization on Unseen External Speakers
Evaluated via the unified inference pipeline on 5 external speakers not included in training or validation:

| Speaker | True Accent | XLSR-BiLSTM (Upper / Lower) | XLSR-BiLSTM Pred. | Wav2Vec2-Base (Upper / Lower) | Wav2Vec2-Base Pred. | MFCC-BiLSTM (Upper / Lower) | MFCC-BiLSTM Pred. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Speaker 1** | Upper | 0.9961 / 0.0039 | **Upper** | 0.9235 / 0.0765 | **Upper** | 0.0248 / 0.9752 | Lower |
| **Speaker 2** | Lower | 0.0021 / 0.9979 | **Lower** | 0.3245 / 0.6755 | **Lower** | 0.2747 / 0.7253 | **Lower** |
| **Speaker 3** | Upper | 0.9995 / 0.0005 | **Upper** | 0.9254 / 0.0746 | **Upper** | 0.9685 / 0.0315 | **Upper** |
| **Speaker 4** | Upper | 0.9995 / 0.0005 | **Upper** | 0.9254 / 0.0746 | **Upper** | 0.9440 / 0.0560 | **Upper** |
| **Speaker 5** | Lower | 0.0021 / 0.9979 | **Lower** | 0.3245 / 0.6755 | Upper | 0.9685 / 0.0315 | Upper |

- **XLSR-300M + BiLSTM** correctly classified all **5/5** unseen speakers with >99.6% confidence.
- Self-supervised transformer architectures generalized significantly better than the classical MFCC-BiLSTM model under unseen voices and varying recording environments.

---

## Repository Structure & External Assets

```text
assamese_accent_recognition/
├── scripts/               # Preprocessing, clustering, training, evaluation & unified inference scripts
├── test_audio/            # Sample .wav clips (~5.8 MB) for testing inference
├── requirements.txt       # Python dependencies
├── .gitignore             # Excludes heavy datasets, model weights, logs & .rar archives
└── README.md              # Project documentation
```

### External Downloads (Excluded from GitHub due to Size Limits)
The full unpacked project archive is ~56.6 GB. Download the heavy directories below and place them in the repository root before training or inference:

| Directory | Unpacked Size | Description | Link |
| :--- | :---: | :--- | :--- |
| `data/` | ~42.7 GB | Preprocessed Google FLEURS Assamese audio & clustering metadata | [Download Dataset](https://your-dataset-link-here) *(Source: [Google FLEURS](https://huggingface.co/datasets/google/fleurs))* |
| `models/` | ~4.66 GB | Trained weights for MFCC-BiLSTM, Wav2Vec2-Base & XLSR-300M + BiLSTM | [Download Model Weights](https://your-models-link-here) |
| `results/` | ~2.27 GB | Full training logs, metrics, and evaluation plots | [Download Results](https://your-results-link-here) |

---

## Getting Started

### Prerequisites
- **Python 3.8+**
- **CUDA-enabled GPU** (recommended for fine-tuning Wav2Vec2-Base and XLSR-300M)

### Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Download `data/` and `models/` from the external links above and place them in the project root directory.

### Running Inference
Run the unified inference script on any `.wav` clip inside `test_audio/`:
```bash
python scripts/<inference_script>.py --audio test_audio/<sample_file>.wav
```

---

## Tech Stack

- **Language:** Python
- **Deep Learning:** PyTorch, Hugging Face Transformers (`Wav2Vec2`, `XLSR-300M`)
- **Audio Processing:** Librosa
- **Clustering & Evaluation:** Scikit-learn (PCA, K-Means, Silhouette Score, Davies-Bouldin Index, Confusion Matrix, Classification Report)
- **Hardware Acceleration:** CUDA

---

## Limitations & Future Scope

### Limitations
- **Pseudo-Label Boundaries:** Accent labels were derived via unsupervised clustering rather than manual linguistic annotation, which may introduce minor boundary inaccuracies.
- **Speaker & Recording Variability:** Differences in microphone quality, background noise, and speaking style affect feature consistency, particularly for MFCC-BiLSTM.
- **Compute Requirements:** Fine-tuning large transformer models requires significant GPU resources, constraining exhaustive hyperparameter search.
- **External Test Size:** External testing was conducted on 5 unseen speakers, representing a limited sample of Assam's regional diversity.
- **Natural Accent Overlap:** Upper and Lower Assamese accents naturally blend in informal speech.

### Future Scope
- **Expanded Ground-Truth Dataset:** Collect manually verified Assamese recordings across more speakers and districts.
- **Multi-Class Dialect Granularity:** Extend classification to include **Central Assamese** and finer regional sub-dialects.
- **Real-Time Inference:** Optimize and quantize the inference pipeline for low-latency deployment.
- **Cross-Lingual Transfer Learning:** Adapt this framework to other low-resource Indian languages using multilingual pretrained models.

---

## Project Timeline

Executed as **Research-Based Major Project (Phase-I)** from **August 2025 to December 2025**:
- **August – September 2025:** Problem Definition & Literature Survey
- **September – November 2025:** Pipeline Design, Unsupervised Labelling & Implementation
- **October – December 2025:** Training, Validation, Unseen-Speaker Testing & Final Report

---

## References

1. Jassim, S., & Abdulmohsin, H. A. (2025). *Accent classification using machine learning techniques: A review.* International Journal of Computer Information Systems, 421–425. https://doi.org/10.70917/ijcisim-2025-0028
2. Das, H. C., & Bhattacharjee, U. (2024). *Assamese dialect identification using static and dynamic features from vowel.* Journal of Advances in Information Technology, 15(2), 306–321. https://doi.org/10.12720/jait.15.2.306-321
3. Das, H. C., & Sarmah, K. (2024). *Assamese dialect identification system using deep learning.* African Journal of Biomedical Research, 27(3S), 5860–5873. https://doi.org/10.53555/AJBR.v27i3S.3441
4. Nath, P. K., & Deka, N. S. (2025). *Speech Feature-based Machine Learning and Deep Learning Approach for Assamese Dialect Identification.* IEEE Conference Publication. https://doi.org/10.1109/GCON65540
5. Baevski, A., Zhou, H., Mohamed, A., & Auli, M. (2020). *wav2vec 2.0: A framework for self-supervised learning of speech representations.* Advances in Neural Information Processing Systems (NeurIPS), 33, 12449–12460.
6. Conneau, A., et al. (2020). *Large-scale self-supervised pre-training for speech recognition.* Interspeech, 3197–3201.
7. McFee, B., et al. (2015). *librosa: Audio and music signal analysis in python.* Proceedings of the 14th Python in Science Conference, 18–25.

---

## Authors & Acknowledgments

**Submitted by (B.Tech in Artificial Intelligence and Data Science, 2026):**
- **V. K. Shivaang Simha** (Reg. No. `202200260`)
- **Apratim Gautam** (Reg. No. `202200136`)

**Project Guidance & Departmental Support:**
- **Project Guide:** Mr. Gaurav Sarma, Assistant Professor-II, Department of AI & DS, SMIT
- **HOD & Professor:** Dr. Om Prakash Singh, Department of AI & DS, SMIT
- **Major Project Coordinator:** Dr. Swarup Sarkar, Department of AI & DS, SMIT

*Department of Artificial Intelligence and Data Science, Sikkim Manipal Institute of Technology (SMIT), Majitar, Sikkim – 737136.*  
*Report No.: `AI&DS/Research Based Project/Phase(I) Internal/B.Tech (AI&DS)/2025` (December 2025).*
