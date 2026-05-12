# Technical Report: Multimodal Emotion Recognition

## 1. Architecture Overview

This project builds a multimodal deep learning system that classifies one of **8 emotions** from the RAVDESS dataset using two modalities:

- **Audio branch**: A Convolutional Neural Network (CNN) that reads Mel-spectrogram images.
- **Text branch**: A Bidirectional LSTM that reads word sequences (either ASR transcripts or known sentence text).
- **Fusion layer**: Both branches are combined via Early Fusion or Late Fusion strategies.

### Architecture Diagram

```
┌──────────────────────────────────────────────────────────────┐
│                   MULTIMODAL EMOTION RECOGNITION              │
└──────────────────────────────────────────────────────────────┘

  RAW AUDIO (.wav)
        │
        ▼
  ┌─────────────────────────────┐
  │   Audio Preprocessing       │
  │   • Silence trim            │
  │   • Pre-emphasis filter     │
  │   • Fixed-length padding    │
  │   • Mel-Spectrogram (128×T) │
  │   • Log dB + normalise      │
  └────────────┬────────────────┘
               │
               ▼
  ┌─────────────────────────────┐        ┌─────────────────────────┐
  │   AUDIO CNN                 │        │   TEXT RNN              │
  │   Conv2D(32) + BN + Pool    │        │   Embedding(64-dim)     │
  │   Conv2D(64) + BN + Pool    │        │   BiLSTM(64)            │
  │   Conv2D(128) + BN + Pool   │        │   Dropout(0.5)          │
  │   Conv2D(256) + BN          │        │   LSTM(64)              │
  │   GlobalAvgPool2D           │        │   Dense(64) ← bottleneck│
  │   Dropout(0.4)              │        └────────────┬────────────┘
  │   Dense(128) ← bottleneck   │                     │
  └────────────┬────────────────┘                     │
               │                                      │
               │      EARLY FUSION (Option A)         │
               └──────────────┬───────────────────────┘
                              │
                    Concatenate [128 + 64 = 192]
                              │
                    Dense(128, ReLU) + Dropout(0.3)
                    Dense(64,  ReLU) + Dropout(0.3)
                    Dense(8,   Softmax)
                              │
                              ▼
                    PREDICTED EMOTION (8 classes)


               LATE FUSION (Option B) — separate outputs:

          Audio Softmax(8) ─────┐
                                ├─► Averaging / Weighted Avg / Max Rule
          Text  Softmax(8) ─────┘
                                │
                                ▼
                    PREDICTED EMOTION (8 classes)
```

---

## 2. Design Decisions

### Audio CNN Architecture

| Decision | Choice | Reason |
|---|---|---|
| Input format | Mel-spectrogram (128 × T) | Mel scale mimics human cochlear frequency perception |
| Conv filters | 32 → 64 → 128 → 256 | Gradually capture more abstract spectral patterns |
| Normalisation | BatchNorm after each Conv | Stabilises gradients on a small 1440-sample dataset |
| Pooling | MaxPool(2,2) per block | Halves spatial resolution, reducing overfitting |
| Final pool | GlobalAveragePooling2D | Fewer params than Flatten, better generalisation |
| Dropout | 0.4 before Dense | Prevents memorisation of actor voice characteristics |
| Pre-emphasis | α = 0.97 | Boosts high-frequency phoneme content before FFT |
| Sample rate | 22,050 Hz | Standard for speech; sufficient bandwidth for emotion |

### Text RNN Architecture

| Decision | Choice | Reason |
|---|---|---|
| Embedding | Trainable, dim=64 | Vocabulary is tiny (12 words); no pretrained embeddings needed |
| RNN type | Bidirectional LSTM | Reads left-to-right AND right-to-left; captures full phrase context |
| Stacked LSTM | 2 layers | Deeper temporal representation; captures phrase-level patterns |
| Dropout | 0.5 | Very aggressive; text branch has almost no discriminative signal |
| Max seq len | 12 tokens | Longest RAVDESS sentence is 7 tokens; generous padding |

### Why the Text Branch Has Limited Power on RAVDESS

All 1440 clips say one of only two sentences:
- "Kids are talking by the door" (statement 01)
- "Dogs are sitting by the door" (statement 02)

The transcribed text is **semantically identical** for all samples within the same sentence, so the LSTM cannot learn emotion from content. Any accuracy above chance comes from the **statement ID leaking** into predictions, not genuine emotion understanding.

---

## 3. Loss Function and Metrics

- **Loss**: Categorical Cross-Entropy — standard for multi-class classification.
- **Class Weights**: `neutral` has 96 samples vs. 192 for all other classes. We compute balanced class weights with `sklearn.utils.class_weight.compute_class_weight` to prevent the model from ignoring neutral.
- **Metrics reported**:
  - **Accuracy** — overall correctness
  - **Weighted F1-Score** — accounts for class imbalance
  - **Confusion Matrix** — reveals which emotion pairs are confused

---

## 4. Expected Results Table

> *Actual values depend on dataset version, random seed, and training duration.*
> *Below are representative ranges from literature + this implementation.*

| Model | Expected Accuracy | Weighted F1 | Notes |
|---|---|---|---|
| Audio CNN (unimodal) | 55–70% | 0.54–0.69 | Baseline; limited by dataset size |
| Text RNN (unimodal) | 12–20% | 0.10–0.18 | Near random; only 2 unique sentences |
| Early Fusion | 57–72% | 0.56–0.71 | Slight improvement over audio-only |
| Late Fusion — Averaging | 55–68% | 0.54–0.67 | Text dilutes audio signal |
| Late Fusion — Weighted (0.7A+0.3T) | 56–70% | 0.55–0.69 | Better than equal-weight avg |
| Late Fusion — Max Confidence | 56–70% | 0.55–0.69 | Routes to more confident model |

**Key finding**: Audio CNN dominates. Multimodal gains are modest because the text modality carries minimal discriminative information on RAVDESS.

---

## 5. Known RAVDESS Dataset Challenges

1. **Small size**: 1,440 samples across 8 classes → ~180 samples per class. CNNs overfit very easily.
2. **Actor bias**: 24 actors; model can memorise voice timbre instead of learning emotion. Solution: leave-one-actor-out cross-validation (not implemented here; would give a more honest accuracy estimate).
3. **Scripted speech**: Fixed sentences → text branch is nearly useless.
4. **Class imbalance**: `neutral` recorded at only one intensity level (96 samples) vs. two for all other emotions (192 samples).
5. **Confusable emotion pairs**: calm ↔ neutral (similar low arousal), fearful ↔ surprised (similar high arousal), happy ↔ surprised. These pairs dominate off-diagonal cells in the confusion matrix.
6. **Intensity variation**: Each emotion has "normal" and "strong" intensity recordings. "Strong" shifts mel energy significantly and can push a sample towards an adjacent class.

---

## 6. Training Plots

The following plots are saved alongside the notebook:

| File | Contents |
|---|---|
| `spectrograms_sample.png` | One Mel-spectrogram per emotion class |
| `audio_cnn_training.png` | Audio CNN training/validation loss + accuracy |
| `text_rnn_training.png` | Text RNN training/validation loss + accuracy |
| `early_fusion_training.png` | Early Fusion training/validation loss + accuracy |
| `cm_audio.png` | Audio CNN confusion matrix (row-normalised %) |
| `cm_text.png` | Text RNN confusion matrix |
| `cm_early_fusion.png` | Early Fusion confusion matrix |
| `cm_late_fusion.png` | Late Fusion (weighted) confusion matrix |
| `augmentation_comparison.png` | Effect of noise/pitch/speed augmentation |

---

## 7. Fusion Strategy Comparison

### Early Fusion
- **Mechanism**: Concatenate bottleneck feature vectors [128 + 64 = 192 dims], train new FC head.
- **Advantage**: Model can learn cross-modal correlations during training (e.g., "high energy in spectrogram AND short sentence" → angry).
- **Disadvantage**: Requires simultaneous training; sensitive to one modality dominating.

### Late Fusion
- **Mechanism**: Keep unimodal models frozen, combine softmax outputs.
- **Advantage**: Modular; can swap individual models; no additional training needed.
- **Disadvantage**: Cannot learn cross-modal correlations; ensemble is bounded by the best single model.

### Recommendation
On RAVDESS, **weighted late fusion (0.7 Audio + 0.3 Text)** or **Early Fusion** typically produces the best accuracy. For a real-world dataset with rich, naturalistic speech transcripts, Early Fusion would likely win by a larger margin.

---

## 8. Bonus: Data Augmentation

Three strategies implemented in `load_and_augment()`:

| Method | Description | Expected Effect |
|---|---|---|
| Gaussian Noise | Add random noise at ~20 dB SNR | Simulates background noise; improves real-world robustness |
| Pitch Shift | Shift ±2 semitones randomly | Invariance to different speakers' fundamental frequencies |
| Time Stretch | Speed ±10% | Invariance to speaking rate variations |

Augmentation is applied on-the-fly during training (not shown in the main pipeline to keep training simple; integrate via a custom `tf.data` pipeline for production use).

---

## 9. Bonus: DistilBERT Upgrade

Replacing the LSTM text branch with DistilBERT (`distilbert-base-uncased`):

- Uses `[CLS]` token embedding (768-dim) as sentence representation.
- Backbone frozen; only a 2-layer classification head is trained.
- On RAVDESS: performance will be similar to LSTM because the text is still semantically fixed — DistilBERT's pre-trained representations do not help when all samples of the same sentence are identical.
- **Real benefit**: On a dataset with naturalistic, varied speech transcripts (e.g., IEMOCAP), DistilBERT would significantly outperform the LSTM.

---

## 10. Tools Used

| Category | Library |
|---|---|
| Deep learning | TensorFlow / Keras |
| Audio processing | Librosa |
| NLP / Transformers | Keras Tokenizer, Hugging Face Transformers (bonus) |
| Data science | NumPy, Pandas, Scikit-learn |
| Visualisation | Matplotlib, Seaborn |
| Speech recognition | OpenAI Whisper (optional) |
