# Multimodal Emotion Recognition

**GitHub Repository**: [https://github.com/sreevarshachillarige/multimodal-emotion-recognition](https://github.com/sreevarshachillarige/multimodal-emotion-recognition)

Classify 8 human emotions from the RAVDESS dataset using an Audio CNN + Text RNN, with Early and Late Fusion strategies.

## Dataset

Download the **RAVDESS Emotional Speech Audio** dataset from Kaggle:
[https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio)

Extract it so that the structure looks like:
```
data/ravdess/
  Actor_01/
  Actor_02/
  ...
  Actor_24/
```

Then update `DATA_DIR` at the top of the notebook.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook multimodal_emotion_recognition.ipynb
```

## Project Structure

```
multimodal-emotion-recognition/
├── multimodal_emotion_recognition.ipynb   # Main notebook (all phases)
├── REPORT.md                              # Technical report with architecture diagrams
├── README.md
└── requirements.txt
```

## Phases

| Phase | Contents |
|---|---|
| Phase 1A | Audio loading, silence trimming, pre-emphasis, Mel-spectrogram extraction |
| Phase 1B | Text tokenisation and padding (Whisper optional) |
| Phase 1C | Audio CNN training + Text RNN (BiLSTM) training |
| Phase 2A | Early Fusion — bottleneck concatenation + joint FC head |
| Phase 2B | Late Fusion — averaging, weighted averaging, max-confidence rule |
| Phase 3  | Results table + confusion matrices |
| Bonus    | Data augmentation (noise/pitch/speed) + DistilBERT text branch |

## Emotions

`neutral · calm · happy · sad · angry · fearful · disgust · surprised`
