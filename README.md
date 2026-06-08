# 🔍 Multimodal Scam Call Detection System

> Identifying robocall scam families using acoustic features and speech transcription intelligence.

**UW Tacoma · Machine Learning for IT Professionals · SP2026 · Geraldine**

---

## 📌 Overview

This project builds a multimodal AI system that classifies robocall audio recordings into one of **10 known scam families**. Unlike traditional spam detection systems that only output scam/not-scam, this system identifies *which type* of scam campaign a call belongs to — enabling targeted law enforcement and consumer protection responses.

The system combines two independent feature modalities:
- 🎵 **Audio branch** — 13 MFCC acoustic coefficients (pitch, tone, robotic voice patterns)
- 📝 **Language branch** — 300 TF-IDF features from Whisper speech-to-text transcriptions

These 313 features are fused and classified using **XGBoost**, achieving **0.95 F1 Macro** across 10 scam families.

---

## 🏆 Key Results

| Metric | Value |
|--------|-------|
| Best Model | XGBoost |
| F1 Macro | 0.950 |
| Test Accuracy | 97.46% |
| Scam Families | 10 |
| Audio Files | 1,379 |
| Feature Dimensions | 313 (13 MFCC + 300 TF-IDF) |

---

## 🗂️ Scam Families

| Family | Samples | Example Script |
|--------|---------|----------------|
| SSA / IRS / Government Scam | 564 | *"Your social security number has been suspended..."* |
| Amazon / Apple Purchase Scam | 371 | *"There is an order placed for Apple iPhone 11..."* |
| Other Robocall | 114 | Generic automated robocall scripts |
| Generic Robocall | 78 | *"Press one to speak to a representative..."* |
| Insurance / Benefits Scam | 65 | *"Final expense program covering burial costs..."* |
| Utility / Electric Scam | 60 | *"Your Ohio Edison Electric service will be disconnected..."* |
| Vehicle Warranty Scam | 50 | *"Your vehicle service contract is expiring..."* |
| Chinese Consulate / Delivery Scam | 39 | *"Important notice — please contact us..."* |
| Credit Card / Banking Scam | 35 | *"Fraudulent activity detected on your Visa card..."* |
| Student Loan Scam | 3 | *"Federal student loan forgiveness available..."* |

---

## 📁 Project Structure

```
Project/
├── notebooks/
│   ├── 01_datasetInspection.ipynb      # Dataset exploration
│   ├── 02_dataValidation.ipynb         # Data validation
│   ├── 03_dataCleaning.ipynb           # Cleaning pipeline
│   ├── 04_audioEDA.ipynb               # Audio EDA and visualization
│   ├── 05_audioPreprocessing.ipynb     # Normalize to 16kHz WAV
│   ├── 06_audioFeatureExtraction.ipynb # MFCC extraction (n=13)
│   ├── 07_transcriptionPipeline.ipynb  # Whisper speech-to-text
│   ├── 08_textPreprocessing.ipynb      # NLP cleaning + TF-IDF + labels
│   ├── 09_featureEngineering.ipynb     # Feature fusion + StandardScaler
│   ├── 10_unsupervisedLearning.ipynb   # KMeans, DBSCAN, PCA, word clouds
│   ├── 11_supervisedModeling.ipynb     # GridSearchCV, 5 models, evaluation
│   └── 12_finalInference.ipynb        # Inference pipeline test
│
├── app/
│   └── streamlit_app.py               # Web UI — live mic + file upload
│
├── src/
│   ├── __init__.py
│   └── predictor.py                   # Shared prediction logic
│
├── models/
│   ├── final_model.pkl                # Trained XGBoost classifier
│   ├── tfidf_vectorizer.pkl           # Fitted TF-IDF vectorizer
│   ├── scaler.pkl                     # Fitted StandardScaler
│   ├── label_encoder.pkl              # Class label encoder
│   └── best_model_name.txt            # Name of winning model
│
├── data/
│   ├── robocall-audio-dataset/        # Raw dataset (git submodule)
│   ├── preprocessed_audio/            # Normalized WAV files
│   ├── features/                      # MFCC features (audio_feats.csv)
│   ├── text/                          # Transcripts + cleaned text
│   ├── text_features/                 # TF-IDF matrix
│   └── final/                         # Merged dataset + scaled features
│
├── main.py                            # Entry point — launches Streamlit
├── test_microphone.py                 # Terminal mic test
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

---

## 🔄 Pipeline Architecture

```
Raw Audio (.wav)
      │
      ├── Branch 1: librosa
      │   └── MFCC (n=13) → 13 acoustic features
      │
      └── Branch 2: OpenAI Whisper
          └── Transcript → NLTK clean → TF-IDF → 300 language features
                                                          │
                                              numpy.hstack() FUSION
                                                          │
                                              313-dimensional vector
                                                          │
                                              StandardScaler (mean=0, std=1)
                                                          │
                                              XGBoost → Scam Family + Confidence
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install openai-whisper librosa soundfile sounddevice
pip install scikit-learn xgboost nltk joblib
pip install streamlit audio-recorder-streamlit
pip install matplotlib seaborn wordcloud
```

Also required: **FFmpeg** on your system PATH.
- Windows: Download from https://ffmpeg.org/download.html and add to PATH
- Mac: `brew install ffmpeg`
- Linux: `sudo apt install ffmpeg`

### Run the Notebooks

Run notebooks **in order** from 01 to 12. Each notebook saves its outputs for the next.

> ⚠️ **Notebook 07** (Whisper transcription) takes ~3.5 hours on CPU. Run it once and never re-run — transcripts are saved to `data/text/transcripts.csv`.

### Launch the Web App

```bash
# From the project root
set KMP_DUPLICATE_LIB_OK=TRUE   # Windows only
python main.py
```

Opens at `http://localhost:8501`

### Terminal Microphone Test

```bash
set KMP_DUPLICATE_LIB_OK=TRUE   # Windows only
python test_microphone.py
```

---

## 📊 Model Comparison

| Model | CV F1 | Test Accuracy | F1 Macro | F1 Weighted |
|-------|-------|---------------|----------|-------------|
| **XGBoost ★** | 0.862 | **97.46%** | **0.950** | 0.974 |
| SVM | 0.867 | 97.10% | 0.940 | 0.971 |
| Logistic Regression | 0.860 | 96.01% | 0.913 | 0.961 |
| Random Forest | 0.852 | 93.48% | 0.882 | 0.936 |
| Naive Bayes | 0.755 | 90.58% | 0.743 | 0.914 |

All models tuned with **GridSearchCV + 5-fold StratifiedKFold**, scored on **F1 Macro**.

---

## 🧠 Technical Details

### MFCC Parameters
```python
librosa.feature.mfcc(
    y      = signal,    # normalized audio waveform
    sr     = 16000,     # sample rate (16kHz standard)
    n_mfcc = 13         # 13 coefficients — speech recognition standard
)
# Output averaged across time: shape (13,)
```

### TF-IDF Parameters
```python
TfidfVectorizer(
    max_features = 300,    # top 300 words/phrases
    ngram_range  = (1, 2)  # unigrams + bigrams (e.g. "social security")
)
# IDF uses log internally: log(N / df(word))
```

### Class Imbalance Handling
- `class_weight='balanced'` on all models
- `StratifiedKFold` preserves class ratios in every fold
- `F1 Macro` as evaluation metric — treats all 10 classes equally

### Why No Train/Val/Test Split?
With 1,379 samples across 10 classes (some with only 3 samples), a three-way split leaves too few samples per class. **5-fold cross-validation** achieves the same goal more efficiently — every sample participates in both training and evaluation across the 5 folds.

---

## 📦 Dataset

**Robocall Audio from the FTC's Project Point of No Entry**
- **Authors**: Sathvik Prasad & Bradley Reaves, NC State University (2023)
- **GitHub**: https://github.com/wspr-ncsu/robocall-audio-dataset
- **Paper**: https://www.csc2.ncsu.edu/techreports/tech/2023/TR-2023-1.pdf
- **License**: Public domain (FTC enforcement recordings)
- **Size**: 1,432 recordings → 1,379 used after preprocessing
- **Format**: WAV, 16kHz, mono, PCM 16-bit

The dataset was collected from FTC cease-and-desist letters sent to gateway carriers routing illegal robocalls. Audio was captured via telephony honeypots and voicemails.

---

## ⚠️ Known Limitations

- **Student Loan Scam**: Only 3 samples — insufficient for reliable classification
- **Whisper speed**: ~9 seconds/file on CPU; GPU would reduce to <1 second
- **Keyword-based labels**: Not human-verified ground truth
- **No legitimate calls**: Dataset contains only scam calls — binary scam/legit detection not possible with this data
- **Custom stopwords**: Words like "get", "thank", "one" appear in TF-IDF features but carry no scam signal

---

## 🔮 Future Work

- [ ] GPU inference for real-time call interception
- [ ] Custom domain stopword list for cleaner TF-IDF features
- [ ] Human-verified ground truth labels
- [ ] Expand scam taxonomy with new FTC enforcement data
- [ ] Connect to live VoIP gateway APIs
- [ ] Data augmentation for minority classes

---

## 📚 References

1. Prasad, S., & Reaves, B. (2023). *Robocall Audio from the FTC's Project Point of No Entry* (TR-2023-1). NC State University.
2. Radford, A., et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*. OpenAI.
3. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD 2016.
4. Reaves, B., et al. (2016). *Sending Out an SMS: Characterizing the Adversarial Mobile Messaging Landscape*. USENIX Security.
5. McFee, B., et al. (2015). *librosa: Audio and Music Signal Analysis in Python*. SciPy 2015.

---

## 🪪 License

This project is submitted as coursework for Machine Learning for IT Professionals at the University of Washington Tacoma. The dataset is public domain per the original authors. Code is for academic use.
