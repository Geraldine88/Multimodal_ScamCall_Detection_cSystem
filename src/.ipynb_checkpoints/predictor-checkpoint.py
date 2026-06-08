import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import whisper
import librosa
import numpy as np
import joblib
import tempfile
import soundfile as sf

#  LOAD ALL MODELS 

def load_models(models_dir='models'):
    scaler = joblib.load(f'{models_dir}/scaler.pkl')
    vectorizer = joblib.load(f'{models_dir}/tfidf_vectorizer.pkl')
    classifier = joblib.load(f'{models_dir}/final_model.pkl')
    le         = joblib.load(f'{models_dir}/label_encoder.pkl')

    with open(f'{models_dir}/best_model_name.txt', 'r') as f:
        model_name = f.read().strip()

    whisper_model = whisper.load_model('tiny')

    return scaler, vectorizer, classifier, le, model_name, whisper_model

#  PREDICT FROM AUDIO FILE PATH 
def predict_from_file(audio_path, scaler, vectorizer, classifier, le, whisper_model):

    #trancribe
    result = whisper_model.transcribe(audio_path)
    transcript = result['text']

    #mfcc features
    signal, sr = librosa.load(audio_path, sr=16000)
    signal     = librosa.util.normalize(signal)
    mfccs      = librosa.feature.mfcc(y=signal, sr=16000, n_mfcc=13)
    mfcc_means = np.mean(mfccs.T, axis=0)

     # tfidf features
    text_features = vectorizer.transform([transcript.lower()]).toarray()

    # combine + scale
    X        = np.hstack([mfcc_means.reshape(1, -1), text_features])
    X_scaled = scaler.transform(X)

    # predict
    family_num    = classifier.predict(X_scaled)[0]
    probabilities = classifier.predict_proba(X_scaled)[0]
    confidence    = probabilities.max()
    family_name   = le.inverse_transform([family_num])[0]

    # rank all families
    family_probs = sorted(
        zip(le.classes_, probabilities),
        key=lambda x: x[1],
        reverse=True
    )

    return transcript, family_name, confidence, family_probs

#  PREDICT FROM AUDIO ARRAY (microphone input) 
def predict_from_array(audio_array, scaler, vectorizer,
                       classifier, le, whisper_model, sample_rate=16000):
        # save array to temp wav file so whisper can read it
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        sf.write(tmp.name, audio_array, sample_rate)
        tmp_path = tmp.name

    try:
        return predict_from_file(
            tmp_path, scaler, vectorizer,
            classifier, le, whisper_model
        )
    finally:
        os.unlink(tmp_path)