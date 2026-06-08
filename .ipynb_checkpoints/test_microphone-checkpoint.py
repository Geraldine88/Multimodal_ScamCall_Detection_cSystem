# IMPORTS
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import sounddevice as sd
import soundfile as sf
import whisper
import librosa
import numpy as np
import joblib


import tempfile

#  SETTINGS 
SAMPLE_RATE = 16000    # whisper and librosa both expect 16k
DURATION    = 10       # seconds to record
CHANNELS    = 1        # mono

#  LOAD MODELS 
print("Loading models...")
scaler     = joblib.load('models/scaler.pkl')
vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
classifier = joblib.load('models/final_model.pkl')
le         = joblib.load('models/label_encoder.pkl')

with open('models/best_model_name.txt', 'r') as f:
    model_name = f.read().strip()

print(f"Classifier : {model_name}")
print("Loading Whisper (this takes 10-20 seconds)...")
whisper_model = whisper.load_model('tiny')
print("All models loaded.\n")

#  RECORD FROM MICROPHONE 
def record_audio():
    print(f"Recording for {DURATION} seconds — speak now...")
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype='float32'
    )
    sd.wait()
    print("Recording done.\n")
    return audio.flatten()

#  PREDICT 
def predict_from_array(audio_array):
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        sf.write(tmp.name, audio_array, SAMPLE_RATE)
        tmp_path = tmp.name

    try:
        # transcribe
        print("Transcribing...")
        result = whisper_model.transcribe(tmp_path)
        transcript = result['text']
        print(f"Transcript: {transcript}\n")

        # mfcc features
        signal     = librosa.util.normalize(audio_array)
        mfccs      = librosa.feature.mfcc(y=signal, sr=SAMPLE_RATE, n_mfcc=13)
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

        # print results
        print("=" * 55)
        print(f"  MODEL       : {model_name}")
        print(f"  SCAM FAMILY : {family_name}")
        print(f"  CONFIDENCE  : {confidence:.1%}")
        print(f"\n  All probabilities:")
        for name, prob in family_probs:
            bar = '█' * int(prob * 30)
            print(f"    {name:<40} {prob:.1%} {bar}")
        print("=" * 55)

    finally:
        os.unlink(tmp_path)

# MAIN LOOP 
if __name__ == '__main__':
    print("=" * 55)
    print("  SCAM CALL DETECTOR — Microphone Test")
    print("=" * 55)
    print(f"  Duration : {DURATION} seconds per recording")
    print("  Press Enter to record, 'q' to quit")
    print("=" * 55 + "\n")

    while True:
        user_input = input("Press Enter to record (or q to quit): ")

        if user_input.lower() == 'q':
            print("Exiting.")
            break

        try:
            audio = record_audio()
            predict_from_array(audio)
        except Exception as e:
            print(f"Error: {e}\n")

        print()