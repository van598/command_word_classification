from tensorflow.keras.models import load_model
import sounddevice as sd
import librosa
import numpy as np

MODEL_PATH = "D:\\command_venv\\speech_command_model.keras"
SAMPLE_RATE = 16000
DURATION = 2
N_MELS = 64
COMMANDS = ["go", "no", "stop", "yes"]


# LOAD MODEL
model = load_model(MODEL_PATH)

# RECORD AUDIO
def record_audio():
    print("Speak now...")
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    return audio.flatten()

# PREPROCESS AUDIO
def preprocess(y):
    y = librosa.util.fix_length(y, size=2 * SAMPLE_RATE)

    y = y / (np.max(np.abs(y)) + 1e-6)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SAMPLE_RATE,
        n_fft=1024,
        hop_length=512,
        n_mels=64
    )

    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel[np.newaxis, ..., np.newaxis]


    # Log scale
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # Shape: (1, n_mels, time, 1)
    log_mel = log_mel[np.newaxis, ..., np.newaxis]

    return log_mel

# RUN PREDICTION
audio = record_audio()
features = preprocess(audio)

prediction = model.predict(features)
predicted_index = np.argmax(prediction)
confidence = prediction[0][predicted_index]

print("Predicted Command:", COMMANDS[predicted_index])
print("Confidence:", round(float(confidence), 3))
