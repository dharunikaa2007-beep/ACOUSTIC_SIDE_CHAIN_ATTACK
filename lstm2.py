import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout, BatchNormalization
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import seaborn as sns

np.random.seed(42)
tf.random.set_seed(42)

def extract_2d_spectrogram_patches(file_path, label_value, target_shape=(64, 64)):
    signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)
    distance = int(0.3 * sampling_rate)
    peaks, _ = find_peaks(signal, height=0.1, distance=distance)
    print(f"File: {file_path} | Detected {len(peaks)} transient peaks.")
    
    patches = []
    labels = []
    window_samples = int(0.040 * sampling_rate) 
    
    for peak in peaks:
        start = max(0, peak - window_samples // 2)
        end = min(len(signal), peak + window_samples // 2)
        segment = signal[start:end]
        
        if len(segment) < window_samples:
            segment = np.pad(segment, (0, window_samples - len(segment)), 'constant')
            
        # Fixed single occurrence of n_fft here
        mel_spec = librosa.feature.melspectrogram(
            y=segment, sr=sampling_rate, n_mels=target_shape[0], n_fft=256, hop_length=4
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        if mel_spec_db.shape[1] > target_shape[1]:
            mel_spec_db = mel_spec_db[:, :target_shape[1]]
        elif mel_spec_db.shape[1] < target_shape[1]:
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, target_shape[1] - mel_spec_db.shape[1])), 'edge')
            
        patches.append(mel_spec_db)
        labels.append(label_value)
        
    return patches, labels

print("Extracting 2-Letter Feature Matrices for LSTM...")
train_files = ['./raw_audio/a30.wav', './raw_audio/l30.wav']
test_files = ['./test_audio/a-test-data-20-count wav.wav', './test_audio/l-test-data-20-count wav.wav']

class_labels = ['a', 'l']
num_classes = len(class_labels)

all_patches = []
all_labels = []

for i, path in enumerate(train_files):
    p, l = extract_2d_spectrogram_patches(path, label_value=i)
    all_patches.extend(p)
    all_labels.extend(l)

for i, path in enumerate(test_files):
    p, l = extract_2d_spectrogram_patches(path, label_value=i)
    all_patches.extend(p)
    all_labels.extend(l)

X_master = np.array(all_patches)
y_master = np.array(all_labels)

X_train, X_test, y_train, y_test = train_test_split(X_master, y_master, test_size=0.3, random_state=42)

# Normalization
X_train = (X_train - np.min(X_train)) / (np.max(X_train) - np.min(X_train) + 1e-9)
X_test = (X_test - np.min(X_test)) / (np.max(X_test) - np.min(X_test) + 1e-9)

# Notice: NO np.expand_dims here! Output shape stays [Batch, 64, 64]
print("\nVerified Dimensions for Sequential Processing:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# =========================================================================
# 🏗️ Sequential LSTM Architecture
# =========================================================================
model = Sequential([
    # Expects 3D format natively: [Batch, Time_steps=64, Features=64]
    LSTM(64, return_sequences=False, input_shape=(64, 64)),
    BatchNormalization(),
    Dropout(0.4),
    
    Dense(32, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("\n--- Training Keras LSTM (a/l classification) ---")
history = model.fit(X_train, y_train, validation_split=0.1, epochs=35, batch_size=4, verbose=1)

# Evaluation
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n📊 Keras LSTM 2-Class Accuracy: {accuracy * 100:.2f}%")

y_pred = np.argmax(model.predict(X_test), axis=1)
conf_matrix = confusion_matrix(y_test, y_pred)

# Matrix Visualization
plt.figure(figsize=(5, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Oranges', xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel('Predicted Class')
plt.ylabel('True Class')
plt.title('Keras LSTM Matrix (a vs l)')
plt.tight_layout()
plt.show()