import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, MaxPooling2D, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Fix random seeds for reproducible Keras weights
np.random.seed(42)
tf.random.set_seed(42)


def extract_2d_spectrogram_patches(file_path, label_value, target_shape=(64, 64)):
    """
    Loads an audio file, detects transient peaks, and slices out a 2D 
    Mel-Spectrogram image patch around each click window.
    """
    signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)
    
    # Peak detection settings adjusted for your laptop files
    distance = int(0.3 * sampling_rate)
    peaks, _ = find_peaks(signal, height=0.1, distance=distance)
    print(f"File: {file_path} | Detected {len(peaks)} transient peaks.")
    
    patches = []
    labels = []
    
    # 40ms window around each click to build a dense time-frequency grid
    window_samples = int(0.040 * sampling_rate) 
    
    for peak in peaks:
        start = max(0, peak - window_samples // 2)
        end = min(len(signal), peak + window_samples // 2)
        segment = signal[start:end]
        
        if len(segment) < window_samples:
            segment = np.pad(segment, (0, window_samples - len(segment)), 'constant')
            
        # Generate a 2D Mel-Spectrogram out of the audio segment
        mel_spec = librosa.feature.melspectrogram(
            y=segment, sr=sampling_rate, n_mels=target_shape[0], n_fft=256, hop_length=4
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Keep features fixed to a uniform target dimension grid
        if mel_spec_db.shape[1] > target_shape[1]:
            mel_spec_db = mel_spec_db[:, :target_shape[1]]
        elif mel_spec_db.shape[1] < target_shape[1]:
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, target_shape[1] - mel_spec_db.shape[1])), 'edge')
            
        patches.append(mel_spec_db)
        labels.append(label_value)
        
    return patches, labels


print("Extracting 2D feature matrices...")

# --- EXTENDED TO ALL 5 PATHS FOR BOTH DIRECTORIES ---
train_files = [
    './raw_audio/a30.wav', 
    './raw_audio/l30.wav',
    './raw_audio/m_160.wav',
    './raw_audio/n_160.wav',
    './raw_audio/o_160.wav'
]

test_files = [
    './test_audio/a-test-data-20-count wav.wav', 
    './test_audio/l-test-data-20-count wav.wav',
    './test_audio/m_20.wav',
    './test_audio/n_20.wav',
    './test_audio/o_20.wav'
]

class_labels = ['a', 'l', 'm', 'n', 'o']
num_classes = len(class_labels)

all_patches = []
all_labels = []

# Gather data across both keys and both sessions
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

# Split master pool dynamically (70% train, 30% independent testing evaluation)
X_train, X_test, y_train, y_test = train_test_split(X_master, y_master, test_size=0.3, random_state=42)

# --- MIN-MAX IMAGE NORMALIZATION ---
X_train = (X_train - np.min(X_train)) / (np.max(X_train) - np.min(X_train) + 1e-9)
X_test = (X_test - np.min(X_test)) / (np.max(X_test) - np.min(X_test) + 1e-9)

# Reshape arrays to add the explicit 2D single grayscale color channel: [Batch, Height, Width, Channels]
X_train = np.expand_dims(X_train, axis=-1)
X_test = np.expand_dims(X_test, axis=-1)

print("\nPreprocessed Shapes:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# =========================================================================
# 🏗️ Sequential 2D-CNN Architecture (Updated for 5 Classes)
# =========================================================================
model = Sequential([
    # Layer 1: Convolution extracts spatial textures, MaxPooling reduces size
    Conv2D(16, kernel_size=(3, 3), activation='relu', input_shape=(64, 64, 1)),
    MaxPooling2D(pool_size=(2, 2)),
    
    # Layer 2: Deeper features
    Conv2D(32, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    
    # Dropout prevents session memorization
    Dropout(0.4),
    
    # Flatten reshapes 2D matrices down to a 1D vector for predictions
    Flatten(),
    Dense(32, activation='relu'),
    Dense(num_classes, activation='softmax') # --- CHANGED TO 5 OUTPUT PROBABILITIES ---
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])


print("\n--- Training Keras 2D-CNN Architecture ---")
history = model.fit(X_train, y_train, validation_split=0.1, epochs=35, batch_size=4, verbose=1)

# Run model evaluation on the independent test split
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n📊 Keras 2D-CNN Evaluation Accuracy: {accuracy * 100:.2f}%")

# Generate Evaluation Matrix
y_pred = np.argmax(model.predict(X_test), axis=1)
conf_matrix = confusion_matrix(y_test, y_pred)

# Plot Visual Verification Matrix (Updated tick labels to mirror all 5 letters)
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Purples', xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel('Predicted by 2D Convolutional Grids')
plt.ylabel('True Class')
plt.title('Keras 2D-CNN Spectrogram Matrix')
plt.tight_layout()
plt.show()