import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, get_window
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import csv
import pandas as pd
import seaborn as sns

# Function to detect peaks in the signal and extract FFT
def extract_and_normalize_fft(signal, sampling_rate, window_size_ms=3, height=0.1, distance_factor=0.3):
    distance = int(distance_factor * sampling_rate)
    peaks, _ = find_peaks(signal, height=height, distance=distance)
    
    print("Number of detected peaks:", len(peaks))

    window_size_samples = int((window_size_ms / 1000) * sampling_rate)
    hanning_window = get_window('hann', window_size_samples)

    def extract_fft(signal, peak, window_size):
        start = max(0, peak - window_size // 2)
        end = min(len(signal), peak + window_size // 2)
        segment = signal[start:end]

        if len(segment) < window_size:
            segment = np.pad(segment, (0, window_size - len(segment)), 'constant')

        windowed_segment = segment * hanning_window
        fft_values = np.abs(np.fft.fft(windowed_segment))
        
        fft_values[0] = 0
        
        # --- MINIMAL SHAPE ADAPTATION ---
        features_extracted = fft_values[:window_size // 2]
        if len(features_extracted) < 66:
            return np.pad(features_extracted, (0, 66 - len(features_extracted)), 'constant')
        else:
            return features_extracted[:66]

    fft_at_peaks = [extract_fft(signal, peak, window_size_samples) for peak in peaks]
    normalized_fft = [fft_values / np.max(fft_values) if np.max(fft_values) != 0 else fft_values for fft_values in fft_at_peaks]
    
    return normalized_fft, peaks

# --- EXTENDED TO 5 LOCAL TRAINING PATHS ---
file_paths = [
    './raw_audio/a30.wav', 
    './raw_audio/l30.wav',
    './raw_audio/m_160.wav',
    './raw_audio/n_160.wav',
    './raw_audio/o_160.wav'
]

class_labels = ['a', 'l', 'm', 'n', 'o']

labels = []
features = []

for i, file_path in enumerate(file_paths):
    signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)
    fft_features, peaks = extract_and_normalize_fft(signal, sampling_rate)
    features.extend(fft_features)
    labels.extend([i] * len(fft_features))  

X = np.array(features)
y = np.array(labels)

# Split the data into training and testing sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# --- GRIDSEARCH FOR NEURAL NETWORK ---
# Tuning hidden layer architectures, activation styles, and initial learning rates
parameter_space = {
    'hidden_layer_sizes': [(50,), (100,), (50, 25)], # single layer or deep double-layer configurations
    'activation': ['tanh', 'relu'],
    'alpha': [0.0001, 0.001, 0.01], # L2 regularization penalty
    'learning_rate_init': [0.001, 0.01]
}

# Increased max_iter to 2000 to ensure gradient descent weights converge cleanly
mlp = MLPClassifier(max_iter=2000, random_state=42)
clf = GridSearchCV(mlp, parameter_space, n_jobs=-1, cv=5)
clf.fit(X_train, y_train)

print('Best parameters found after tuning:\n', clf.best_params_)

# Predict on the test set with the best found parameters
y_pred = clf.predict(X_test)

# Calculate accuracy and display confusion matrix
accuracy = accuracy_score(y_test, y_pred)
print(f"Internal Validation Accuracy: {accuracy * 100:.2f}%")

print("\n---- New Dataset Results ----")

# --- EXTENDED TO 5 LOCAL TEST PATHS ---
new_file_paths = [
    './test_audio/a-test-data-20-count wav.wav', 
    './test_audio/l-test-data-20-count wav.wav',
    './test_audio/m_20.wav',
    './test_audio/n_20.wav',
    './test_audio/o_20.wav'
]

new_labels = []
new_features = []

for i, file_path in enumerate(new_file_paths):
    signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)
    fft_features, peaks = extract_and_normalize_fft(signal, sampling_rate)
    new_features.extend(fft_features)
    new_labels.extend([i] * len(fft_features))  

X_new = np.array(new_features)
y_new = np.array(new_labels)

# Predict on the new set of clicks
y_new_pred = clf.predict(X_new)

# Calculate accuracy for the new set
new_accuracy = accuracy_score(y_new, y_new_pred)
new_conf_matrix = confusion_matrix(y_new, y_new_pred)
print(f"New Dataset Accuracy: {new_accuracy * 100:.2f}%")

# Visualize the results for the new set
plt.figure(figsize=(6, 5))
sns.heatmap(new_conf_matrix, annot=True, fmt='d', cmap='coolwarm', xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('New Dataset Confusion Matrix (Sklearn Neural Network)')
plt.tight_layout()
plt.show()