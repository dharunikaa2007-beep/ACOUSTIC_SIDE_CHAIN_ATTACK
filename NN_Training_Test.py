import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, get_window # Added get_window to handle uniform feature sizing
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import csv
import pandas as pd

# Function to extract and normalize FFT at each peak
def extract_and_normalize_fft(signal, sampling_rate, window_size_ms=3): # Kept consistent 3ms window
    distance = int(0.3 * sampling_rate)
    peaks, _ = find_peaks(signal, height=0.1, distance=distance) # Adjusted height to fit your laptop recordings
    window_size_samples = int((window_size_ms / 1000) * sampling_rate)
    hanning_window = get_window('hann', window_size_samples)
    
    def extract_fft(signal, peak, window_size):
        start = max(0, peak - window_size // 2)
        end = min(len(signal), peak + window_size // 2)
        segment = signal[start:end]

        # Zero padding if the segment is smaller than the window size
        if len(segment) < window_size:
            segment = np.pad(segment, (0, window_size - len(segment)), 'constant')

        windowed_segment = segment * hanning_window # Smooths transient edge frames
        fft_values = np.abs(np.fft.fft(windowed_segment))
        fft_values[0] = 0  # Remove DC component
        
        # Enforce exact length of 66 elements to keep input dimensions fully aligned
        features_extracted = fft_values[:window_size // 2]
        if len(features_extracted) < 66:
            return np.pad(features_extracted, (0, 66 - len(features_extracted)), 'constant')
        else:
            return features_extracted[:66]

    # Extract and normalize FFT at each peak
    fft_at_peaks = [extract_fft(signal, peak, window_size_samples) for peak in peaks]
    normalized_fft = [fft_values / np.max(fft_values) if np.max(fft_values) != 0 else fft_values for fft_values in fft_at_peaks]
    
    return normalized_fft, peaks

# Load audio files and extract features

file_paths = [
    './raw_audio/a30.wav', 
    './raw_audio/l30.wav'  # Re-mapped class 1 to represent your 'l' key
]
labels = []
features = []

for i, file_path in enumerate(file_paths):
    signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)
    fft_features, peaks = extract_and_normalize_fft(signal, sampling_rate)
    features.extend(fft_features)
    labels.extend([i] * len(fft_features))  # Create labels (0 for 'a', 1 for 'l')

# Convert features and labels to numpy arrays
X = np.array(features)
y = np.array(labels)

# Export features and labels to CSV
csv_file_path = 'features_and_labels.csv'
with open(csv_file_path, mode='w', newline='') as csv_file:
    fieldnames = ['Label'] + [f'Feature_{i}' for i in range(X.shape[1])]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)

    writer.writeheader()
    for label, feature in zip(y, X):
        row = {'Label': label}
        row.update({f'Feature_{i}': feature_val for i, feature_val in enumerate(feature)})
        writer.writerow(row)

print(f"Features and labels exported to {csv_file_path}")

# Load the data from CSV
data = pd.read_csv('features_and_labels.csv')

# Separate features and labels
X = data.drop(columns=['Label']).values  # Features
y = data['Label'].values  # Labels

print("Features shape:", X.shape)
print("Labels shape:", y.shape)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print("Training set shape:", X_train.shape, y_train.shape)
print("Testing set shape:", X_test.shape, y_test.shape)

# Train a neural network with adjusted parameters
clf = MLPClassifier(hidden_layer_sizes=(100,), max_iter=1500, learning_rate_init=0.001, random_state=42)
clf.fit(X_train, y_train)

print("Model trained successfully")

# Predict on the test set
y_pred = clf.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")

# Plot the entire signal to visualize
plt.figure(figsize=(12, 6))
plt.subplot(3, 1, 1)
plt.plot(signal)
plt.title('Recorded Signal')
plt.xlabel('Sample')
plt.ylabel('Amplitude')

# Plot the signal with detected peaks
plt.subplot(3, 1, 2)
plt.plot(signal)
plt.plot(peaks, signal[peaks], "x")
plt.title('Detected Peaks in the Recorded Signal')
plt.xlabel('Sample')
plt.ylabel('Amplitude')

# Example plot of the normalized FFT of the first peak
plt.subplot(3, 1, 3)
plt.plot(features[0])
plt.title('Normalized FFT at the First Detected Peak')
plt.xlabel('Frequency Bin')
plt.ylabel('Normalized Amplitude')
plt.tight_layout()
plt.show()
