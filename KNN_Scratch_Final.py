import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, get_window
from collections import Counter
import pandas as pd
import seaborn as sns



def euclidean_distance(point1, point2):
    """
    Calculates the Euclidean distance between two points.
    Each point is expected to be a NumPy array.
    """
    sum_squared_diff = np.sum((point1 - point2)**2)
    distance = np.sqrt(sum_squared_diff)
    return distance

def knn_predict(X, y, new_point, k=3):
    """
    Predicts the class of a new_point using the KNN algorithm.
    """
    distances = []
    for i in range(len(X)):
        distance = euclidean_distance(new_point, X[i])
        distances.append((distance, y[i]))
        
    sorted_distances = sorted(distances, key=lambda item: item[0])
    k_nearest_neighbors = sorted_distances[0:k]
    k_nearest_labels = [neighbor[1] for neighbor in k_nearest_neighbors]
    
    most_common = Counter(k_nearest_labels).most_common(1)
    predicted_label = most_common[0][0]
    
    return predicted_label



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
        
        features_extracted = fft_values[:window_size // 2]
        if len(features_extracted) < 66:
            return np.pad(features_extracted, (0, 66 - len(features_extracted)), 'constant')
        else:
            return features_extracted[:66]

    fft_at_peaks = [extract_fft(signal, peak, window_size_samples) for peak in peaks]
    normalized_fft = [fft_values / np.max(fft_values) if np.max(fft_values) != 0 else fft_values for fft_values in fft_at_peaks]
    
    return normalized_fft, peaks



file_paths = [
    './raw_audio/a30.wav', 
    './raw_audio/l30.wav'  
]

X_train_list = []
y_train_list = []

for i, file_path in enumerate(file_paths):
    signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)
    fft_features, _ = extract_and_normalize_fft(signal, sampling_rate)
    X_train_list.extend(fft_features)
    y_train_list.extend([i] * len(fft_features))  

X_train = np.array(X_train_list)
y_train = np.array(y_train_list)

print("\n--- Training Set Loaded Successfully ---")
print(f"Total training clicks extracted: {len(X_train)}")

new_file_paths = [
    './test_audio/a-test-data-20-count wav.wav', 
    './test_audio/l-test-data-20-count wav.wav'  
]

X_test_list = []
y_test_list = []

for i, file_path in enumerate(new_file_paths):
    signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)
    fft_features, _ = extract_and_normalize_fft(signal, sampling_rate)
    X_test_list.extend(fft_features)
    y_test_list.extend([i] * len(fft_features))

X_test = np.array(X_test_list)
y_test = np.array(y_test_list)

print("\n--- Running Scratch K-NN Classification (K=3) ---")

y_pred_list = []
for test_sample in X_test:
    pred = knn_predict(X_train, y_train, test_sample, k=3)
    y_pred_list.append(pred)

y_pred = np.array(y_pred_list)

correct_predictions = np.sum(y_pred == y_test)
accuracy = (correct_predictions / len(y_test)) * 100
print(f"Scratch K-NN Test Dataset Accuracy: {accuracy:.2f}%")

# --- MANUAL CONFUSION MATRIX IMPLEMENTATION 
tn = np.sum((y_test == 0) & (y_pred == 0))
fp = np.sum((y_test == 0) & (y_pred == 1))
fn = np.sum((y_test == 1) & (y_pred == 0))
tp = np.sum((y_test == 1) & (y_pred == 1))

conf_matrix = np.array([[tn, fp], [fn, tp]])
print("Confusion Matrix:")
print(conf_matrix)

# Visualize custom classification results
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Oranges', xticklabels=['a', 'l'], yticklabels=['a', 'l'])
plt.xlabel('Predicted (Your Custom Function)')
plt.ylabel('True Class')
plt.title('Scratch K-NN Performance Heatmap')
plt.tight_layout()
plt.show()