import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, get_window
import pandas as pd
import seaborn as sns




def step_function(z):
    """Calculates the simple step function activation."""
    return np.where(z >= 0, 1, 0)


def train_perceptron(X, y, n_iters=10):
    """Trains a Perceptron model without an explicit learning rate."""
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0
    
    for _ in range(n_iters):
        for idx, x_i in enumerate(X):
            score = x_i @ weights + bias
            y_predicted = step_function(score)
            
            # Calculate the update direction
            # If y_true=1, y_pred=0 -> update is +1
            # If y_true=0, y_pred=1 -> update is -1
            update_direction = y[idx] - y_predicted
            
            # The update is now just the feature vector scaled by +1 or -1
            weights += update_direction * x_i
            bias += update_direction
            
    return weights, bias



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



# Laptop local training paths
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

print("\n--- Training Set Loaded ---")

# Train the single layer neuron using your custom course function
print("Training custom Perceptron neuron layers...")
weights, bias = train_perceptron(X_train, y_train, n_iters=15)
print(f"Trained Perceptron Bias: {bias}")

# Laptop local test paths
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

# --- RUN PREDICTIONS USING THE HARD STEP RULE ---
test_scores = X_test @ weights + bias
y_pred = step_function(test_scores)

# Score Metrics
correct_predictions = np.sum(y_pred == y_test)
accuracy = (correct_predictions / len(y_test)) * 100
print(f"\n📊 Scratch Perceptron Test Dataset Accuracy: {accuracy:.2f}%")

# Generate Matrix Elements
tn = np.sum((y_test == 0) & (y_pred == 0))
fp = np.sum((y_test == 0) & (y_pred == 1))
fn = np.sum((y_test == 1) & (y_pred == 0))
tp = np.sum((y_test == 1) & (y_pred == 1))
conf_matrix = np.array([[tn, fp], [fn, tp]])

# Visualize the custom Perceptron classification matrix
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='YlOrRd', xticklabels=['a', 'l'], yticklabels=['a', 'l'])
plt.xlabel('Predicted (Hard Step Function)')
plt.ylabel('True Class')
plt.title('Scratch Perceptron Matrix Results')
plt.tight_layout()
plt.show()