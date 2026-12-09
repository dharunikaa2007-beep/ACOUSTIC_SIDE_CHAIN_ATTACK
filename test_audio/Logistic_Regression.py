import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, get_window
import pandas as pd
import seaborn as sns



def sigmoid(z):
    """Squashes scores between 0 and 1 to output a probability."""
    return 1 / (1 + np.exp(-np.clip(z, -500, 500))) # Clipped to prevent overflow errors


def compute_cost(y_true, y_pred_proba):
    """Calculates the cross-entropy loss."""
    m = len(y_true)
    # Add a small value to avoid log(0)
    cost = (-1/m) * np.sum(y_true * np.log(y_pred_proba + 1e-9) + (1 - y_true) * np.log(1 - y_pred_proba + 1e-9))
    return cost


def compute_gradients(X, y_true, y_pred_proba):
    """Calculates the gradients for the weights and bias."""
    m = len(y_true)
    error = y_pred_proba - y_true
    
    # Using the @ operator for dot product (matrix multiplication)
    dw = (1/m) * (X.T @ error)
    db = (1/m) * np.sum(error)
    
    return dw, db


def train_logistic_regression(X, y, learning_rate=0.01, n_iters=1000):
    """Trains a logistic regression model using gradient descent."""
    n_samples, n_features = X.shape
    
    weights = np.zeros(n_features)
    bias = 0
    
    cost_history = []
    
    for _ in range(n_iters):
        # Calculate score and predicted probability
        score = X @ weights + bias
        y_pred_proba = sigmoid(score)
        
        # Track loss history over time
        cost = compute_cost(y, y_pred_proba)
        cost_history.append(cost)
        
        # Calculate gradients
        dw, db = compute_gradients(X, y, y_pred_proba)
        
        # Update parameters
        weights = weights - learning_rate * dw
        bias = bias - learning_rate * db
        
    return weights, bias, cost_history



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



# Laptop training paths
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

# Train using your slide hyperparameters
print("Training custom Logistic Regression via Gradient Descent...")
weights, bias, cost_history = train_logistic_regression(X_train, y_train, learning_rate=0.1, n_iters=1500)
print(f"Final Trained Bias: {bias:.4f}")

# Laptop test paths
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

# --- RUN PREDICTIONS ON THE TEST SET ---
test_scores = X_test @ weights + bias
test_probabilities = sigmoid(test_scores)
y_pred = (test_probabilities >= 0.5).astype(int) # Standard 0.5 threshold classification

# Score Evaluation Calculations
correct_predictions = np.sum(y_pred == y_test)
accuracy = (correct_predictions / len(y_test)) * 100
print(f"\n📊 Scratch Logistic Regression Accuracy: {accuracy:.2f}%")

tn = np.sum((y_test == 0) & (y_pred == 0))
fp = np.sum((y_test == 0) & (y_pred == 1))
fn = np.sum((y_test == 1) & (y_pred == 0))
tp = np.sum((y_test == 1) & (y_pred == 1))
conf_matrix = np.array([[tn, fp], [fn, tp]])

# Visualize the custom optimization results
plt.figure(figsize=(10, 4))

# Subplot 1: Convergence Plot (Cost Reduction)
plt.subplot(1, 2, 1)
plt.plot(cost_history, color='teal', linewidth=2)
plt.xlabel('Gradient Descent Iterations')
plt.ylabel('Binary Cross-Entropy Loss')
plt.title('Cost Function Optimization History')

# Subplot 2: Classification Heatmap
plt.subplot(1, 2, 2)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='YlGnBu', xticklabels=['a', 'l'], yticklabels=['a', 'l'])
plt.xlabel('Predicted (Sigmoid Threshold)')
plt.ylabel('True Class')
plt.title('Logistic Regression Matrix Results')

plt.tight_layout()
plt.show()