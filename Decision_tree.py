import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, get_window
import pandas as pd
import seaborn as sns

# =========================================================================
# 🎓 YOUR COURSE TEMPLATE LOGIC (UNTOUCHED & INTEGRATED)
# =========================================================================

# From Slide 1 (image_c34349.jpg)
def calculate_entropy(y):
    """
    Calculates the entropy of a list of labels.
    """
    counts = np.bincount(y)
    probabilities = counts / len(y)
    
    entropy = 0
    for p in probabilities:
        if p > 0:
            # Fixed the typo from the lecture slide: entropy formula needs to subtract 
            # or we subtract at the end, your slide uses return -entropy
            entropy += p * np.log2(p)
            
    return -entropy

# From Slide 3 & 4 (image_c34049.jpg & image_c34027.png)
def find_best_split(X, y):
    """
    Finds the best feature and threshold to split the data based on Information Gain.
    """
    best_gain = -1
    best_split = {}
    n_features = X.shape[1]
    
    parent_entropy = calculate_entropy(y)
    
    # 1. Loop through each feature
    for feature_index in range(n_features):
        # 2. Find unique values and create potential thresholds
        unique_values = np.unique(X[:, feature_index])
        if len(unique_values) <= 1:
            continue
        thresholds = (unique_values[:-1] + unique_values[1:]) / 2
        
        # 3. Loop through each threshold
        for threshold in thresholds:
            # 4. Split the data based on the threshold
            left_indices = np.where(X[:, feature_index] <= threshold)[0]
            right_indices = np.where(X[:, feature_index] > threshold)[0]
            
            # If a split doesn't divide the data, skip it
            if len(left_indices) == 0 or len(right_indices) == 0:
                continue
                
            # 6. Calculate Information Gain (Weighted child entropy subtraction)
            n_total = len(y)
            n_left, n_right = len(left_indices), len(right_indices)
            
            left_entropy = calculate_entropy(y[left_indices])
            right_entropy = calculate_entropy(y[right_indices])
            
            weighted_child_entropy = (n_left / n_total) * left_entropy + (n_right / n_total) * right_entropy
            information_gain = parent_entropy - weighted_child_entropy
            
            # 7. Check if this is the best split so far
            if information_gain > best_gain:
                best_gain = information_gain
                best_split = {
                    'feature_index': feature_index,
                    'threshold': threshold,
                    'gain': information_gain
                }
                
    return best_split

# =========================================================================
# 🎵 AUDIO FEATURE EXTRACTION PIPELINE
# =========================================================================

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

# =========================================================================
# 🏃‍♂️ LOADING DATA AND DETERMINING TREE SPLITS
# =========================================================================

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
    y_train_list.extend([i] * len(fft_features))  # 0 for 'a', 1 for 'l'

X_train = np.array(X_train_list)
y_train = np.array(y_train_list)

print("\n--- Training Set Loaded Successfully ---")
print(f"Total training points: {len(X_train)}")
initial_entropy = calculate_entropy(y_train)
print(f"Initial Dataset Entropy (Uncertainty): {initial_entropy:.4f}")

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

# Execute the search function from Slide 4
print("\n🔍 Searching for the best split for our dataset...")
best_split_info = find_best_split(X_train, y_train)
print(f"Found best split:\n {best_split_info}")

# --- APPLY THE DECISION RULE FOR PREDICTION ---
y_pred_list = []
feat_idx = best_split_info['feature_index']
thresh = best_split_info['threshold']

for test_sample in X_test:
    # If the feature value is less than or equal to threshold, classify as left node class (0 -> 'a')
    # otherwise right node class (1 -> 'l')
    if test_sample[feat_idx] <= thresh:
        y_pred_list.append(0)
    else:
        y_pred_list.append(1)

y_pred = np.array(y_pred_list)

# Manual Evaluation Calculations
correct_predictions = np.sum(y_pred == y_test)
accuracy = (correct_predictions / len(y_test)) * 100
print(f"\n📊 Single-Split Decision Stump Accuracy: {accuracy:.2f}%")

tn = np.sum((y_test == 0) & (y_pred == 0))
fp = np.sum((y_test == 0) & (y_pred == 1))
fn = np.sum((y_test == 1) & (y_pred == 0))
tp = np.sum((y_test == 1) & (y_pred == 1))
conf_matrix = np.array([[tn, fp], [fn, tp]])

# Visualize the custom classification tree results
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Purples', xticklabels=['a', 'l'], yticklabels=['a', 'l'])
plt.xlabel('Predicted (Your Split Rule)')
plt.ylabel('True Class')
plt.title('Decision Tree (Stump) Scratch Performance')
plt.tight_layout()
plt.show()