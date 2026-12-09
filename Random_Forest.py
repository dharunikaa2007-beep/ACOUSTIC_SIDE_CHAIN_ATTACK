import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, get_window
from collections import Counter
import pandas as pd
import seaborn as sns


np.random.seed(42)


def calculate_entropy(y):
    """
    Calculates the entropy of a list of labels.
    """
    counts = np.bincount(y)
    if len(counts) == 0:
        return 0
    probabilities = counts / len(y)
    
    entropy = 0
    for p in probabilities:
        if p > 0:
            entropy += p * np.log2(p)
            
    return -entropy

def find_best_split_scratch_rf(X, y, max_features=8):
    """
    Your course split function upgraded with FEATURE BAGGING for Random Forest.
    Instead of searching all 66 features, it randomly selects a subset 'max_features'.
    """
    best_gain = -1
    best_split = {}
    n_features = X.shape[1]
    
    parent_entropy = calculate_entropy(y)
    
    
    feature_indices = np.random.choice(n_features, max_features, replace=False)
    

    for feature_index in feature_indices:
        
        unique_values = np.unique(X[:, feature_index])
        if len(unique_values) <= 1:
            continue
        thresholds = (unique_values[:-1] + unique_values[1:]) / 2
        
        
        for threshold in thresholds:
            
            left_indices = np.where(X[:, feature_index] <= threshold)[0]
            right_indices = np.where(X[:, feature_index] > threshold)[0]
            
            
            if len(left_indices) == 0 or len(right_indices) == 0:
                continue
                
            # Calculate Information Gain
            n_total = len(y)
            n_left, n_right = len(left_indices), len(right_indices)
            
            left_entropy = calculate_entropy(y[left_indices])
            right_entropy = calculate_entropy(y[right_indices])
            
            weighted_child_entropy = (n_left / n_total) * left_entropy + (n_right / n_total) * right_entropy
            information_gain = parent_entropy - weighted_child_entropy
            
            
            if information_gain > best_gain:
                best_gain = information_gain
                best_split = {
                    'feature_index': feature_index,
                    'threshold': threshold,
                    'gain': information_gain
                }
                
    return best_split



def train_scratch_random_forest(X, y, n_trees=25):
    """
    Builds a forest of unique decision stumps using bootstrap samples 
    and your course split function.
    """
    forest = []
    n_samples = X.shape[0]
    
    for t in range(n_trees):
        
        bootstrap_indices = np.random.choice(n_samples, n_samples, replace=True)
        X_bootstrap = X[bootstrap_indices]
        y_bootstrap = y[bootstrap_indices]
        
        
        tree_stump = find_best_split_scratch_rf(X_bootstrap, y_bootstrap, max_features=8)
        
        
        if tree_stump:
            forest.append(tree_stump)
            
    return forest

def predict_scratch_random_forest(forest, X_test):
    """
    Performs ensemble majority voting over all custom scratch trees.
    """
    final_predictions = []
    
    for sample in X_test:
        votes = []
        for tree in forest:
            feat_idx = tree['feature_index']
            thresh = tree['threshold']
            
            
            if sample[feat_idx] <= thresh:
                votes.append(0)  
            else:
                votes.append(1)  
                
        
        majority_vote = Counter(votes).most_common(1)[0][0]
        final_predictions.append(majority_vote)
        
    return np.array(final_predictions)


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




file_paths = ['./raw_audio/a30.wav', './raw_audio/l30.wav']
X_train_list, y_train_list = [], []

for i, file_path in enumerate(file_paths):
    signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)
    fft_features, _ = extract_and_normalize_fft(signal, sampling_rate)
    X_train_list.extend(fft_features)
    y_train_list.extend([i] * len(fft_features))

X_train = np.array(X_train_list)
y_train = np.array(y_train_list)

print("\n--- Training Scratch Random Forest (Ensemble of 25 Trees) ---")
my_scratch_forest = train_scratch_random_forest(X_train, y_train, n_trees=25)
print(f"Successfully generated {len(my_scratch_forest)} custom random feature tree stumps!")


new_file_paths = ['./test_audio/a-test-data-20-count wav.wav', './test_audio/l-test-data-20-count wav.wav']
X_test_list, y_test_list = [], []

for i, file_path in enumerate(new_file_paths):
    signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)
    fft_features, _ = extract_and_normalize_fft(signal, sampling_rate)
    X_test_list.extend(fft_features)
    y_test_list.extend([i] * len(fft_features))

X_test = np.array(X_test_list)
y_test = np.array(y_test_list)

print("\n--- Running Voting Inference Over Test Dataset ---")
y_pred = predict_scratch_random_forest(my_scratch_forest, X_test)

# Manual calculations for the final metrics
correct_predictions = np.sum(y_pred == y_test)
accuracy = (correct_predictions / len(y_test)) * 100
print(f"🎒 Scratch Random Forest Test Accuracy: {accuracy:.2f}%")

tn = np.sum((y_test == 0) & (y_pred == 0))
fp = np.sum((y_test == 0) & (y_pred == 1))
fn = np.sum((y_test == 1) & (y_pred == 0))
tp = np.sum((y_test == 1) & (y_pred == 1))
conf_matrix = np.array([[tn, fp], [fn, tp]])

print("Confusion Matrix:")
print(conf_matrix)

# Visualize the pure scratch ensemble performance
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='copper', xticklabels=['a', 'l'], yticklabels=['a', 'l'])
plt.xlabel('Predicted (Forest Collective Vote)')
plt.ylabel('True Class')
plt.title('Scratch Random Forest Performance')
plt.tight_layout()
plt.show()
print("\n🔍 --- FORESTRY INSPECTION ---")
for i, tree in enumerate(my_scratch_forest[:10]):  # Inspect the first 10 trees
    if tree:
        print(f"Tree {i} -> Selected Feature Bin: {tree['feature_index']} | Threshold: {tree['threshold']:.6f} | Info Gain: {tree['gain']:.4f}")
    else:
        print(f"Tree {i} -> Failed to find a valid split.")