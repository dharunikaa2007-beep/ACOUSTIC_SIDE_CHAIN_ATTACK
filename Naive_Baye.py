import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, get_window
import pandas as pd
import seaborn as sns




def gaussian_pdf(x, mean, std):
    """
    Calculate the Gaussian Probability Density Function (our likelihood).
    """
    exponent = np.exp(-((x - mean)**2) / (2 * std**2))
    return (1 / (np.sqrt(2 * np.pi) * std)) * exponent


def predict_class(x_new, priors, means, stds, classes):
    """
    Predict the class for a single new data point 'x_new'.
    """
    scores = {}
    

    for c in classes:
        
        prior_log = np.log(priors[c])
        
        
        pdf_vals = gaussian_pdf(x_new, means[c], stds[c])
        likelihood_log = np.sum(np.log(pdf_vals + 1e-9))
        
        
        scores[c] = prior_log + likelihood_log
        
    
    return max(scores, key=scores.get)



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
    y_train_list.extend([i] * len(fft_features))  # 0 for 'a', 1 for 'l'

X_train = np.array(X_train_list)
y_train = np.array(y_train_list)

print("\n--- Training Set Loaded Successfully ---")


classes = np.unique(y_train)
n_classes = len(classes)

priors = {}
means = {}
stds = {}


for c in classes:
    
    X_c = X_train[y_train == c]
    
    
    priors[c] = X_c.shape[0] / X_train.shape[0]
    

    means[c] = X_c.mean(axis=0)
    
    
    stds[c] = X_c.std(axis=0) + 1e-9  

print("--- Calculated Statistics ---")
print("Priors:", priors)
print("\n--- Running Custom Naive Bayes Test Classification ---")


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


y_pred_list = []
for test_sample in X_test:
    pred = predict_class(test_sample, priors, means, stds, classes)
    y_pred_list.append(pred)

y_pred = np.array(y_pred_list)


correct_predictions = np.sum(y_pred == y_test)
accuracy = (correct_predictions / len(y_test)) * 100
print(f"\n Scratch Naive Bayes Test Dataset Accuracy: {accuracy:.2f}%")

tn = np.sum((y_test == 0) & (y_pred == 0))
fp = np.sum((y_test == 0) & (y_pred == 1))
fn = np.sum((y_test == 1) & (y_pred == 0))
tp = np.sum((y_test == 1) & (y_pred == 1))
conf_matrix = np.array([[tn, fp], [fn, tp]])


plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Reds', xticklabels=['a', 'l'], yticklabels=['a', 'l'])
plt.xlabel('Predicted (Your Probability Score)')
plt.ylabel('True Class')
plt.title('Scratch Naive Bayes Matrix Results')
plt.tight_layout()
plt.show()