import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, get_window
import torch
import torch.nn as nn        
import torch.optim as optim  
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns

# Fix random seeds for reproducible gradients
torch.manual_seed(42)
np.random.seed(42)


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


class KeystrokeANN(nn.Module):
    def __init__(self):
        super(KeystrokeANN, self).__init__()
        # Dense feature extractor block replacing the Conv1D block
        # Input size is 66 (number of FFT bins retained)
        self.fc_block = nn.Sequential(
            nn.Linear(66, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        
        # Dense classification head matching your original output flow
        self.classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.5), 
            nn.Linear(16, 2)
        )
        
    def forward(self, x):
        # ANNs expect flat input: [Batch, Features]
        x = self.fc_block(x)
        x = self.classifier(x)
        return x


print("Starting script execution...")

file_paths = ['./raw_audio/a30.wav', './raw_audio/l30.wav']
X_train_list, y_train_list = [], []

for i, file_path in enumerate(file_paths):
    signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)
    fft_features, _ = extract_and_normalize_fft(signal, sampling_rate)
    X_train_list.extend(fft_features)
    y_train_list.extend([i] * len(fft_features))

X_raw, y_raw = np.array(X_train_list), np.array(y_train_list)

# Split out validation holdout
X_train, X_val, y_train, y_val = train_test_split(X_raw, y_raw, test_size=0.2, random_state=42)

# Convert arrays to PyTorch Tensors for ANN: [Batch, Features] (No channel dimension needed)
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)

# Initialize network metrics
model = KeystrokeANN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)

print("\n--- Training Regularized ANN Network ---")
model.train()
for epoch in range(150):
    optimizer.zero_grad()
    outputs = model(X_train_t)
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 25 == 0:
        print(f"Epoch [{epoch+1}/150] | Cross-Entropy Loss: {loss.item():.4f}")


print("\n---- Processing Independent Test Datasets ----")
new_file_paths = ['./test_audio/a-test-data-20-count wav.wav', './test_audio/l-test-data-20-count wav.wav']
X_test_list, y_test_list = [], []

for i, file_path in enumerate(new_file_paths):
    signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)
    fft_features, _ = extract_and_normalize_fft(signal, sampling_rate)
    X_test_list.extend(fft_features)
    y_test_list.extend([i] * len(fft_features))

# Test tensor shape matching training tensor: [Batch, Features]
X_test_t = torch.tensor(np.array(X_test_list), dtype=torch.float32)
y_test = np.array(y_test_list)

model.eval()
with torch.no_grad():
    test_outputs = model(X_test_t)
    predictions = torch.argmax(test_outputs, dim=1).numpy()

# Final accuracy metrics
accuracy = accuracy_score(y_test, predictions)
conf_matrix = confusion_matrix(y_test, predictions)
print(f"\n📊 Deep ANN Test Dataset Accuracy: {accuracy * 100:.2f}%")

# Plot evaluation heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='YlGn', xticklabels=['a', 'l'], yticklabels=['a', 'l'])
plt.xlabel('Predicted (Dense Feature Maps)')
plt.ylabel('True Class')
plt.title('Regularized ANN Matrix Results')
plt.tight_layout()
plt.show()