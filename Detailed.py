import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# Load the audio file
file_path = 'C:/Users/c3064259/OneDrive - Newcastle University/Key detection/20 Keystrokes/a.wav'
signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)

# Detect peaks in the audio signal
height = 0.4  # Adjust this based on visual inspection
distance = int(0.3 * sampling_rate)  # Adjust based on expected interval between key presses
peaks, _ = find_peaks(signal, height=height, distance=distance)

# Display the number of detected peaks
print("Number of detected peaks:", len(peaks))
print("Peak positions:", peaks)

# Define the window size (2-3 ms)
window_size_ms = 2.5  # in milliseconds
window_size_samples = int((window_size_ms / 1000) * sampling_rate)

def extract_fft(signal, peak, window_size):
    start = max(0, peak - window_size // 2)
    end = min(len(signal), peak + window_size // 2)
    segment = signal[start:end]

    # Zero padding if the segment is smaller than the window size
    if len(segment) < window_size:
        segment = np.pad(segment, (0, window_size - len(segment)), 'constant')

    # Perform FFT and remove DC component
    fft_values = np.fft.fft(segment)
    fft_values[0] = 0  # Remove DC component
    
    # Normalize FFT values
    magnitudes = np.abs(fft_values)
    min_magnitude = np.min(magnitudes)
    max_magnitude = np.max(magnitudes)
    normalized_fft_values = (magnitudes - min_magnitude) / (max_magnitude - min_magnitude)
    
    frequencies = np.fft.fftfreq(len(segment), 1 / sampling_rate)
    return normalized_fft_values[:window_size // 2], frequencies[:window_size // 2], segment, start, end

# Extract FFT at each peak and the corresponding segments
fft_at_peaks = []
frequencies_at_peaks = []
segments = []
sample_ranges = []
for peak in peaks:
    normalized_magnitudes, freqs, segment, start, end = extract_fft(signal, peak, window_size_samples)
    fft_at_peaks.append(normalized_magnitudes)
    frequencies_at_peaks.append(freqs)
    segments.append(segment)
    sample_ranges.append((start, end))

# Print details about the number of samples, total number of bins, frequency resolution, and sample range
print("\nFFT Details:")
for i, (normalized_magnitudes, freqs, sample_range) in enumerate(zip(fft_at_peaks, frequencies_at_peaks, sample_ranges)):
    num_samples = len(segments[i])
    num_bins = len(normalized_magnitudes)
    frequency_resolution = sampling_rate / num_samples
    print(f"Peak {i+1}:")
    print(f"  Sample rate: {sampling_rate} Hz")
    print(f"  Number of samples: {num_samples}")
    print(f"  Total number of bins: {num_bins}")
    print(f"  Frequency resolution: {frequency_resolution:.2f} Hz/bin")
    print(f"  Sample range: {sample_range}")
    print(f"  Normalized FFT: {normalized_magnitudes}")

# Plot the entire signal to visualize
plt.figure(figsize=(12, 6))
plt.plot(signal)
plt.title('Recorded Signal')
plt.xlabel('Sample')
plt.ylabel('Amplitude')
plt.show()

# Plot the signal with detected peaks
plt.figure(figsize=(12, 6))
plt.plot(signal)
plt.plot(peaks, signal[peaks], "x")
plt.title('Detected Peaks in the Recorded Signal')
plt.xlabel('Sample')
plt.ylabel('Amplitude')
plt.show()

# Plot FFT, frequency spectrum, and segments around each detected peak in separate figures
for i, (normalized_magnitudes, freqs, segment) in enumerate(zip(fft_at_peaks, frequencies_at_peaks, segments)):
    plt.figure(figsize=(12, 9))

    plt.subplot(3, 1, 1)
    plt.plot(segment)
    plt.title(f'Segment around Peak {i+1}')
    plt.xlabel('Sample')
    plt.ylabel('Amplitude')

    plt.subplot(3, 1, 2)
    plt.plot(normalized_magnitudes)
    plt.title(f'Normalized FFT at Peak {i+1}')
    plt.xlabel('Frequency Bin')
    plt.ylabel('Amplitude')

    plt.subplot(3, 1, 3)
    plt.plot(freqs, normalized_magnitudes)
    plt.title(f'Frequency Spectrum at Peak {i+1}')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')

    plt.tight_layout()
    plt.show()
