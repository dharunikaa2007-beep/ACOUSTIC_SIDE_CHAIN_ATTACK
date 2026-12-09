import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import os


RAW_AUDIO_DIR = './raw_audio'

# Define the two files you actually have on your laptop
files_to_process = [
    'a30.wav', # Key 'a'
    'l30.wav'           # Key 'l'
]

# Loop through both files to detect peaks and display graphs sequentially
for filename in files_to_process:
    file_path = os.path.join(RAW_AUDIO_DIR, filename)
    
    # Simple validation check so your code never crashes if a name is misspelled
    if not os.path.exists(file_path):
        print(f"❌ Could not find {filename} in your raw_audio folder. Skipping...")
        continue
        
    print(f"\n🎵 Loading and processing: {filename}")
    signal, sampling_rate = librosa.load(file_path, sr=None, mono=True)

    # Detect peaks in the signal (Your exact original parameters)
    height = 0.1  
    distance = int(0.3 * sampling_rate)  
    peaks, _ = find_peaks(signal, height=height, distance=distance)

    # Display the number of detected peaks
    print(f"🎯 File: {filename} -> Number of detected peaks: {len(peaks)}")
    print("Peak positions:", peaks)

    # Define window size (Your exact original logic)
    window_size_ms = 2.5  
    window_size_samples = int((window_size_ms / 1000) * sampling_rate)

    def extract_fft(signal, peak, window_size):
        start = max(0, peak - window_size // 2)
        end = min(len(signal), peak + window_size // 2)
        segment = signal[start:end]

        # Zero padding if the segment is smaller than the window size
        if len(segment) < window_size:
            segment = np.pad(segment, (0, window_size - len(segment)), 'constant')

        # FFT Calculation
        fft_values = np.abs(np.fft.fft(segment))
        
        # Remove DC component
        fft_values[0] = 0
        
        return fft_values[:window_size // 2]

    # Extract and normalize FFT at each peak
    fft_at_peaks = [extract_fft(signal, peak, window_size_samples) for peak in peaks]

    # Normalize each FFT vector to the range [0, 1]
    normalized_fft = [fft_values / np.max(fft_values) if np.max(fft_values) != 0 else fft_values for fft_values in fft_at_peaks]

    # Print all normalized FFTs for inspection
    for i, fft in enumerate(normalized_fft):
        print(f"Normalized FFT for peak {i+1}:")
        print(fft[:5]) # Printing first 5 values to keep your terminal scannable and clean
        print("\n")

    # --- PLOTTING VISUALIZATION ---
    plt.figure(figsize=(12, 6))
    
    # 1. Original Signal
    plt.subplot(3,1,1)
    plt.plot(signal)
    plt.title(f'Recorded Signal ({filename})')
    plt.xlabel('Sample')
    plt.ylabel('Amplitude')

    # 2. Signal with Peaks
    plt.subplot(3,1,2)
    plt.plot(signal)
    plt.plot(peaks, signal[peaks], "x")
    plt.title('Detected Peaks in the Recorded Signal')
    plt.xlabel('Sample')
    plt.ylabel('Amplitude')

    # 3. Normalized FFT of first peak
    plt.subplot(3,1,3)
    plt.plot(normalized_fft[0])
    plt.title('Normalized FFT at the First Detected Peak')
    plt.xlabel('Frequency Bin')
    plt.ylabel('Normalized Amplitude')
    
    plt.tight_layout()
    plt.show() # This opens the window. Close the graph window to let the next file run!