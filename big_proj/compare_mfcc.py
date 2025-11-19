import librosa
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# Adjust these parameters based on your needs
N_MFCC = 13        # Typically 13-40 coefficients for speech
SILENCE_THRESHOLD = 25  # dB threshold for silence removal
#STEP_SIZES = [[1, 1], [1, 2], [2, 1]]  # DTW step constraints
audio1 = "tts_ray.mp3"
audio2 = "GDoh.mp3"
sr = 16000

def compare_mfcc_dtw(file1, file2, n_mfcc=N_MFCC, top_db=SILENCE_THRESHOLD):
    # Load and process both audio files
    def process_audio(file):
        y, sr = librosa.load(file, sr=16000)
        y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
        mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=n_mfcc,
                                   hop_length=160, n_fft=400)
        
        #Energy normalization (helps with varying volumes)
        #energy = librosa.feature.rms(y=y_trimmed, hop_length=160)
        #mfcc = np.vstack([mfcc, energy])

        # Add delta features (improves accuracy ~15%)
        # 2. Compute first derivative (delta)
        energy = librosa.feature.rms(y=y_trimmed, hop_length=160)
        min_frames = min(mfcc.shape[1], energy.shape[1])
        mfcc = mfcc[:, :min_frames]
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        energy = energy[:, :min_frames]

        mfcc_features = np.vstack([mfcc, delta, delta2, energy])

        # Normalize MFCCs (mean=0, std=1 per coefficient)
        return StandardScaler().fit_transform(mfcc_features.T).T
    
    mfcc1 = process_audio(file1)
    mfcc2 = process_audio(file2)
    
    # Compute DTW alignment
    D, wp = librosa.sequence.dtw(
        X=mfcc1, Y=mfcc2, 
        metric='cityblock',  # Better for speech than Euclidean
        step_sizes_sigma=np.array([[1,1], [0,1], [1,0]]),
        weights_add=np.array([1,1,1])
    )
    
    return D, wp, mfcc1, mfcc2

# Example usage
D, warping_path, mfcc1, mfcc2 = compare_mfcc_dtw(audio1, audio2)

# Visualization
plt.figure(figsize=(12, 8))
ax = plt.subplot(2, 1, 1)
librosa.display.specshow(D, x_axis='frames', y_axis='frames', ax=ax)
plt.plot(warping_path[:, 1], warping_path[:, 0], 'r', linewidth=2)
plt.title("DTW Cost Matrix with Optimal Path")
#plt.colorbar()

plt.subplot(2, 1, 2)
plt.plot(D[-1, :] / D[-1, -1], label='Normalized Accumulated Cost')
plt.xlabel("Frame Index")
plt.ylabel("Normalized Cost")
plt.legend()
plt.tight_layout()
plt.show()

# Similarity score (lower = more similar)
total_cost = D[-1, -1]
path_length = len(warping_path)
normalized_cost = total_cost / path_length
print(f"Normalized DTW cost: {normalized_cost:.2f}")
