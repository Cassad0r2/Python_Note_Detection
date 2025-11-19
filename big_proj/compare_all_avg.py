import librosa
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# Adjust these parameters based on your needs
N_MFCC = 13        # Typically 13-40 coefficients for speech
SILENCE_THRESHOLD = 25  # dB threshold for silence removal
#STEP_SIZES = [[1, 1], [1, 2], [2, 1]]  # DTW step constraints
audio = "GDoh.mp3"
sr = 16000

def compare_all_mfcc_dtw(file, n_mfcc=N_MFCC, top_db=SILENCE_THRESHOLD):
    # Load and process both audio files
    data = np.load("reference_features.npz")
    def process_audio(file):
        y, sr = librosa.load(file, sr=16000)
        y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)

        mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=n_mfcc,
                                    hop_length=160, n_fft=400)

        energy = librosa.feature.rms(y=y_trimmed, hop_length=160)
        min_frames = min(mfcc.shape[1], energy.shape[1])
        mfcc = mfcc[:, :min_frames]
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        energy = energy[:, :min_frames]

        mfcc_features = np.vstack([mfcc, delta, delta2, energy])

        # Normalize (per coefficient)
        mfcc_normalized = StandardScaler().fit_transform(mfcc_features.T).T
        return mfcc_normalized
    
    mfcc = process_audio(file)
    min_cost = 100
    min_key = 0

    group_names = ['doh', 'ray', 'mi', 'fa', 'sol', 'la', 'ti']
    group_dtw = {group: [] for group in group_names}

    for key in data.files:
        item = data[key]

        D, wp = librosa.sequence.dtw(
            X=mfcc, Y=item, 
            metric='cosine',
            step_sizes_sigma=np.array([[1,1], [0,1], [1,0]]),
            weights_add=np.array([1,1,1])
        )

        dtw_cost = D[-1, -1] / len(wp)

        # Figure out the group by matching the prefix (e.g., "doh", "ray")
        for group in group_names:
            if key.startswith(group):
                group_dtw[group].append(dtw_cost)
                break

    # Print average DTW cost per group
    print("\nAverage DTW cost per group:")
    for group in group_names:
        if group_dtw[group]:  # Only if we have data
            avg = np.mean(group_dtw[group])
            print(f"{group}: {avg:.2f}")
            if min_cost > avg:
                min_cost = avg
                min_key = group

    print(f"\nBest one is {min_key}: {min_cost:.2f}")
    return D, wp, mfcc

# Example usage
D, warping_path, mfcc1 = compare_all_mfcc_dtw(audio)

