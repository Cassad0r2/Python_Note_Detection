import librosa
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

# === CONFIGURATION ===
n_mfcc = 13
top_db = 25
hop_length = 160
n_fft = 400

# Replace with paths to your actual audio files
audio_files = {
    # --- W1 ---
    "doh1": "samples/w1_1.mp3",
    "ray1": "samples/w1_2.mp3",
    "mi1": "samples/w1_3.mp3",
    "fa1": "samples/w1_4.mp3",
    "sol1": "samples/w1_5.mp3",
    "la1": "samples/w1_6.mp3",
    "ti1": "samples/w1_7.mp3",

    # --- W2 ---
    "doh2": "samples/w2_1.mp3",
    "ray2": "samples/w2_2.mp3",
    "mi2": "samples/w2_3.mp3",
    "fa2": "samples/w2_4.mp3",
    "sol2": "samples/w2_5.mp3",
    "la2": "samples/w2_6.mp3",
    "ti2": "samples/w2_7.mp3",

    # --- W3 ---
    "doh3": "samples/w3_1.mp3",
    "ray3": "samples/w3_2.mp3",
    "mi3": "samples/w3_3.mp3",
    "fa3": "samples/w3_4.mp3",
    "sol3": "samples/w3_5.mp3",
    "la3": "samples/w3_6.mp3",
    "ti3": "samples/w3_7.mp3",

    # --- W4 (was 12) ---
    "doh4": "samples/w4_1.mp3",
    "ray4": "samples/w4_2.mp3",
    "mi4": "samples/w4_3.mp3",
    "fa4": "samples/w4_4.mp3",
    "sol4": "samples/w4_5.mp3",
    "la4": "samples/w4_6.mp3",
    "ti4": "samples/w4_7.mp3",

    # --- M1 (shifted to 5) ---
    "doh5": "samples/m1_1.mp3",
    "ray5": "samples/m1_2.mp3",
    "mi5": "samples/m1_3.mp3",
    "fa5": "samples/m1_4.mp3",
    "sol5": "samples/m1_5.mp3",
    "la5": "samples/m1_6.mp3",
    "ti5": "samples/m1_7.mp3",

    # --- M2 ---
    "doh6": "samples/m2_1.mp3",
    "ray6": "samples/m2_2.mp3",
    "mi6": "samples/m2_3.mp3",
    "fa6": "samples/m2_4.mp3",
    "sol6": "samples/m2_5.mp3",
    "la6": "samples/m2_6.mp3",
    "ti6": "samples/m2_7.mp3",

    # --- M3 ---
    "doh7": "samples/m3_1.mp3",
    "ray7": "samples/m3_2.mp3",
    "mi7": "samples/m3_3.mp3",
    "fa7": "samples/m3_4.mp3",
    "sol7": "samples/m3_5.mp3",
    "la7": "samples/m3_6.mp3",
    "ti7": "samples/m3_7.mp3",

    # --- M4 ---
    "doh8": "samples/m4_1.mp3",
    "ray8": "samples/m4_2.mp3",
    "mi8": "samples/m4_3.mp3",
    "fa8": "samples/m4_4.mp3",
    "sol8": "samples/m4_5.mp3",
    "la8": "samples/m4_6.mp3",
    "ti8": "samples/m4_7.mp3",

    # --- M5 ---
    "doh9": "samples/m5_1.mp3",
    "ray9": "samples/m5_2.mp3",
    "mi9": "samples/m5_3.mp3",
    "fa9": "samples/m5_4.mp3",
    "sol9": "samples/m5_5.mp3",
    "la9": "samples/m5_6.mp3",
    "ti9": "samples/m5_7.mp3",

    # --- M6 ---
    "doh10": "samples/m6_1.mp3",
    "ray10": "samples/m6_2.mp3",
    "mi10": "samples/m6_3.mp3",
    "fa10": "samples/m6_4.mp3",
    "sol10": "samples/m6_5.mp3",
    "la10": "samples/m6_6.mp3",
    "ti10": "samples/m6_7.mp3",

    # --- M7 ---
    "doh11": "samples/m7_1.mp3",
    "ray11": "samples/m7_2.mp3",
    "mi11": "samples/m7_3.mp3",
    "fa11": "samples/m7_4.mp3",
    "sol11": "samples/m7_5.mp3",
    "la11": "samples/m7_6.mp3",
    "ti11": "samples/m7_7.mp3",

    # --- M8 ---
    "doh12": "samples/m8_1.mp3",
    "ray12": "samples/m8_2.mp3",
    "mi12": "samples/m8_3.mp3",
    "fa12": "samples/m8_4.mp3",
    "sol12": "samples/m8_5.mp3",
    "la12": "samples/m8_6.mp3",
    "ti12": "samples/m8_7.mp3"
}

output_file = "reference_features.npz"

# === FEATURE EXTRACTION FUNCTION ===
def process_audio(file):
    y, sr = librosa.load(file, sr=16000)
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)

    mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=n_mfcc,
                                hop_length=hop_length, n_fft=n_fft)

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

# === MAIN SCRIPT ===
def main():
    features_dict = {}

    for label, filepath in audio_files.items():
        if not os.path.exists(filepath):
            print(f"Warning: File not found: {filepath}")
            continue

        print(f"Processing {label}: {filepath}")
        features = process_audio(filepath)
        features_dict[label] = features

    # Save all features to a .npz file
    np.savez(output_file, **features_dict)
    print(f"\nAll features saved to '{output_file}'.")

if __name__ == "__main__":
    main()
