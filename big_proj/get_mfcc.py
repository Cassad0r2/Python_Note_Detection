import librosa
import numpy as np
import matplotlib.pyplot as plt


def extract_mfcc(file_path, n_mfcc=20, sr=22050, top_db=20):
    """
    Extract MFCC features from non-silent portions of audio
    
    Parameters:
        file_path (str): Path to audio file
        n_mfcc (int): Number of MFCC coefficients
        sr (int): Target sample rate
        top_db (float): Silence threshold in dB
    
    Returns:
        np.ndarray: MFCC matrix of shape (n_mfcc, time_frames)
        tuple: (start, end) times of non-silent portion in seconds
    """
    try:
        # Load audio and trim silence
        y, sr = librosa.load(file_path, sr=sr)
        y_trimmed, idx = librosa.effects.trim(y, top_db=top_db)
        
        # Convert sample indices to time
        start_time = librosa.samples_to_time(idx[0], sr=sr)
        end_time = librosa.samples_to_time(idx[1], sr=sr)
        
        # Extract MFCCs from non-silent portion
        mfccs = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=n_mfcc)
        
        return mfccs, (start_time, end_time)
    
    except Exception as e:
        print(f"Error processing file: {e}")
        return None, (0, 0)

# Example usage
if __name__ == "__main__":
    AUDIO_FILE = "Doh.mp3"
    N_MFCC = 10
    SILENCE_THRESHOLD = 25  # Adjust based on your recording (20-30 typical)

    mfcc_features, (start, end) = extract_mfcc(
        AUDIO_FILE, 
        n_mfcc=N_MFCC,
        top_db=SILENCE_THRESHOLD
    )
    
    if mfcc_features is not None:
        print(f"Analyzed audio segment: {start:.2f}s to {end:.2f}s")
        
        # Visualization with actual timestamps
        plt.figure(figsize=(10, 4))
        librosa.display.specshow(mfcc_features,
                                x_axis='time',
                                sr=22050,
                                hop_length=512,
                                x_coords=np.linspace(start, end, num=mfcc_features.shape[1]))
        plt.colorbar()
        plt.title(f'MFCC ({N_MFCC} coefficients)')
        plt.tight_layout()
        plt.show()
        
        # Save features with actual timestamps
        time_points = np.linspace(start, end, num=mfcc_features.shape[1])
        np.savetxt("mfcc_features.csv", 
                 np.column_stack((time_points, mfcc_features.T)),
                 delimiter=",",
                 header="time," + ",".join(f"mfcc_{i}" for i in range(N_MFCC)))
