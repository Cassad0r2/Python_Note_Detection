import pyaudio
import wave
import threading
import queue
import time

# Audio configuration
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 44100
CHUNK = 1024
MAX_QUEUE_SIZE = 20  # Prevent unlimited memory growth

# Initialize PyAudio
audio = pyaudio.PyAudio()

# Create thread-safe queue and stop event
audio_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
stop_event = threading.Event()

def record_audio():
    """Thread for recording audio and adding to queue"""
    stream = audio.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK
    )
    
    print("Recording started... Press Enter to stop")
    while not stop_event.is_set():
        try:
            data = stream.read(CHUNK, exception_on_overflow=False)
            audio_queue.put(data)
        except IOError as e:
            print(f"Input overflow: {e}")
    
    stream.stop_stream()
    stream.close()
    print("Recording stopped")

def process_audio():
    """Thread for processing audio from queue"""
    with wave.open("output.mp3", 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(audio.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        
        while not (stop_event.is_set() and audio_queue.empty()):
            try:
                data = audio_queue.get(timeout=0.5)
                wf.writeframes(data)
                audio_queue.task_done()
            except queue.Empty:
                continue
    
    print("Audio processing complete")

def stop_recording():
    """Wait for user input to stop recording"""
    input("Press Enter to stop recording...\n")
    stop_event.set()

if __name__ == "__main__":
    # Start threads
    record_thread = threading.Thread(target=record_audio)
    process_thread = threading.Thread(target=process_audio)
    stop_thread = threading.Thread(target=stop_recording)

    record_thread.start()
    process_thread.start()
    stop_thread.start()

    # Wait for threads to finish
    record_thread.join()
    process_thread.join()
    stop_thread.join()

    audio.terminate()
