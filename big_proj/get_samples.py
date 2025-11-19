from gtts import gTTS
import os

tts = gTTS("Tih", lang='en')
tts.save("tts_ti.mp3")
os.system("start tts_ti.mp3")  # or use a converter to get WAV
