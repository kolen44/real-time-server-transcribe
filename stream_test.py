import asyncio
import json
import numpy as np
import sounddevice as sd
from aiortc import RTCPeerConnection, MediaStreamTrack, RTCSessionDescription
from aiortc.contrib.signaling import BYE
import websockets

# Настройки
RATE = 16000
CHUNK = 1024
SERVER_URL = "ws://localhost:8000/v1/realtime"

# Класс для захвата аудио с микрофона
class MicrophoneStreamTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self):
        super().__init__()
        self.stream = sd.InputStream(
            samplerate=RATE, channels=1, dtype="int16", blocksize=CHUNK
        )
        self.stream.start()

    async def recv(self):
        data, overflowed = self.stream.read(CHUNK)
        audio_frame = np.array(data, dtype=np.int16).tobytes()
        from av import AudioFrame
        frame = AudioFrame.from_ndarray(np.frombuffer(audio_frame, np.int16).reshape(-1,1), format="s16", layout="mono")
        frame.sample_rate = RATE
        return frame

async def run():
    async with websockets.connect(SERVER_URL) as ws:
        print("🎙 Подключено к Speaches, начинаем говорить...")
        while True:
            # читаем микрофон
            data, _ = sd.rec(CHUNK, samplerate=RATE, channels=1, dtype="int16"), None
            sd.wait()
            await ws.send(data.tobytes())

            # получаем расшифровку от сервера
            try:
                message = await asyncio.wait_for(ws.recv(), timeout=0.1)
                if message:
                    resp = json.loads(message)
                    if "text" in resp:
                        print("🧠", resp["text"])
            except asyncio.TimeoutError:
                pass

asyncio.run(run())
