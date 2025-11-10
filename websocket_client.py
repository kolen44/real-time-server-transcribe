"""
WebSocket клиент для real-time транскрибации
Записывает аудио с микрофона и отправляет чанки на сервер
"""
import asyncio
import websockets
import json
import sounddevice as sd
import numpy as np
import base64
from queue import Queue
import threading

# Параметры
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.5  # Отправляем каждые 0.5 секунды
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

# Очередь для аудио
audio_queue = Queue()
is_recording = True

def audio_callback(indata, frames, time, status):
    """Callback для записи аудио"""
    if status:
        print(f"⚠️  Статус: {status}")
    
    # Конвертируем в int16 и добавляем в очередь
    audio_chunk = (indata[:, 0] * 32767).astype(np.int16)
    audio_queue.put(audio_chunk.tobytes())

async def send_audio(websocket):
    """Отправка аудио на сервер"""
    global is_recording
    
    print("🎙️  Начинаю запись и отправку аудио...")
    print("🛑 Нажмите Ctrl+C для остановки\n")
    
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype='float32',
        blocksize=CHUNK_SIZE,
        callback=audio_callback
    ):
        try:
            while is_recording:
                if not audio_queue.empty():
                    audio_bytes = audio_queue.get()
                    
                    # Отправляем на сервер
                    message = {
                        'type': 'audio',
                        'audio': base64.b64encode(audio_bytes).decode('utf-8')
                    }
                    await websocket.send(json.dumps(message))
                
                await asyncio.sleep(0.01)
        
        except KeyboardInterrupt:
            print("\n🛑 Остановка записи...")
            is_recording = False

async def receive_transcriptions(websocket):
    """Получение транскрипций от сервера"""
    try:
        async for message in websocket:
            data = json.loads(message)
            
            if data['type'] == 'connected':
                print(f"✅ Подключено к серверу")
                print(f"   Модель: {data['model']}")
                print(f"   Устройство: {data['device']}")
                print(f"   Sample rate: {data['sample_rate']}\n")
            
            elif data['type'] == 'transcription':
                final_marker = "🔵" if data['is_final'] else "⚪"
                print(f"{final_marker} {data['text']}")
            
            elif data['type'] == 'error':
                print(f"❌ Ошибка: {data['message']}")
    
    except websockets.exceptions.ConnectionClosed:
        print("🔌 Соединение закрыто")

async def main():
    """Основная функция"""
    global is_recording
    
    print("=" * 80)
    print("🎤 REAL-TIME ТРАНСКРИБАЦИЯ - КЛИЕНТ")
    print("=" * 80)
    print("🔗 Подключаюсь к ws://localhost:8765...\n")
    
    try:
        async with websockets.connect('ws://localhost:8765') as websocket:
            # Запускаем отправку и получение параллельно
            await asyncio.gather(
                send_audio(websocket),
                receive_transcriptions(websocket)
            )
            
            # Отправляем финализацию
            await websocket.send(json.dumps({'type': 'finalize'}))
            
            # Ждём последние результаты
            await asyncio.sleep(2)
    
    except KeyboardInterrupt:
        print("\n👋 Завершение...")
        is_recording = False
    except Exception as e:
        print(f"❌ Ошибка: {e}")

if __name__ == "__main__":
    asyncio.run(main())
