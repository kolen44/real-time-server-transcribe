"""
WebSocket сервер для real-time потоковой транскрибации
Клиент отправляет аудио чанки, сервер возвращает транскрипцию в реальном времени
"""
import warnings
warnings.filterwarnings("ignore")

import asyncio
import websockets
import json
import whisper
import torch
import numpy as np
from datetime import datetime
import base64

# ============ ЗАГРУЗКА МОДЕЛИ ============
print("=" * 80)
print("🚀 ЗАПУСК WEBSOCKET СЕРВЕРА REAL-TIME ТРАНСКРИБАЦИИ")
print("=" * 80)
print("🔄 Загружаем модель Whisper...")

# Проверка CUDA
cuda_available = torch.cuda.is_available()
if cuda_available:
    print(f"✅ CUDA доступна: {torch.cuda.get_device_name(0)}")
    device = "cuda"
else:
    print("⚠️  CUDA недоступна, использую CPU")
    device = "cpu"

# Загружаем base модель для real-time (быстрая)
print(f"📦 Загружаем BASE модель ({device.upper()})...")
model = whisper.load_model("base", device=device)
print(f"✅ BASE загружена ({device.upper()})\n")

print("=" * 80)
print("🌐 WebSocket сервер готов!")
print("📡 ws://0.0.0.0:8765")
print("=" * 80)
print()

# Параметры
SAMPLE_RATE = 16000
CHUNK_DURATION = 2  # Транскрибируем каждые 2 секунды
CHUNK_SIZE = SAMPLE_RATE * CHUNK_DURATION

def audio_to_float32(audio_data):
    """Конвертация аудио в float32 для Whisper"""
    if isinstance(audio_data, bytes):
        audio_data = np.frombuffer(audio_data, dtype=np.int16)
    return audio_data.astype(np.float32) / 32768.0

async def handle_client(websocket, path):
    """Обработка подключения клиента"""
    client_id = id(websocket)
    print(f"🔌 Клиент подключился: {client_id}")
    
    audio_buffer = np.array([], dtype=np.int16)
    
    try:
        # Отправляем приветствие
        await websocket.send(json.dumps({
            'type': 'connected',
            'message': 'Real-time transcription server ready',
            'sample_rate': SAMPLE_RATE,
            'model': 'base',
            'device': device
        }))
        
        async for message in websocket:
            try:
                # Парсим сообщение
                data = json.loads(message)
                
                if data['type'] == 'audio':
                    # Получаем аудио (base64 encoded)
                    audio_bytes = base64.b64decode(data['audio'])
                    audio_chunk = np.frombuffer(audio_bytes, dtype=np.int16)
                    
                    # Добавляем в буфер
                    audio_buffer = np.append(audio_buffer, audio_chunk)
                    
                    # Когда накопили достаточно - транскрибируем
                    if len(audio_buffer) >= CHUNK_SIZE:
                        # Берём chunk для обработки
                        process_audio = audio_buffer[:CHUNK_SIZE]
                        audio_buffer = audio_buffer[CHUNK_SIZE//2:]  # Оставляем 50% перекрытие
                        
                        # Транскрибируем
                        audio_float = audio_to_float32(process_audio)
                        
                        result = model.transcribe(
                            audio_float,
                            language='ru',
                            fp16=True if device == "cuda" else False,
                            beam_size=1,
                            temperature=0.0,
                            condition_on_previous_text=False,
                            no_speech_threshold=0.6
                        )
                        
                        text = result['text'].strip()
                        
                        # Отправляем результат
                        if text:
                            response = {
                                'type': 'transcription',
                                'text': text,
                                'timestamp': datetime.now().isoformat(),
                                'is_final': False  # Промежуточный результат
                            }
                            await websocket.send(json.dumps(response))
                            print(f"📝 [{client_id}] {text}")
                
                elif data['type'] == 'finalize':
                    # Клиент закончил отправку - обрабатываем остатки
                    if len(audio_buffer) > SAMPLE_RATE // 2:  # Минимум 0.5 сек
                        audio_float = audio_to_float32(audio_buffer)
                        
                        result = model.transcribe(
                            audio_float,
                            language='ru',
                            fp16=True if device == "cuda" else False,
                            beam_size=1,
                            temperature=0.0
                        )
                        
                        text = result['text'].strip()
                        
                        if text:
                            response = {
                                'type': 'transcription',
                                'text': text,
                                'timestamp': datetime.now().isoformat(),
                                'is_final': True  # Финальный результат
                            }
                            await websocket.send(json.dumps(response))
                            print(f"✅ [{client_id}] FINAL: {text}")
                    
                    # Очищаем буфер
                    audio_buffer = np.array([], dtype=np.int16)
                
            except json.JSONDecodeError:
                await websocket.send(json.dumps({
                    'type': 'error',
                    'message': 'Invalid JSON'
                }))
            except Exception as e:
                print(f"❌ Ошибка обработки: {e}")
                await websocket.send(json.dumps({
                    'type': 'error',
                    'message': str(e)
                }))
    
    except websockets.exceptions.ConnectionClosed:
        print(f"🔌 Клиент отключился: {client_id}")
    except Exception as e:
        print(f"❌ Ошибка: {e}")
    finally:
        print(f"👋 Сессия завершена: {client_id}")

async def main():
    """Запуск WebSocket сервера"""
    server = await websockets.serve(
        handle_client,
        "0.0.0.0",  # Слушаем на всех интерфейсах
        8765,
        ping_interval=20,
        ping_timeout=20,
        max_size=10 * 1024 * 1024  # 10MB max message size
    )
    
    print("🎧 Ожидаю подключений...")
    await server.wait_closed()

if __name__ == "__main__":
    asyncio.run(main())
