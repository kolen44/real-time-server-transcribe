"""
Пример клиента для тестирования API сервера транскрибации
"""
import requests
import sounddevice as sd
import numpy as np
import wave
import io

# Адрес сервера (измени на IP твоего компа если запрос с другого компа)
SERVER_URL = "http://localhost:5000"

def record_audio(duration=5, sample_rate=16000):
    """Записать аудио с микрофона"""
    print(f"🎙️  Записываю {duration} секунд...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype=np.int16)
    sd.wait()
    print("✅ Запись завершена")
    return audio, sample_rate

def audio_to_wav_bytes(audio, sample_rate):
    """Конвертировать numpy массив в WAV bytes"""
    byte_io = io.BytesIO()
    with wave.open(byte_io, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio.tobytes())
    return byte_io.getvalue()

def test_health():
    """Проверить статус сервера"""
    print("\n🔍 Проверяю статус сервера...")
    try:
        response = requests.get(f"{SERVER_URL}/health")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Сервер работает!")
            print(f"   Модель: {data['model']}")
            print(f"   Устройство: {data['device']}")
            print(f"   CUDA: {data['cuda_available']}")
            return True
        else:
            print(f"❌ Ошибка: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Не удалось подключиться к серверу: {e}")
        return False

def transcribe_audio(audio_bytes, language='ru'):
    """Отправить аудио на транскрибацию"""
    print(f"\n📤 Отправляю аудио на сервер...")
    
    files = {'audio': ('audio.wav', audio_bytes, 'audio/wav')}
    data = {'language': language}
    
    try:
        response = requests.post(f"{SERVER_URL}/transcribe", files=files, data=data)
        
        if response.status_code == 200:
            result = response.json()
            print(f"\n✅ Результат:")
            print(f"   Текст: {result['text']}")
            print(f"   Язык: {result['language']}")
            print(f"   Время обработки: {result['duration']}s")
            print(f"   Timestamp: {result['timestamp']}")
            return result
        else:
            print(f"❌ Ошибка: {response.status_code}")
            print(f"   {response.text}")
            return None
    except Exception as e:
        print(f"❌ Ошибка при отправке: {e}")
        return None

if __name__ == "__main__":
    print("=" * 80)
    print("🎤 КЛИЕНТ API ТРАНСКРИБАЦИИ")
    print("=" * 80)
    
    # Проверяем сервер
    if not test_health():
        print("\n❌ Сервер недоступен. Запусти: python api_server.py")
        exit(1)
    
    # Записываем аудио
    audio, sample_rate = record_audio(duration=5)
    
    # Конвертируем в WAV
    wav_bytes = audio_to_wav_bytes(audio, sample_rate)
    
    # Отправляем на транскрибацию
    transcribe_audio(wav_bytes, language='ru')
