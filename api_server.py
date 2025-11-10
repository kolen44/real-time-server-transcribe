"""
API сервер для транскрибации аудио через HTTP
Использует настроенную medium модель Whisper на GPU
"""
import warnings
warnings.filterwarnings("ignore")

from flask import Flask, request, jsonify
from flask_cors import CORS
import whisper
import torch
import numpy as np
import io
import time
from datetime import datetime

app = Flask(__name__)
CORS(app)  # Разрешаем запросы с любых доменов

# ============ ЗАГРУЗКА МОДЕЛИ ============
print("=" * 80)
print("🚀 ЗАПУСК API СЕРВЕРА ТРАНСКРИБАЦИИ")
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

# Загружаем medium модель
print(f"📦 Загружаем MEDIUM модель ({device.upper()})...")
model = whisper.load_model("medium", device=device)
print(f"✅ MEDIUM загружена ({device.upper()})\n")

print("=" * 80)
print("🌐 API сервер готов к работе!")
print("📡 Endpoints:")
print("   POST /transcribe - Транскрибация аудио файла")
print("   GET  /health     - Проверка статуса")
print("=" * 80)
print()

def audio_to_float32(audio_data):
    """Конвертация аудио в float32 для Whisper"""
    # Если это bytes, конвертируем в numpy
    if isinstance(audio_data, bytes):
        audio_data = np.frombuffer(audio_data, dtype=np.int16)
    
    # Конвертируем в float32
    return audio_data.astype(np.float32) / 32768.0

@app.route('/health', methods=['GET'])
def health():
    """Проверка статуса сервера"""
    return jsonify({
        'status': 'ok',
        'model': 'medium',
        'device': device,
        'cuda_available': cuda_available
    })

@app.route('/transcribe', methods=['POST'])
def transcribe():
    """
    Транскрибация аудио файла
    
    Принимает:
    - Файл в формате audio/wav, audio/mp3, etc.
    - Опционально: language (по умолчанию 'ru')
    
    Возвращает JSON:
    {
        "text": "транскрибированный текст",
        "language": "ru",
        "duration": 2.5,
        "timestamp": "2025-11-09 12:34:56"
    }
    """
    try:
        start_time = time.time()
        
        # Проверяем наличие файла
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        audio_file = request.files['audio']
        
        # Получаем язык (по умолчанию русский)
        language = request.form.get('language', 'ru')
        
        # Читаем аудио данные
        audio_bytes = audio_file.read()
        
        print(f"📨 Получен запрос: {len(audio_bytes)} bytes, язык: {language}")
        
        # Whisper может работать напрямую с файлом, но для единообразия конвертируем
        # Сохраняем во временный файл
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = tmp_file.name
        
        # Транскрибация с оптимизацией
        result = model.transcribe(
            tmp_path,
            language=language,
            fp16=True if device == "cuda" else False,
            beam_size=1,  # Greedy декодинг - самое быстрое
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            logprob_threshold=-1.0,
            compression_ratio_threshold=2.4
        )
        
        # Удаляем временный файл
        import os
        os.unlink(tmp_path)
        
        elapsed = time.time() - start_time
        
        response = {
            'text': result['text'].strip(),
            'language': result['language'],
            'duration': round(elapsed, 2),
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        print(f"✅ Обработано за {elapsed:.2f}s: {response['text'][:50]}...")
        
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Запускаем сервер на всех интерфейсах (доступен из сети)
    app.run(
        host='0.0.0.0',  # Слушаем на всех интерфейсах
        port=5000,
        debug=False,
        threaded=True  # Многопоточная обработка запросов
    )
