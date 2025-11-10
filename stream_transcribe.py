"""
Умный голосовой ассистент с активацией по ключевому слову (KWS).
Архитектура как у Яндекс Станции:
1. Постоянное прослушивание фоновым base моделью (быстрая для KWS)
2. При обнаружении ключевого слова - активация записи
3. Voice Activity Detection - запись до конца речи (пауза 2.5 сек)
4. Транскрибация полного высказывания мощной моделью (faster-whisper medium)
"""
import warnings
warnings.filterwarnings("ignore")
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import whisper
import sounddevice as sd
import numpy as np
import queue
import threading
import time
from datetime import datetime

# ============ НАСТРОЙКИ ============
SAMPLE_RATE = 16000

# Настройки KWS (Keyword Spotting)
KWS_KEYWORDS = ["алиса", "привет", "слушай", "эй"]  # Ключевые слова для активации
KWS_CHUNK_DURATION = 1.5  # Уменьшено до 1.5 сек для быстрой реакции
KWS_CHUNK_SIZE = int(SAMPLE_RATE * KWS_CHUNK_DURATION)

# Настройки VAD (Voice Activity Detection)
VAD_SILENCE_DURATION = 2.0  # Уменьшено до 2 сек - быстрее завершает
VAD_SILENCE_THRESHOLD = 250  # Снижен порог - более чувствительная детекция звука
VAD_FRAME_DURATION = 0.5  # Размер фрейма для проверки
VAD_FRAME_SIZE = int(SAMPLE_RATE * VAD_FRAME_DURATION)

# Настройки режима диалога
DIALOG_MODE = True  # Непрерывный режим диалога после активации
DIALOG_TIMEOUT = 10  # Сколько секунд тишины до выхода из диалога (вернуться к KWS)

# Максимальная длительность записи (защита от зависания)
MAX_RECORDING_DURATION = 30  # секунд

# ============ ГЛОБАЛЬНЫЕ ПЕРЕМЕННЫЕ ============
audio_queue = queue.Queue()
is_listening = False  # Флаг активного слушания после триггера
recording_buffer = []  # Буфер для накопления аудио во время записи
dialog_active = False  # Флаг режима диалога (не требует повторной активации)
last_speech_time = None  # Время последней речи для таймаута диалога

# ============ ЗАГРУЗКА МОДЕЛЕЙ ============
print("=" * 80)
print("🚀 УМНЫЙ ГОЛОСОВОЙ АССИСТЕНТ")
print("=" * 80)
print("🔄 Загружаем модели Faster-Whisper...")
print("   Это займёт время при первом запуске (модели будут скачаны)...")
print()

# Проверка доступности CUDA
import torch
cuda_available = torch.cuda.is_available()
if cuda_available:
    print(f"✅ CUDA доступна: {torch.cuda.get_device_name(0)}")
    device = "cuda"
else:
    print("⚠️  CUDA недоступна, использую CPU")
    device = "cpu"

# Base для KWS (быстрая проверка ключевых слов)
print(f"📦 Загружаем BASE модель для детекции ключевых слов ({device.upper()})...")
kws_model = whisper.load_model("base", device=device)
print(f"✅ BASE загружена ({device.upper()})\n")

# Medium для основной транскрибации (оптимальный баланс скорости и качества)
print(f"📦 Загружаем MEDIUM модель для точной транскрибации ({device.upper()})...")
main_model = whisper.load_model("medium", device=device)
print(f"✅ MEDIUM загружена ({device.upper()})\n")

print("=" * 80)
print(f"🎯 Ключевые слова для активации: {', '.join(KWS_KEYWORDS)}")
print(f"🎤 Скажите одно из них, чтобы начать запись")
print(f"💬 Режим диалога: после активации продолжаю слушать без повтора ключевого слова")
print(f"⏸️  Пауза {VAD_SILENCE_DURATION}с между фразами, {DIALOG_TIMEOUT}с для выхода из диалога")
print("🛑 Нажмите Ctrl+C для выхода")
print("=" * 80)
print()

def audio_callback(indata, frames, time_info, status):
    """Колбэк для захвата аудио с микрофона"""
    if status:
        print(f"⚠️  Статус аудио: {status}")
    audio_queue.put(indata.copy())

def is_silence(audio_chunk, threshold=VAD_SILENCE_THRESHOLD):
    """Проверка, является ли фрагмент аудио тишиной"""
    return np.abs(audio_chunk).mean() < threshold

def audio_to_float32(audio_data):
    """Конвертация int16 PCM в float32 для Whisper"""
    return audio_data.flatten().astype(np.float32) / 32768.0

def transcribe_with_model(audio_data, model, language='ru'):
    """Транскрибация аудио с замером времени (openai-whisper)"""
    try:
        audio_float = audio_to_float32(audio_data)
        start_time = time.time()
        
        # openai-whisper возвращает словарь с результатами
        # Агрессивная оптимизация для скорости
        result = model.transcribe(
            audio_float, 
            language=language,
            fp16=True,  # FP16 на GPU
            beam_size=1,  # Greedy декодинг - самое быстрое
            best_of=1,  # Без сравнения вариантов
            temperature=0.0,  # Детерминированный
            condition_on_previous_text=False,  # Не зависит от контекста
            no_speech_threshold=0.6,  # Быстрее отсекает тишину
            logprob_threshold=-1.0,  # Меньше проверок
            compression_ratio_threshold=2.4  # Быстрее отсекает плохие результаты
        )
        
        text = result['text'].strip()
        elapsed = time.time() - start_time
        
        return text, elapsed
    except Exception as e:
        print(f"[ERROR] Ошибка в transcribe_with_model: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return f"[Ошибка: {e}]", 0

def check_for_keyword(text):
    """Проверка наличия ключевого слова в тексте"""
    text_lower = text.lower()
    for keyword in KWS_KEYWORDS:
        if keyword in text_lower:
            return True, keyword
    return False, None

def process_audio():
    """Основной цикл обработки аудио"""
    global is_listening, recording_buffer, dialog_active, last_speech_time
    
    kws_buffer = np.array([], dtype=np.int16)
    silence_frames = 0
    recording_start_time = None
    
    print("👂 Слушаю ключевые слова...\n")
    
    while True:
        try:
            # Получаем аудио из очереди
            chunk = audio_queue.get(timeout=0.1)
            
            # Проверка таймаута диалога
            if dialog_active and last_speech_time:
                if time.time() - last_speech_time > DIALOG_TIMEOUT:
                    print(f"\n⏱️  Таймаут диалога ({DIALOG_TIMEOUT}с тишины)")
                    print("=" * 80)
                    print("👂 Слушаю ключевые слова...\n")
                    dialog_active = False
                    last_speech_time = None
            
            if not is_listening and not dialog_active:
                # ====== РЕЖИМ KWS: Ищем ключевое слово ======
                try:
                    kws_buffer = np.append(kws_buffer, chunk)
                    
                    # Когда накопили достаточно для проверки
                    if len(kws_buffer) >= KWS_CHUNK_SIZE:
                        audio_data = kws_buffer[:KWS_CHUNK_SIZE].reshape(-1, 1)
                        kws_buffer = kws_buffer[int(KWS_CHUNK_SIZE * 0.3):]  # Сдвигаем окно на 30% для лучшего перекрытия
                        
                        # Проверяем только если есть звук (повышен порог)
                        if not is_silence(audio_data, threshold=300):
                            text, elapsed = transcribe_with_model(audio_data, kws_model)
                            
                            # Показываем что распознали (фильтруем мусор)
                            if text and "[Ошибка:" not in text and len(text) > 2 and not text.replace("у", "").replace("У", "").strip() == "":
                                print(f"[KWS: '{text[:50]}']", end="\r")
                            
                            # Проверяем наличие ключевого слова
                            found, keyword = check_for_keyword(text)
                            if found:
                                print(f"\n✨ Обнаружено ключевое слово: '{keyword}'")
                                print(f"🎙️  Активирован режим диалога (говорите всё что нужно)")
                                print("-" * 80)
                                
                                is_listening = True
                                dialog_active = True
                                recording_buffer = [audio_data]
                                recording_start_time = time.time()
                                last_speech_time = time.time()
                                silence_frames = 0
                except Exception as e:
                    print(f"\n❌ Ошибка в режиме KWS: {type(e).__name__}: {e}")
                    import traceback
                    traceback.print_exc()
                    kws_buffer = np.array([], dtype=np.int16)  # Сброс буфера
                    continue
            
            elif dialog_active and not is_listening:
                # ====== РЕЖИМ ОЖИДАНИЯ НОВОЙ ФРАЗЫ В ДИАЛОГЕ ======
                # Ждём когда начнётся речь (повышен порог)
                try:
                    if not is_silence(chunk, threshold=300):
                        print(f"🎙️  Записываю следующую фразу...")
                        print("-" * 80)
                        is_listening = True
                        recording_buffer = [chunk.copy()]
                        recording_start_time = time.time()
                        last_speech_time = time.time()
                        silence_frames = 0
                except Exception as e:
                    print(f"\n❌ Ошибка в режиме ожидания диалога: {type(e).__name__}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            if is_listening:
                # ====== РЕЖИМ ЗАПИСИ: Накапливаем аудио до конца речи ======
                try:
                    # Добавляем в буфер только если есть звук ИЛИ это первые фреймы
                    # (чтобы не пропустить начало речи)
                    if len(recording_buffer) < 10 or not is_silence(chunk, threshold=400):
                        recording_buffer.append(chunk.copy())
                    
                    # Проверяем на тишину каждые VAD_FRAME_SIZE сэмплов
                    total_samples = sum(len(buf) for buf in recording_buffer)
                    
                    if is_silence(chunk):
                        silence_frames += 1
                    else:
                        silence_frames = 0  # Сбрасываем счётчик при обнаружении звука
                        last_speech_time = time.time()  # Обновляем время последней речи
                    
                    # Проверка условий завершения записи
                    silence_duration = (silence_frames * len(chunk)) / SAMPLE_RATE
                    recording_duration = time.time() - recording_start_time
                    
                    # Завершаем запись если:
                    # 1. Тишина достаточно долгая
                    # 2. Или превышен максимальный лимит времени
                    if silence_duration >= VAD_SILENCE_DURATION or recording_duration >= MAX_RECORDING_DURATION:
                        # Объединяем весь буфер
                        full_audio = np.concatenate(recording_buffer)
                        
                        print(f"⏹️  Завершение записи ({recording_duration:.1f} сек)")
                        print(f"🧠 Транскрибирую...\n")
                        
                        # Транскрибация мощной моделью
                        text, elapsed = transcribe_with_model(full_audio, main_model)
                        
                        timestamp = datetime.now().strftime("%H:%M:%S")
                        print(f"📝 [{timestamp}] ({elapsed:.2f}s):")
                        print(f"💬 {text}")
                        print("=" * 80)
                        
                        if DIALOG_MODE and dialog_active:
                            print("👂 Жду следующую фразу (или молчите 10с для выхода)...\n")
                        else:
                            print("👂 Слушаю ключевые слова...\n")
                        
                        # Сброс состояния записи, но сохраняем dialog_active
                        is_listening = False
                        recording_buffer = []
                        silence_frames = 0
                        recording_start_time = None
                except Exception as e:
                    print(f"\n❌ Ошибка в режиме записи: {type(e).__name__}: {e}")
                    import traceback
                    traceback.print_exc()
                    # Полный сброс состояния при ошибке
                    is_listening = False
                    recording_buffer = []
                    silence_frames = 0
                    recording_start_time = None
                    continue
                    
        except queue.Empty:
            continue
        except KeyboardInterrupt:
            print("\n\n👋 Остановка программы...")
            break
        except Exception as e:
            print(f"\n❌ КРИТИЧЕСКАЯ ОШИБКА в process_audio: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            # Полный сброс при критической ошибке
            is_listening = False
            recording_buffer = []
            dialog_active = False
            kws_buffer = np.array([], dtype=np.int16)
            print("\n🔄 Перезапуск цикла обработки...\n")
            print("👂 Слушаю ключевые слова...\n")
            time.sleep(1)  # Небольшая пауза перед перезапуском
            continue

def main():
    # Запускаем поток обработки
    processing_thread = threading.Thread(target=process_audio, daemon=True)
    processing_thread.start()
    
    # Начинаем захват аудио
    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype=np.int16,
            blocksize=int(SAMPLE_RATE * 0.3),  # 300ms блоки
            callback=audio_callback
        ):
            processing_thread.join()
    except KeyboardInterrupt:
        print("\n\n✅ Программа завершена")
    except Exception as e:
        print(f"\n❌ Критическая ошибка в main: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
