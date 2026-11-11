import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
from crisperwhisper import CrisperWhisperModel

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "audio"
OUTPUT_DIR = BASE_DIR / "results"


# Глобальная модель внутри каждого worker-процесса
model = None


def init_worker(num_threads: int):
    global model

    # Не даём каждому экземпляру PyTorch занять все ядра,
    # иначе два процесса будут мешать друг другу.
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(1)

    print(f"Загрузка модели, потоков CPU: {num_threads}")

    model = CrisperWhisperModel(
        "large",
        device="cpu",
        compute_type="int8",
        backend="transformers",
    )


def transcribe_file(audio_path_str: str):
    if model is None:
        raise RuntimeError("Worker model was not initialized")

    audio_path = Path(audio_path_str)
    output_path = OUTPUT_DIR / f"{audio_path.stem}.txt"

    print(f"Начата обработка: {audio_path.name}")

    try:
        clean = model.transcribe(
            audio_path,
            language="ru",
            mode="intended",
            speculative_decoding=False,
        )

        output_path.write_text(
            clean.text,
            encoding="utf-8",
        )

        return audio_path.name, True, str(output_path)

    except (OSError, RuntimeError, ValueError) as exc:
        return audio_path.name, False, f"{type(exc).__name__}: {exc}"


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = list(INPUT_DIR.glob("*.mp3"))

    if not files:
        print("MP3-файлы не найдены")
        raise SystemExit

    # Для large на CPU начинать лучше с 2.
    workers = min(1, len(files))

    cpu_count = os.cpu_count() or 4
    threads_per_worker = max(1, cpu_count // workers)

    print(f"Найдено файлов: {len(files)}")
    print(f"Параллельных процессов: {workers}")
    print(f"Потоков CPU на процесс: {threads_per_worker}")

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=init_worker,
        initargs=(threads_per_worker,),
    ) as executor:
        futures = {executor.submit(transcribe_file, str(file)): file for file in files}

        for future in as_completed(futures):
            name, success, result = future.result()

            if success:
                print(f"✓ {name}")
                print(f"  Расшифровка сохранена: {result}")
            else:
                print(f"✗ {name}")
                print(f"  Ошибка: {result}")
    # Word-level timestamps
    # result = model.transcribe(r"C:\Users\MatashiHa\Downloads\Созвон с Васильевым от 04.08.2026.MP3", language="ru")
    # for w in result.words:
    #     print(f"{w.start:6.2f}-{w.end:6.2f}  {w.word}")

    # Verbatimize: upgrade an existing clean transcript with the
    # disfluencies that are actually in the audio
    # result = model.verbatimize("clip.wav", mode="intended")
