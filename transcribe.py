from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os
import subprocess

import torch
from audioread.exceptions import NoBackendError
from crisperwhisper import CrisperWhisperModel


BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "audio"
OUTPUT_DIR = BASE_DIR / "results"
CONVERTED_DIR = BASE_DIR / "converted"

SUPPORTED_EXTENSIONS = {
    ".mp3",
    ".m4a",
    ".wav",
    ".flac",
    ".ogg",
    ".aac",
}

# Эти контейнеры перед CrisperWhisper обязательно преобразуем в WAV.
CONVERT_TO_WAV = {
    ".m4a",
    ".aac",
}

MAX_WORKERS = int(os.getenv("TRANSCRIBE_WORKERS", "1"))

_MODEL: CrisperWhisperModel | None = None


def init_worker(num_threads: int) -> None:
    """Загрузить модель один раз для каждого worker."""
    global _MODEL

    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(1)

    print(
        f"[PID {os.getpid()}] "
        f"Загрузка CrisperWhisper, CPU threads: {num_threads}",
        flush=True,
    )

    _MODEL = CrisperWhisperModel(
        "large",
        device="cuda",
        compute_type="float16",
        backend="ct2",
    )

    print(
        f"[PID {os.getpid()}] Модель загружена",
        flush=True,
    )


def convert_to_wav(audio_path: Path) -> Path:
    """Конвертировать проблемные контейнеры в mono PCM WAV 16 kHz."""
    converted_path = CONVERTED_DIR / f"{audio_path.stem}.wav"

    # Если уже сконвертировали при предыдущем запуске,
    # повторно FFmpeg не запускаем.
    if converted_path.is_file() and converted_path.stat().st_size > 0:
        print(
            f"[PID {os.getpid()}] "
            f"Используется готовый WAV: {converted_path.name}",
            flush=True,
        )
        return converted_path

    print(
        f"[PID {os.getpid()}] "
        f"Конвертация: {audio_path.name} -> {converted_path.name}",
        flush=True,
    )

    process = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(converted_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    if process.returncode != 0:
        stderr = process.stderr.strip()

        raise RuntimeError(
            f"FFmpeg не смог преобразовать {audio_path.name}: "
            f"{stderr or 'неизвестная ошибка'}"
        )

    if not converted_path.is_file():
        raise RuntimeError(
            f"FFmpeg завершился успешно, но файл не создан: "
            f"{converted_path}"
        )

    if converted_path.stat().st_size == 0:
        converted_path.unlink(missing_ok=True)

        raise RuntimeError(
            f"FFmpeg создал пустой WAV для {audio_path.name}"
        )

    print(
        f"[PID {os.getpid()}] "
        f"Конвертация завершена: {converted_path.name}",
        flush=True,
    )

    return converted_path


def prepare_audio(audio_path: Path) -> Path:
    """Подготовить аудио к передаче в CrisperWhisper."""
    if audio_path.suffix.lower() in CONVERT_TO_WAV:
        return convert_to_wav(audio_path)

    return audio_path


def transcribe_file(audio_path_str: str) -> tuple[str, str]:
    """Расшифровать один аудиофайл."""
    audio_path = Path(audio_path_str)

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Файл отсутствует или не является обычным файлом: "
            f"{audio_path}"
        )

    if _MODEL is None:
        raise RuntimeError(
            "CrisperWhisper model was not initialized"
        )

    output_path = OUTPUT_DIR / f"{audio_path.stem}.txt"

    prepared_audio = prepare_audio(audio_path)

    print(
        f"[PID {os.getpid()}] "
        f"Начата обработка: {audio_path.name}",
        flush=True,
    )

    print(
        f"[PID {os.getpid()}] "
        f"В CrisperWhisper передан: {prepared_audio.name}",
        flush=True,
    )

    clean = _MODEL.transcribe(
        prepared_audio,
        language="ru",
        mode="intended",
        speculative_decoding=True,
    )

    output_path.write_text(
        clean.text,
        encoding="utf-8",
    )

    return audio_path.name, str(output_path)


def collect_files() -> list[Path]:
    """Найти все поддерживаемые ещё не обработанные записи."""
    files: list[Path] = []

    audio_files = sorted(
        path
        for path in INPUT_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for audio_path in audio_files:
        output_path = OUTPUT_DIR / f"{audio_path.stem}.txt"

        if output_path.is_file() and output_path.stat().st_size > 0:
            print(
                f"↷ Уже обработан: {audio_path.name}"
            )
            continue

        files.append(audio_path)

    return files


def write_error(
    audio_path: Path,
    exc: BaseException,
) -> None:
    """Записать информацию об ошибке."""
    error_log = OUTPUT_DIR / "errors.log"

    message = (
        f"{audio_path.name}\n"
        f"{type(exc).__name__}: {exc}\n"
        f"{'-' * 80}\n"
    )

    with error_log.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(message)


def main() -> None:
    INPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    CONVERTED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = collect_files()

    if not files:
        print("Нет файлов для обработки.")
        return

    workers = max(
        1,
        min(
            MAX_WORKERS,
            len(files),
        ),
    )

    cpu_count = os.cpu_count() or 4

    threads_per_worker = max(
        1,
        cpu_count // workers,
    )

    print()
    print(f"Каталог аудио: {INPUT_DIR}")
    print(f"Каталог результатов: {OUTPUT_DIR}")
    print(f"Каталог WAV: {CONVERTED_DIR}")
    print(f"Файлов в очереди: {len(files)}")
    print(f"Логических CPU: {cpu_count}")
    print(f"Worker-процессов: {workers}")
    print(
        f"CPU threads на worker: "
        f"{threads_per_worker}"
    )
    print()

    successful = 0
    failed = 0

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=init_worker,
        initargs=(threads_per_worker,),
    ) as executor:
        futures = {
            executor.submit(
                transcribe_file,
                str(audio_path),
            ): audio_path
            for audio_path in files
        }

        for future in as_completed(futures):
            audio_path = futures[future]

            try:
                name, output_path = future.result()

            except (
                NoBackendError,
                OSError,
                RuntimeError,
                ValueError,
            ) as exc:
                failed += 1

                print()
                print(
                    f"✗ Ошибка: {audio_path.name}"
                )
                print(
                    f"  {type(exc).__name__}: {exc}"
                )
                print(
                    "  Файл пропущен, "
                    "обработка продолжается."
                )
                print()

                write_error(
                    audio_path,
                    exc,
                )

                continue

            successful += 1

            print()
            print(f"✓ Готово: {name}")
            print(f"  → {output_path}")
            print()

    print("=" * 80)
    print("Обработка завершена")
    print(f"Успешно: {successful}")
    print(f"Ошибок: {failed}")
    print(
        f"Всего: {successful + failed}"
    )

    if failed:
        print(
            f"Подробности ошибок: "
            f"{OUTPUT_DIR / 'errors.log'}"
        )


if __name__ == "__main__":
    main()