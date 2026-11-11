#!/usr/bin/env bash
# Подготовка Ubuntu/Debian x86_64 для CrisperWhisper (CT2, CPU)
# Запуск: bash setup_asr.sh [--with-untrunc]
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_UNTRUNC=false

for arg in "$@"; do
    case "$arg" in
        --with-untrunc) INSTALL_UNTRUNC=true ;;
        -h|--help)
            printf 'Использование: bash %s [--with-untrunc]\n' "$(basename "$0")"
            printf 'Положите скрипт в каталог проекта рядом с transcribe.py.\n'
            exit 0
            ;;
        *) printf 'Неизвестный аргумент: %s\n' "$arg" >&2; exit 2 ;;
    esac
done

trap 'printf "\nОшибка на строке %s. Подготовка не завершена.\n" "$LINENO" >&2' ERR

if ! command -v apt-get >/dev/null 2>&1; then
    echo 'Этот скрипт рассчитан на Ubuntu/Debian с apt-get.' >&2
    exit 1
fi

if [[ "$(uname -m)" != "x86_64" ]]; then
    echo 'CT2 backend CrisperWhisper требует Linux x86_64. Для ARM нужен другой способ установки.' >&2
    exit 1
fi

SUDO=()
if [[ "$EUID" -ne 0 ]]; then
    if ! command -v sudo >/dev/null 2>&1; then
        echo 'Для установки системных пакетов нужен sudo или запуск от root.' >&2
        exit 1
    fi
    SUDO=(sudo)
fi

printf '\n[1/5] Системные зависимости (FFmpeg, Python, библиотеки)\n'
"${SUDO[@]}" apt-get update
"${SUDO[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y \
    ca-certificates \
    python3 python3-pip python3-venv \
    ffmpeg libsndfile1 libgomp1 \
    git curl tmux

if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo 'Нужен Python 3.10 или новее для CrisperWhisper. Установите подходящую версию Python.' >&2
    exit 1
fi

printf '\n[2/5] Виртуальное окружение: %s/.venv\n' "$PROJECT_DIR"
if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
    python3 -m venv "$PROJECT_DIR/.venv"
else
    echo 'Существующее окружение найдено, пересоздавать не будем.'
fi
PY="$PROJECT_DIR/.venv/bin/python"
"$PY" -m pip install --upgrade pip

printf '\n[3/5] PyTorch для CPU\n'
# CPU wheel не притягивает тяжёлые CUDA-пакеты PyTorch.
"$PY" -m pip install 'torch>=2.4' --index-url https://download.pytorch.org/whl/cpu

printf '\n[4/5] CrisperWhisper CT2, конвертер моделей, audioread\n'
# [convert] нужен для первого преобразования скачанной HF-модели в CT2.
"$PY" -m pip install 'crisperwhisper[ct2,convert]' 'audioread'

printf '\n[5/5] Каталоги и проверка установки\n'
mkdir -p "$PROJECT_DIR/audio" "$PROJECT_DIR/results" "$PROJECT_DIR/converted"
"$PY" - <<'PY'
import audioread
import ctranslate2
import torch
from crisperwhisper import CrisperWhisperModel

print('Импорты OK')
print('PyTorch:', torch.__version__)
print('CTranslate2:', ctranslate2.__version__)
print('CrisperWhisper: доступен')
PY
command -v ffmpeg >/dev/null
command -v ffprobe >/dev/null
printf 'FFmpeg: %s\n' "$(command -v ffmpeg)"
printf 'FFprobe: %s\n' "$(command -v ffprobe)"

if [[ "$INSTALL_UNTRUNC" == true ]]; then
    printf '\n[Дополнительно] Установка untrunc для восстановления M4A\n'
    "${SUDO[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y \
        build-essential pkg-config libavformat-dev libavcodec-dev libavutil-dev
    if command -v untrunc >/dev/null 2>&1; then
        echo 'untrunc уже установлен.'
    else
        BUILD_DIR="$(mktemp -d)"
        trap 'rm -rf -- "$BUILD_DIR"' EXIT
        git clone --depth 1 https://github.com/anthwlock/untrunc.git "$BUILD_DIR/untrunc"
        make -C "$BUILD_DIR/untrunc" -j2
        "${SUDO[@]}" install -m 0755 "$BUILD_DIR/untrunc/untrunc" /usr/local/bin/untrunc
        echo 'untrunc установлен: /usr/local/bin/untrunc'
    fi
fi

printf '\nГотово.\n'
printf 'Проект: %s\n' "$PROJECT_DIR"
printf 'Окружение: %s\n' "$PROJECT_DIR/.venv"
if [[ ! -f "$PROJECT_DIR/transcribe.py" ]]; then
    echo 'ВНИМАНИЕ: transcribe.py пока не найден рядом со скриптом.'
fi
printf '\nЗапуск:\n  cd %q\n  source .venv/bin/activate\n  python transcribe.py\n' "$PROJECT_DIR"
printf '\nПримечание: модель будет скачана и сконвертирована при первом запуске.\n'
