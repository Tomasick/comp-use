# comp-use — Skydive in our home

[English](README.md) | **Русский**

## About

**comp-use** is a local vision-based agent for Windows and Linux that sees your screen and controls your desktop.

Репозиторий: [https://github.com/Tomasick/comp-use](https://github.com/Tomasick/comp-use)

<!-- Перетащи runs/demo_poe2/poe2_demo.mp4 прямо сюда в редакторе README на GitHub, чтобы встроить плеер -->

**Демо без ускорения (1× real-time)** — без склеек, без монтажа и без пошаговых инструкций.

> **Prompt:** *"I want to play Path of Exile 2 with a strong, high-damage league starter build that relies on projectiles. Do some real research across Mobalytics and other PoE2 build sites to find the best 3 starter classes/builds, verify them or find matching showcase videos on YouTube (leaving the best videos/tabs open so I can check them out), and write a clean Markdown summary of your top 3 picks with why they're strong to ~/cua-demo/poe2_starters.md. Keep the summary visible when you're done."*

- **85 автономных ходов** за **2 мин 15 сек** (`135.7 с`)
- **avg TTFT:** `1039 ms` | **KV-cache hit:** `85.5%` (`913,051 / 1,068,309` токенов)
- **Что сделал сам:** поискал на YouTube → изучил тир-лист на Maxroll → отфильтровал стартеры на Mobalytics по `arrow` → оставил открытыми вкладки с видео (`Phoenix`, `Fubgun`, `Realm Gaming TV`) → собрал и вывел `~/cua-demo/poe2_starters.md` рядом с браузером в Kitty.

---

> **Альфа-версия:** проект поддерживает **Linux (Hyprland / Wayland)** и **Windows 10/11**. Это чистая альфа — по сути вайб-код ради спортивного интереса, чтобы проверить, на что способна локальная видеокарта на 12 GB в реальном computer-use. Не стоит ждать продакшн-качества или идеального кода.

## Основа проекта

Проект построен вокруг двух ключевых решений:

### [Basalt](https://github.com/jesdga95/basalt)
Локальный движок инференса VLM, который позволяет гонять 35B MoE-модель (`Qwen4-35B-A3B`) быстро и комфортно на одной видеокарте с 12 GB VRAM. Здесь он работает локально на `http://127.0.0.1:8080` и даёт:
- нативный HTTP/SSE-стриминг с OpenAI-совместимым API;
- `media-cache` и префиксный KV-кэш (`kv: nvfp4`, `prompt-cache-root`, `prompt-cache`), благодаря которому на длинных многошаговых сессиях держится ~85% hit rate;
- прямую загрузку локальных BMP-кадров (кольцевой буфер в `/dev/shm/*.bmp` на Linux или временная директория на Windows) и GBNF-грамматику для стабильного парсинга действий.

Сам Basalt и веса модели **не** входят в репозиторий — они ставятся отдельно (шаблон конфига лежит в [basalt/basalt_config.json](basalt/basalt_config.json)).

### [FlashCUA](https://github.com/Pranjal2041/FlashCUA)
Архитектурная база цикла оркестрации и компактного протокола действий **RIL** (`click!`, `type!`, `key!`, `scroll!`, `drag!`, `done!`) взята из FlashCUA. Этот репозиторий — чистая локальная переработка под **Basalt + Qwen4** для **Linux (Hyprland / Wayland)** и **Windows 10/11**, со своим модульным Python-движком, нативными Rust-мостами (`wayland-bridge`, `windows-bridge`, общий `bridge-core`), опциональным Rust HUD (`comp-use-hud`) и CPU-пайплайном для голоса.

Дополнительная атрибуция сторонних проектов — в [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Модель и железо (на чём снято демо)

| Компонент | Конфигурация |
| --- | --- |
| **VLM** | `Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt` (через Basalt, `kv: nvfp4`, `max-context: 65536`, `media-cache: true`) |
| **GPU** | NVIDIA GeForce RTX 5070 (12 GB VRAM) |
| **CPU** | AMD Ryzen 5 7500F (12 потоков) |
| **RAM** | 32 GB (`30.95 GiB`) |
| **OS / WM** | CachyOS (Linux `7.4.0-5-cachyos`) · Hyprland `0.57.2` (Wayland) *(также поддерживается Windows 10/11)* |
| **STT (опционально)** | CPU-only [GigaAM-v4](https://github.com/salute-developers/GigaAM) ONNX + [Silero VAD](https://github.com/snakers4/silero-vad) (`0 MB` VRAM) |

## Установка

### Зависимости

#### Общие (Linux и Windows)
- **Python 3.12+**
- **Rust** (`rustup` / `cargo`) — для сборки `bridge-core`, платформенного моста (`wayland-bridge` или `windows-bridge`) и `comp-use-hud`.
- Внешний **[Basalt](https://github.com/jesdga95/basalt)** + веса **Qwen4** (`.basalt`).
- *(Опционально, голосовой режим)* ONNX-веса **GigaAM-v4** в `stt/models/gigaam-v4-320ms/`.

#### Linux (Hyprland / Wayland)
- Wayland-композитор с протоколами `zwlr_screencopy_manager_v1`, `zwlr_virtual_pointer_v1`, `zwp_virtual_keyboard_v1` и `zwlr_layer_shell_v1`.
- Доступ к `/dev/input/event*` (пользователь в группе `input`) для глобального fail-safe **Double-Esc**.
- **PipeWire / PulseAudio** (`parec`, например через `pipewire-pulse`) для голосового режима, **`curl`** для проверки `/health` у Basalt, опционально [`uv`](https://docs.astral.sh/uv/) (для быстрой установки и линтеров `./check.py`), **`wl-clipboard`** (`wl-copy`/`wl-paste`) для быстрой вставки и **`ffmpeg`** для прогона `--audio` файлов.

#### Windows 10/11
- **PowerShell** и **[`uv`](https://docs.astral.sh/uv/)** (нужен для `install.ps1`).
- **Visual Studio C++ Build Tools** (MSVC workload) — чтобы Cargo мог собрать `windows-bridge.exe` и `comp-use-hud.exe`.
- *(Опционально)* папки с **CUDA 13 DLL** в `[basalt].extra_path`, если `basalt.exe` не находит их при автозапуске.

### Команды установки

```bash
git clone https://github.com/Tomasick/comp-use.git
cd comp-use
```

**Linux (Hyprland / Wayland):**

```bash
./install.sh               # .venv (aiohttp) + Rust-бинарники + CPU-only STT (stt/.venv)
./install.sh --skip-stt    # пропустить установку CPU-only GigaAM-v4 + Silero VAD
# Дополнительно: --skip-hud | --skip-rust
```

**Windows 10/11 (PowerShell):**

```powershell
.\install.ps1              # .venv (aiohttp, sounddevice) + windows-bridge.exe + comp-use-hud.exe + CPU-only STT
.\install.ps1 -SkipStt     # пропустить установку CPU-only GigaAM-v4 + Silero VAD
# Дополнительно: -SkipHud | -SkipRust
```

> **Настройка:** укажи пути `[basalt].dir` / `[basalt].config` (или `[basalt].url`) в [config.toml](config.toml).
> Чтобы не тащить локальные пути в git, можно создать `config.local.toml` (он в `.gitignore`) — `./start.sh` и `.\start.ps1` подхватывают его автоматически (переопределяется через `--config <path>`).
> На Windows при необходимости укажи директории с CUDA 13 DLL в `[basalt].extra_path = [...]`.
> Для сохранения профиля MoE expert-cache между перезапусками Basalt добавь `"expert-profile-save": "/path/to/qwen4-cua.prof"` в свой `basalt_config.json` (убедившись, что родительская папка существует).
> Для голосового режима положи ONNX-веса `gigaam-v4-320ms` в `stt/models/gigaam-v4-320ms/` (меняется через `[stt].model_dir`).

## Запуск

### Linux (Hyprland / Wayland)

```bash
./start.sh                                 # запуск с параметрами из config.toml (или config.local.toml)
./start.sh --show-config                   # показать эффективный конфиг
./start.sh --look                          # тест захвата экрана и геометрии мониторов
./start.sh --voice --dry-run               # тест CPU GigaAM-v4 STT + микрофона без Basalt/HUD
./start.sh --chat --monitor DP-1           # текстовый чат (общая KV-сессия)
./start.sh --voice --monitor DP-1 --hud    # голосовой режим + Rust HUD-оверлей
./start.sh "Open terminal and run htop"    # выполнить одну задачу
./start_hud.sh                             # запустить Rust HUD-оверлей отдельно
```

### Быстрый старт на Windows 10/11

```powershell
.\start.ps1                                # запуск с параметрами из config.toml (или config.local.toml)
.\start.ps1 --show-config                  # показать итоговый конфиг
.\start.ps1 --look                         # тест захвата DXGI/GDI и геометрии (scale=1.0, реальный DPI в dpi_scale)
.\start.ps1 --voice --dry-run              # тест CPU GigaAM-v4 + WASAPI микрофона (auto_convert=True) без Basalt/HUD
.\start.ps1 --chat                         # интерактивный чат (автостарт Basalt с [basalt].extra_path)
.\start.ps1 --voice --hud                  # голосовой режим + Win32 click-through HUD (WDA_EXCLUDEFROMCAPTURE)
.\start.ps1 "Open Notepad and type hello"  # выполнить одну задачу
.\start_hud.ps1                            # отдельный запуск Windows HUD
```

Все настройки по умолчанию собраны в [config.toml](config.toml) (`[app]` вкл. `language = "en" | "ru"`, `[platform]` с `backend = "auto" | "hyprland" | "windows"`, `[desktop]` для описания `machine` / `keybinds`, `[basalt]`, `[model]`, `[session]`, `[hud]`, `[stt]` вкл. опциональные `stop_words` / `correction_words`), любую опцию можно переопределить через флаги CLI.

### Управление и безопасность

- **Double-Esc (`2× Esc` за 450 мс):** мгновенная глобальная остановка со сбросом всех зажатых клавиш и кнопок — через `evdev` на Linux (виртуальная клавиатура агента игнорируется) и LL-хуки (`WH_KEYBOARD_LL` / `WH_MOUSE_LL`) на Windows.
- **Голосовой barge-in:** фразы `stop`, `cancel`, `стоп`, `отмена`, `хватит`, `стой` сразу прерывают задачу.
- **Сброс сессии:** `/reset` в чате или `new session` / `reset session` / `новая сессия` голосом.

## Как это устроено

Всё крутится локально через прямой IPC и кольцевой буфер BMP-кадров:

```text
Linux: Hyprland / Wayland (zwlr_screencopy + virtual input + evdev)
Windows: DXGI/GDI + SendInput + WH_KEYBOARD_LL / WH_MOUSE_LL
   ↕
native/wayland-bridge  |  native/windows-bridge  (общий native/bridge-core)
   ↕  NDJSON IPC (Unix-сокет на Linux, loopback TCP + auth на Windows)
src/ (4 строго разделённых слоя на Python)
   ├─ core     (слой 0): RIL-парсер, координаты 0..1000, GBNF, промпт, 3-уровневая память
   ├─ adapters (слой 1): async HTTP/SSE клиент Basalt, desktop IPC, аудио (parec/WASAPI), CPU STT
   ├─ engine   (слой 2): цикл AgentSession, история KV/image-кэша, компакция и ребейк
   └─ app      (слой 3): загрузчик config.toml, CLI (run/chat/voice/look), WS-сервер HUD
   ↕  http://127.0.0.1:8080 (передаёт пути к локальным BMP-файлам напрямую)
Basalt (Qwen4-35B-A3B, 1536×864 = 1296 ViT-токенов, NVFP4 KV-кэш)
```

- **Нативные координаты (`0..1000 × 0..1000`)** на полном кадре `1536×864` (`48×27` ViT-токенов, 0% ресемплинга в Basalt).
- **3-уровневая память KV/image-кэша:** append-only префикс между быстрыми задачами, эпохальная компакция каждые 10 картинок, фоновый warmup хвоста и LLM-ребейк, чтобы длинные сессии не тормозили на 12 GB VRAM.
- **Чистый Rust HUD (`native/hud-overlay`):** опциональный CPU-оверлей (`tiny-skia` + `cosmic-text`, 0 MB VRAM) — Wayland layer-shell на Linux и Win32 click-through (`WDA_EXCLUDEFROMCAPTURE`) на Windows — с курсором, статусом и капсулой речи по WebSocket v1.
- **Строго CPU STT (`stt/worker.py`):** `CUDA_VISIBLE_DEVICES=""` ставится до импорта `torch`/`onnxruntime`, чтобы вся память 12 GB VRAM оставалась под Basalt. Аудио работает через `parec` на Linux и WASAPI (`sounddevice`) на Windows.

Подробнее: [ARCHITECTURE.md](ARCHITECTURE.md).

## Проверка качества

```bash
./check.py          # Linux: все 11 гейтов (ruff, basedpyright, vulture, shellcheck, AST/arch guard, конфиги, тесты, rust bridge-core/wayland-bridge/comp-use-hud)
python check.py     # Windows: те же гейты (shellcheck пропускается; проверяется windows-bridge)
./check.py --fix    # автофикс ruff lint/format + повторный прогон
```

## Известные ограничения

- `native/wayland-bridge` сейчас возвращает пользовательский курсор сразу после каждого клика (`restore_user_cursor()`), что может мешать hover-чувствительным приложениям вроде Blender (хоткеи в 3D Viewport, контекстные меню ПКМ и выделение объектов).
- **Windows UIPI:** без прав администратора `windows-bridge.exe` не может отправлять `SendInput` и получать события LL-хуков (`WH_KEYBOARD_LL`/`WH_MOUSE_LL`), когда в фокусе elevated-окно (Диспетчер задач, Admin PowerShell, UAC).

## Лицензия

MIT License — см. [LICENSE](LICENSE).
