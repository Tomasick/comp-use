# comp-use — Skydive in our home

[English](README.md) | **Русский**

## About

**comp-use** локальный агент на qwen 4 через basalt, который управляет пк через голос аля skydive
Репозиторий: [https://github.com/Tomasick/comp-use](https://github.com/Tomasick/comp-use)



https://github.com/user-attachments/assets/30786ead-e5b3-42a0-abad-0f5565252fdb



**Демо без ускорения (1× real-time)** — без склеек, без монтажа и без пошаговых инструкций.

> **Prompt:** *""Draw a clean diagram of the 4-layer src/ architecture shown on the left in Excalidraw on the right.""*

Ходов: 35 (1× реального времени, без ускорения и склеек)
avg TTFT: 1033 ms
KV-cache hit: 84.4% (317,183 / 375,795 токенов)

---

> **Альфа-версия:** проект поддерживает **Linux (Hyprland / Wayland)** и **Windows 10/11**. Это чистая альфа — по сути вайб-код ради спортивного интереса, чтобы проверить, на что способна локальная видеокарта на 12 GB в реальном computer-use. Не стоит ждать продакшн-качества или идеального кода.

## Основа проекта

Проект построен вокруг двух ключевых решений:

### [Basalt](https://github.com/jesdga95/basalt) *(патченный — обязательно)*
**`comp-use` требует патченный [Basalt](https://github.com/jesdga95/basalt)** (`basalt/patches/0001..0007` поверх апстримного коммита `65ab75e`, лицензия MIT). Стоковый Basalt **не поддерживается** — все fallback-ветки убраны, чтобы весь путь работал на максимальной скорости:
- `--vision resident` + `--vision-max-tokens` (ViT постоянно в VRAM без выселения слотов MoE-экспертов);
- сырые `CSH2` SHM-кадры (`capture_format = "cshm"`) + zero-`stbi` fused CUDA-препроцессинг/patchify + `--vision-unsharp`;
- zero-disk `ENCM` mem-only в `MediaCache` с `media://`-хэндлами;
- обязательный асинхронный пре-энкодинг `POST /v1/vision/encode` (`[basalt].preencode = true`, `media_ms ~0.1 мс` на критическом пути);
- `--prefill-route-prior`, `--stream-all-min` и нативный single-pass `thinking_temperature`;
- ограниченные цепочки действий `>` (`[session].max_chain_steps = 4`, `--max-chain-steps` или `--single-event`).

Сам Basalt и веса модели **не** входят в репозиторий. Склонируй апстрим на `65ab75e`, накати патчи через `./basalt/apply_patches.sh <basalt-dir>`, собери и используй [basalt/basalt_config.json](basalt/basalt_config.json). Подробное описание всех патчей и инструкция по репатчу обновлений: [basalt/PATCHES.md](basalt/PATCHES.md).

## Замеры (RTX 5070 12 GB, Qwen4-35B-A3B, 32K ctx)

| Конфигурация | Avg TTFT | Min TTFT | KV-Cache Hit | Vision-путь |
| --- | --- | --- | --- | --- |
| Стоковый Basalt *(демо выше, 85 ходов)* | `1039 ms` | — | `85.5%` | `BMP` + `vision: dynamic` (через диск) |
| **Патченный Basalt (`0001..0007`) + `cshm` + chains** | **`250–495 ms`** | **`68–80 ms`** | **`93.0–96.5%`** | `CSH2` + `vision: resident` + `POST /v1/vision/encode` (`~0.1 мс` на критическом пути) |

*(Новое демо-видео 1× real-time запишем отдельно; замеры выше сняты на реальных голосовых сессиях на той же RTX 5070 12 GB.)*

### [FlashCUA](https://github.com/Pranjal2041/FlashCUA)
Архитектурная база цикла оркестрации и компактного протокола действий **RIL** (`click!`, `type!`, `key!`, `scroll!`, `drag!`, `done!`) взята из FlashCUA. Этот репозиторий — чистая локальная переработка под **Basalt + Qwen4** для **Linux (Hyprland / Wayland)** и **Windows 10/11**, со своим модульным Python-движком, нативными Rust-мостами (`wayland-bridge`, `windows-bridge`, общий `bridge-core`), опциональным Rust HUD (`comp-use-hud`) и CPU-пайплайном для голоса.

Дополнительная атрибуция сторонних проектов — в [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Модель и железо (на чём снято демо)

| Компонент | Конфигурация |
| --- | --- |
| **VLM** | `Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt` (через Basalt, `kv: nvfp4`, `max-context: 32768`, `media-cache: true`) |
| **GPU** | NVIDIA GeForce RTX 5070 (12 GB VRAM) |
| **CPU** | AMD Ryzen 5 7500F (12 потоков) |
| **RAM** | 32 GB (`30.95 GiB`) |
| **OS / WM** | CachyOS (Linux `7.4.0-5-cachyos`) · Hyprland `0.57.2` (Wayland) *(также поддерживается Windows 10/11)* |
| **STT (опционально)** | CPU-only нативный Rust [TinyASR](https://github.com/dkaraush/tinyasr) (`en-ru-uk`, Silero VAD, `tinylid`, neural EOU, `0 MB` VRAM); опционально CPU ONNX `mmBERT-small` семантический роутер (`0 MB` VRAM) и легаси [GigaAM-v4](https://github.com/salute-developers/GigaAM) (`--with-gigaam`) |

## Установка

### Зависимости

#### Общие (Linux и Windows)
- **Python 3.12+**
- **Rust** (`rustup` / `cargo`) — для сборки `bridge-core`, платформенного моста (`wayland-bridge` или `windows-bridge`), `tinyasr-worker` и `comp-use-hud`.
- **Патченный [Basalt](https://github.com/jesdga95/basalt)** (`65ab75e` + [basalt/patches/](basalt/patches/), см. [basalt/PATCHES.md](basalt/PATCHES.md)) + веса **Qwen4** (`.basalt`) — стоковый Basalt **не поддерживается** (требуются `POST /v1/vision/encode`, `CSH2`, `--vision resident`, `--vision-unsharp`, `--prefill-route-prior` и нативный single-pass `thinking_temperature`).
- *(Опционально, голосовой режим)* веса **TinyASR** (`en-ru-uk.tzf`, `silero_vad.onnx`, опционально `tinylid.bin`) в `stt/models/tinyasr/`.
- *(Опционально, потоковая семантическая нарезка и роутинг целей)* `model_int8.onnx` + `tokenizer.json` в `stt/models/semantic-router/` (или обучение локально через `stt/train/train_router.py`; без весов автоматически откатывается в `committed`).
- *(Опционально, легаси STT)* ONNX-веса **GigaAM-v4** в `stt/models/gigaam-v4-320ms/` (ставится только с `--with-gigaam` / `-WithGigaam`).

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
./install.sh                  # .venv (aiohttp) + wayland-bridge + tinyasr-worker + comp-use-hud
./install.sh --with-semantic  # также поставить CPU ONNX зависимости для семантического роутера
./install.sh --with-gigaam    # также поставить легаси CPU-only GigaAM-v4 + Silero VAD (stt/.venv)
# Дополнительно: --skip-hud | --skip-rust
```

**Windows 10/11 (PowerShell):**

```powershell
.\install.ps1                 # .venv (aiohttp, sounddevice) + windows-bridge.exe + tinyasr-worker.exe + comp-use-hud.exe
.\install.ps1 -WithSemantic   # также поставить CPU ONNX зависимости для семантического роутера
.\install.ps1 -WithGigaam     # также поставить легаси CPU-only GigaAM-v4 + Silero VAD (stt/.venv)
# Дополнительно: -SkipHud | -SkipRust
```

> **Настройка:** укажи пути `[basalt].dir` / `[basalt].config` (или `[basalt].url`) в [config.toml](config.toml).
> Чтобы не тащить локальные пути в git, вынеси только нужные переопределения в `config.local.toml` (он в `.gitignore`) — `./start.sh` и `.\start.ps1` делают **deep-merge** поверх `config.toml` автоматически (переопределяется через `--config <path>`).
> На Windows при необходимости укажи директории с CUDA 13 DLL в `[basalt].extra_path = [...]`.
> Хоткеи вынесены в [keybinds.toml](keybinds.toml) (`[common]` + `[windows]` / `[hyprland]` подбираются по ОС), личные бинды Hyprland кладутся в gitignored `keybinds.local.toml`.
> **Сначала пропатчи Basalt (обязательно):**
> ```bash
> git clone https://github.com/jesdga95/basalt.git ./basalt-src
> git -C ./basalt-src checkout 65ab75e
> ./basalt/apply_patches.sh ./basalt-src
> cmake -S ./basalt-src -B ./basalt-src/build -DCMAKE_BUILD_TYPE=Release && cmake --build ./basalt-src/build -j
> ```
> Укажи путь к патченному Basalt в `config.local.toml` (`[basalt].dir` / `[basalt].config`) и используй шаблон [basalt/basalt_config.json](basalt/basalt_config.json) (`"vision": "resident"`, `"vision-max-tokens": 1024`, `"vision-unsharp": 0.25`, `"prefill-route-prior": 1.0`, `"expert-profile-save": "../.cache/qwen4-cua.prof"`). Подробности и репатч обновлений — в [basalt/PATCHES.md](basalt/PATCHES.md).
> Для голосового режима положи `en-ru-uk.tzf`, `silero_vad.onnx` и опционально `tinylid.bin` в `stt/models/tinyasr/` (меняется через `[stt.tinyasr].model_dir`).
> Если включаешь легаси-бэкенд GigaAM-v4 (`--with-gigaam` / `-WithGigaam`), выставь `backend = "gigaam"` в `[stt]` и положи веса в `stt/models/gigaam-v4-320ms/`.

## Запуск

### Linux (Hyprland / Wayland)

```bash
./start.sh                                 # запуск с параметрами из config.toml (или config.local.toml)
./start.sh --show-config                   # показать эффективный конфиг
./start.sh --look                          # тест захвата экрана и геометрии мониторов
./start.sh --voice --dry-run               # тест CPU TinyASR STT + микрофона без Basalt/HUD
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
.\start.ps1 --voice --dry-run              # тест CPU TinyASR + WASAPI микрофона (auto_convert=True) без Basalt/HUD
.\start.ps1 --chat                         # интерактивный чат (автостарт Basalt с [basalt].extra_path)
.\start.ps1 --voice --hud                  # голосовой режим + Win32 click-through HUD (WDA_EXCLUDEFROMCAPTURE)
.\start.ps1 "Open Notepad and type hello"  # выполнить одну задачу
.\start_hud.ps1                            # отдельный запуск Windows HUD
```

Все настройки по умолчанию собраны в [config.toml](config.toml) (`[app]` вкл. `language = "en" | "ru"`, `[platform]` с `backend = "auto" | "hyprland" | "windows"`, `[desktop]` для `machine` / `keybinds_file` / `keybinds`, `[basalt]`, `[model]`, `[session]` вкл. `capture_format = "cshm"` и `max_chain_steps = 4`, `[hud]`, `[stt]` вкл. опциональные `stop_words` / `correction_words`), любую опцию можно переопределить через флаги CLI.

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
   ↕  http://127.0.0.1:8080 (CSH2 /dev/shm/*.cshm + POST /v1/vision/encode -> media://)
Патченный Basalt (basalt/PATCHES.md · Qwen4-35B-A3B · resident ViT · NVFP4 KV-кэш)
```

- **Нативные координаты (`0..1000 × 0..1000`)** на полном кадре `1536×864` (`48×27` ViT-токенов, точные `16:9`, 0% ресемплинга в Basalt).
- **3-уровневая память KV/image-кэша и превью:** append-only префикс между быстрыми задачами, 3-уровневая деградация картинок (`full -> 512×288 thumb -> collapsed`), VAD screen priming на старте речи, эпохальная компакция каждые 10 картинок, фоновый warmup хвоста и LLM-ребейк, чтобы длинные сессии не тормозили на 12 GB VRAM.
- **Единая структура логов:** сессии пишутся в `runs/<ts>-<mode>/session.json`, `stt.jsonl` и подпапки целей `goals/<NNN>-<slug>/` (`goal.json`, `turns.jsonl`, `trace.jsonl`, `dataset.jsonl`, `frames/`).
- **Политика курсора:** по умолчанию на Hyprland включён `cursor_park = "direct"` (перемещает реальный курсор и сохраняет hover); доступны также режимы `"task"` и `"action"`.
- **Чистый Rust HUD (`native/hud-overlay`):** опциональный CPU-оверлей (`tiny-skia` + `cosmic-text`, 0 MB VRAM) — Wayland layer-shell на Linux и Win32 click-through (`WDA_EXCLUDEFROMCAPTURE`) на Windows — с курсором, статусом и капсулой речи по WebSocket v1.
- **Строго CPU-голосовой пайплайн (`0 MB` VRAM):** основной потоковый STT работает в нативном Rust (`native/tinyasr-worker`: TinyASR `en-ru-uk` + Silero VAD + `tinylid` + neural EOU). Опциональный двуглавый `mmBERT-small` INT8 ONNX роутер (`src/adapters/semantic/`) режет фразы и разделяет цели на CPU (без весов автоматически откатывается в `committed`). Легаси Python-воркер `stt/worker.py` (GigaAM-v4) ставит `CUDA_VISIBLE_DEVICES=""` до импорта `torch`/`onnxruntime`. Аудио работает через `parec` на Linux и WASAPI (`sounddevice`) на Windows.

Подробнее: [ARCHITECTURE.md](ARCHITECTURE.md).

## Проверка качества

```bash
./check.py          # Linux: все 12 гейтов (ruff, basedpyright, vulture, shellcheck, AST/arch guard, конфиги, тесты, rust bridge-core/wayland-bridge/tinyasr-worker/comp-use-hud)
python check.py     # Windows: те же гейты (shellcheck пропускается; проверяется windows-bridge)
./check.py --fix    # автофикс ruff lint/format + повторный прогон
```

## Известные ограничения

- **Windows UIPI:** без прав администратора `windows-bridge.exe` не может отправлять `SendInput` и получать события LL-хуков (`WH_KEYBOARD_LL`/`WH_MOUSE_LL`), когда в фокусе elevated-окно (Диспетчер задач, Admin PowerShell, UAC).

## Лицензия

MIT License — см. [LICENSE](LICENSE).
