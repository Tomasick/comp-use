# ARCHITECTURE.md — Архитектура comp-use

Этот документ описывает текущую архитектуру, протоколы и ключевые инварианты проекта.

## Общая схема

```mermaid
flowchart LR
    subgraph L3["Слой 3: src/app"]
        CLI["cli.py (run / chat / voice / look)"]
        VO["voice.py (VoiceController)"]
        RL["runlog.py (run.json + turns.jsonl)"]
    end

    subgraph L2["Слой 2: src/engine"]
        SE["session.py (AgentSession)"]
        HI["history.py (ConversationHistory)"]
        RE["reasoning.py (think history/compress)"]
        ME["memory_rebake.py (3-level memory)"]
        PA["pacer.py (PacingProfile + ActionPacer)"]
    end

    subgraph L1["Слой 1: src/adapters"]
        BA["basalt.py (HTTP/1.1 keep-alive + SSE)"]
        DE["desktop/ (unix + tcp + factory)"]
        AU["audio/ (parec + WASAPI)"]
        ST["stt/ + stt_router.py (TinyASR / GigaAM)"]
        SM["semantic/ (CPU ONNX mmBERT-small)"]
    end

    subgraph L0["Слой 0: src/core (Python stdlib)"]
        TY["types.py + semantic_types.py"]
        CO["coords.py (norm 0..1000 <-> 1536x864)"]
        RI["ril_reader.py + ril_program.py"]
        GR["grammar.py + prompt.py"]
        MC["memory.py + memory_distill.py"]
    end

    subgraph NATIVE["native/wayland-bridge (Rust)"]
        SC["capture.rs: wlr-screencopy + wl_shm"]
        BM["bmp.rs: bilinear full-bleed -> /dev/shm"]
        PT["pointer.rs: wlr-virtual-pointer"]
        KB["keyboard.rs: zwp-virtual-keyboard (US+RU)"]
        HY["hyprland.rs: .socket.sock (Lua)"]
        FS["failsafe.rs: evdev Double-Esc"]
    end

    STT["native/tinyasr-worker (CPU TinyASR + VAD; legacy: stt/worker.py)"]
    SHM[("/dev/shm/comp-use-bridge-<pid>/frame_XX.cshm")]
    BASALT["Patched Basalt 127.0.0.1:8080 (basalt/PATCHES.md · resident ViT)"]

    CLI --> SE
    VO --> SE
    CLI --> RL
    SE --> HI
    SE --> BA
    SE --> DE
    VO --> ST
    ST <-->|"stdin PCM / stdout NDJSON"| STT
    ST <-->|"CPU ONNX (0 VRAM)"| SM
    DE <-->|"Unix socket / TCP NDJSON (<0.1 ms)"| NATIVE
    SC --> BM --> SHM
    SHM -.->|"CSH2 /dev/shm/*.cshm + /v1/vision/encode -> media://"| BASALT
    BA <-->|"HTTP/SSE (x-session-conversations: 1)"| BASALT
    L3 --> L2 --> L1 --> L0
```

## Инвентарь модулей

### Слой 0 — `src/core/` (чистый Python stdlib, 0 внешних зависимостей)
| Файл | Назначение |
| --- | --- |
| `types.py` | Frozen slotted модели: `MonitorGeometry`, `LetterboxSpec`, `LogicalPoint`, `RilEvent`/`RilText`/`RilBad`, `HarnessConfig` (`reasoning_budget_tokens = 128`, `temperature = 0.1`, `thinking_temperature = 0.6`, `dynamic_thinking = True`) |
| `semantic_types.py` | Типы и нормализатор семантического роутера (`GoalStatus`, `RouteDecision`, `SplitResult`, `RouteResult`, `normalize_split_words()`) |
| `coords.py` | `COORD_MAX = 1000`, `compute_letterbox()`, `model_to_logical()`, `logical_to_model()`, `validate_step_coords()`, `check_pointer_ready()` |
| `memory.py` | Модели 3-уровневой памяти (`BakedMemoryState`, `MemoryLedger`, `BakedEpisode`), санитизация и детерминированный `prefilter_hot_tail()` (фрагменты `type!"..."`, `No-effect actions:`, `Errors:`, `;note!`) |
| `memory_distill.py` | Промпт дистиллятора, парсер JSON-патча и слияние/тримминг леджера и эпизодов |
| `ril_keys.py` | Таблицы и валидация клавиш (`MODIFIERS`, `SPECIAL_KEYS`, `KEY_CHAR_ALIASES`, `resolve_char()`, `is_valid_key()`) |
| `ril_reader.py` | Потоковый `RilReader` (атомарная эмиссия `RilText` по закрывающей `"`) и `validate_step()` |
| `ril_normalize.py` | Монотонный fallback-нормализатор `ProgramNormalizer` для `--no-grammar` |
| `ril_program.py` | `extract_program()` (линейный fast-path для GBNF `«...»`), `classify_closing()`, `extract_ending()` |
| `grammar.py` | UTF-8-совместимая GBNF-грамматика под Basalt (`build_grammar(enabled=...)`) |
| `prompt.py` | Системный промпт Qwen4 + Hyprland под нативную шкалу `0..1000 × 0..1000` |
| `hud_protocol.py` | Чистые модели событий WS v1 (`HudEvent`, `HudStepEvent` с `scroll_dir`) и `event_to_dict()` |
| `loop_filter.py` | Суффиксный детектор и санитайзер зацикливаний (`detect_repetition_loop()`, `sanitize_loop_reply()`) |
| `png.py` | Lossless stdlib-энкодер 24-bit BGR BMP → RGB PNG для датасета |
| `tts_text.py` | Потоковый `TtsChunker` и чистый stdlib-нормализатор русских чисел/процентов/времени/тегов (`normalize_for_tts()`) |
| `trace.py` | `mono_ns()`, `TurnTrace`, `summarize_turn()`, `format_live_trace()` |

### Слой 1 — `src/adapters/`
| Файл | Назначение |
| --- | --- |
| `basalt_proto.py` | `BasaltError`, `BasaltRequestOptions`, `BasaltDelta`, `PreencodedMedia`, `parse_preencode_response()`, `parse_sse_line()`, `build_chat_payload()`, `event_to_delta()` |
| `basalt.py` | Прямой async HTTP/1.1 keep-alive + SSE клиент к Basalt (`BasaltClient`, вкл. `preencode_image()` для `POST /v1/vision/encode`) |
| `basalt_log.py` | Read-only tailer `engine.log` (`BasaltEngineLogTailer`) и `TCP_NODELAY` |
| `desktop/` | Кроссплатформенный адаптер десктоп-моста (`types.py`, `transport.py`, `unix_client.py`, `tcp_client.py`, `adapter.py`, `factory.py`) |
| `audio/` | Источники микрофона: `parec`/`ffmpeg` (`subprocess_source.py`) и Windows WASAPI (`windows_wasapi.py`) |
| `stt/` | Реестр подключаемых STT-бэкендов (`registry.py`, `base.py`, `runner.py`, `backends/tinyasr.py`, `backends/gigaam.py`) |
| `semantic/` | Опциональный CPU INT8 ONNX роутер (`config.py`, `onnx_predictor.py`, `async_worker.py` — 0 MB VRAM, graceful fallback в `committed`) |
| `stt_text.py` | `Stabilizer`, `BargeInDetector` (с защитой предлогов `на`/`on`/`to`), `is_noise_utterance()`, `norm_word()` |
| `stt_stream.py` | `ClauseChunker`, `classify_speech_intent()`, `SttLogger` (вкл. `open`/`tail` частичных текстов и `goal_route`) |
| `stt_router.py` | `STTRouter` — потоковая маршрутизация NDJSON-событий в barge-in, `AsyncSemanticWorker`, выравнивание ревизий и интенты |
| `tts/` | Опциональный CPU-only TTS (`config.py`, `ov_ffi.py` C99 ABI `libomnivoice.so`, `ov_worker.py` NDJSON воркер с `.ovref` кэшем, `worker_client.py`, `http_client.py`, `player.py` `pw-play`/`paplay`, `service.py`, `bench.py`) |
| `perfetto.py` | Экспорт `trace.jsonl` в Chrome/Perfetto Trace Event JSON (`export_perfetto()`) |

### Слой 2 — `src/engine/`
| Файл | Назначение |
| --- | --- |
| `history_models.py` | `HistoryTurn` (`image_tier`: `full` / `thumb` / `collapsed`), `HistoryBudget` (`for_context()`), `SHM_RING_LIMIT = 96`, оценщики токенов |
| `history_compact.py` | Чистая 3-уровневая компакция (`full -> thumb 512x288 (144 tok) -> collapsed`), чистка `<think>` и эвикция |
| `history.py` | `ConversationHistory` (append-only префикс, 3-ступенчатый эпохальный компакт с гистерезисом) |
| `voice_prime.py` | `VoiceScreenPrimer` — спекулятивный захват и прогрев `media-cache`/KV (`max_tokens=1`) на `VAD speech_start` в idle |
| `preencode.py` | `FramePreencoder`, `SettleRequest`, `settle_next_frame()`, `build_session_helpers()` — фоновый пре-энкодинг кадров через `POST /v1/vision/encode` |
| `chain_gate.py` | Межшаговый `focus-gate` (`strict_opener`, `soft_focus`, `direct`) и защита `chain-abort` при отсутствии UI-отклика внутри цепочки `>` |
| `turn_stream.py` | Producer/Consumer на `asyncio.Queue`: непрерывное чтение SSE до `[DONE]` параллельно с исполнением шагов и ранним фоновым `bg_settle` |
| `reasoning.py` | `BASALT_WRAP_UP`, `strip_wrap_up()`, Cyrillic-aware `estimate_tokens()`, `compress_reasoning()`, `prepare_turn_reasoning()` (отбрасывает обрезанный по бюджету `BASALT_WRAP_UP` при коммите) |
| `ports.py` | `DesktopPort`, `InferencePort`, `SessionHooks`, `TurnMetrics`, `TurnArtifactContext`, `TaskAccumulator`, `StreamState` |
| `input_guard.py` | `BridgeInputGuard` — безопасный `release_all()` при interrupt, `timeout`, `max_turns` |
| `gc_tracker.py` | `GcPauseTracker` — трекинг пауз `gc.callbacks` внутри `TurnTrace` |
| `hud_format.py` | Русские подписи `describe_step()`, `extract_step_cursor()`, `extract_scroll_dir()`, `extract_message_prefix()` |
| `hud_emit.py` | `TurnHudTracker` с нормализацией `LetterboxSpec` в `0..1000` и неблокирующие эмиттеры |
| `settle.py` | `cancellable_sleep()`, `adjust_plan_for_elapsed()`, `extract_focus_point()`, `cursor_did_move()`, `is_significant_change()`, `wait_for_settled_frame()` (двухрежимный polling: `first_change` с fast-exit по `FAST_EXIT_DIFF_PCT = 0.03`, фильтрация шума по `roi_changed` + `min_frame_diff_pct`, и `stabilize` для `scroll!`/`drag!`) |
| `pacer.py` | Единый `PacingProfile` + `ActionPacer` (`min_press_gap_ms=90`, анти-дубль `repeat_cooldown_ms=450`, матрица `SettlePlan`: `first_change` для кликов/клавиш/move/type, `stabilize` для `scroll!`/`drag!`) |
| `memory_rebake.py` + `memory_rebake_state.py` | `IdleMemoryManager` — VAD- и task-aware Level-2 warmup (`3 s` от `idle_compact_images=3`), кэширование дистиллята при отмене warmup, двухветочный Level-3 ребейк (3A idle `60 s` / 3B hard debounce `4 s`, `hard_rebake_turns=50`, `DISTILL_MAX_TOKENS = 2048`) и аварийный клапан на 70% *не-визуального* окна |
| `thinking_policy.py` | `DynamicThinkingPolicy`, `ThinkingDecision`, `is_pointer_no_effect()` — подавление `<think>` на повторном прицельном ходе через `logit_bias` на `</think>` без сброса KV-кэша (кап `max_sniper_streak = 2`, сброс на новом вводе или изменении UI) |
| `turn_prep.py` | `StampState`, `validate_runtime_step()`, `build_turn_stamp()`, `build_history_turn()`, `record_stream_delta()`, `resolve_completion()`, `maybe_abort_loop()` |
| `turn_trace.py` | `compute_prefix_hash()`, `finalize_turn_trace()`, `finish_turn_artifacts()` |
| `session.py` | `AgentSession` — DI через порты, `ActionPacer`, потоковый цикл RIL, чистый дочит SSE до `[DONE]` |

### Слой 3 — `src/app/`
| Файл | Назначение |
| --- | --- |
| `config.py` + `config_format.py` + `config_validate.py` | Stdlib-only загрузчик `config.toml` с deep-merge `config.local.toml`, валидацией enum/границ (вкл. `max_chain_steps = 1..6`) и `--show-config` |
| `keybinds.py` | Stdlib-only OS-зависимый загрузчик `keybinds.toml` + `keybinds.local.toml` (`[common]` + `[<os_id>]`) для системного промпта |
| `cli_args.py` | `build_parser()`, `parse_cli_args()` (дефолты из `config.toml` + CLI overrides), `build_harness_config()` |
| `cli.py` + `cli_voice.py` | Точки входа `run`, `chat`, `voice`, `look`, `trace` (`python -m app`) и сборка голосового раннера |
| `voice.py` + `voice_goal.py` | `VoiceController` (потоковый `on_stream_chunk`), `VoiceGoalTracker` (жизненный цикл целей через Head 2 с idle-сбросом и эвристическим fallback) |
| `goal_store.py` | `SessionRunStore` и `GoalHandle` — единая структура сессии `runs/<ts>-<mode>/goals/<NNN>-<slug>/` |
| `dataset.py` | Фоновый `DatasetRecorder` и `TaskCaptureHandle` (`frames/turn_XXXX.png` + `dataset.jsonl`, поддержка append) |
| `runlog.py` | `AsyncLogSaver`, `LogSaveJob`, `make_run_dir()`, `write_run_files()` |
| `hud_store.py` | `HudStateStore` — WS v1 авторитетная стейт-машина (мягкие голосовые переходы, сброс `cursor_visible`) |
| `hud_server.py` | `HudServer` — неблокирующий loopback `aiohttp` WS-сервер |
| `hud_bridge.py` | `HudBridge` — связка `AgentSession` + `STTRouter` + `HudServer` |
| `tts_bridge.py` | `TtsBridge` — связка `HudLlmDeltaEvent` / `HudTaskResultEvent` / barge-in с `AsyncTtsService` |

### Нативный демон — `native/wayland-bridge/src/` (Rust)
| Файл | Назначение |
| --- | --- |
| `protocol.rs` | NDJSON `Request` / `Response` / `PushEvent` |
| `hyprland.rs` | Прямой IPC по `.socket.sock`: `j/monitors`, `cursorpos`, `dispatch hl.dsp.cursor.move({ x = X, y = Y })` (с fallback для старого Hyprland) |
| `shm.rs` | Хелпер `memfd_create` для `wl_shm` и загрузки XKB keymap |
| `bmp.rs` | Fixed-point bilinear / 2x2 box-linear ресайз, чистый full-bleed 24-bit BGR BMP, 64-bit FNV-1a hash diff, монотонный `ShmRing` (96 файлов без переиспользования путей) |
| `capture.rs` | Постоянный `zwlr_screencopy_manager_v1` + `wl_shm`; сигнатура дедупликации `(hash, w, h, cursor_canvas)` гарантирует обновление красного `+` при клике/наведении на статичный UI |
| `pointer.rs` | Постоянный `zwlr_virtual_pointer_v1` с политиками курсора `direct` (по умолчанию) / `task` / `action` и авто-детекцией Pointer Lock (`vp.motion` для относительного вращения камеры в 3D-играх) |
| `keyboard.rs` | Постоянный `zwp_virtual_keyboard_v1` с **2-групповой XKB-раскладкой (`US` + `RU`)**, `KeyTiming`, `with_held_mods()` для модификаторов мыши и динамическим слотом `evdev 195` |
| `hud_sync.rs` | RAII-клиент скрытия `comp-use-hud` на время `screencopy` |
| `failsafe.rs` | Фоновый `evdev` поток **Double-Esc** (`2× KEY_ESC` за `450 мс`, фильтрация виртуальных клавиатур) |
| `main.rs` | Unix-сокет, event loop, graceful shutdown и автоочистка `/dev/shm` |

### Нативный STT-воркер — `native/tinyasr-worker/src/` (Rust, CPU-only, 0 MB VRAM)
| Файл | Назначение |
| --- | --- |
| `main.rs` | Потоковый stdin PCM / stdout NDJSON воркер (совместимый протокол с `src/adapters/stt/`) |
| `pipeline.rs` | `TinyASR` (`en-ru-uk`) + `Silero VAD` + `tinylid` + neural EOU, ранний probe коротких слов (`"Стоп!"`) и поля `open`/`tail` в `partial` событиях |

### Нативный HUD — `native/hud-overlay/src/` (Rust, pure CPU, 0 MB VRAM)
| Файл | Назначение |
| --- | --- |
| `assets.rs` | 5 вшитых альфа-вырезанных RGBA PNG поз Lain (`idle`, `thinking`, `working`, `takeover`, `abort`) с красной заколкой `X` |
| `config.rs` | Чтение/атомарное сохранение позиции и размера маскота в `~/.config/comp-use/hud.json` (`ring_diameter 48..180 px`) |
| `protocol.rs` | Десериализация WS v1 (`ws://127.0.0.1:8765/ws`) и парсер координат `0..1000` (приоритет `label` для `click`/`double`) |
| `state.rs` | Детерминированная стейт-машина: 8 состояний, дуговой вылет/возврат курсора, речь всегда у курсора (edge-flip, избегание маскота), drag/resize |
| `render/{mod,mascot,cursor,speech}.rs` | `tiny-skia` + `cosmic-text` в `ARGB8888` (`BGRA`) с `DamageRect`, feathered ink-scrim, микро-тенью глифов и процедурным красным оптическим кольцом |
| `platform/{mod,wayland,windows}.rs` | `OverlaySurface` trait; Wayland `zwlr_layer_shell_v1` (`namespace = "comp-use-hud"`, скрытие на время захвата через `$XDG_RUNTIME_DIR/comp-use-hud.sock` + правило `no_anim`, динамический `input_region` + неблокирующий `wl_pointer`), Windows-заглушка |
| `ws.rs` / `main.rs` | Переподключаемый поток WS v1, CLI (`--ws`, `--monitor`, `--anchor`, `--size`), адаптивный event loop (~0% CPU в idle) |

## Ключевые архитектурные решения и инварианты

### 1. Захват экрана (`CSH2`, zero-disk `media://`) и патченный Basalt
- `comp-use` **требует патченный Basalt** (`basalt/patches/0001..0007` поверх `jesdga95/basalt @ 65ab75e`, подробности и инструкция по репатчу — в [basalt/PATCHES.md](basalt/PATCHES.md)). Стоковый Basalt и все fallback-ветки на него удалены.
- `wayland-bridge` снимает кадр через `wlr-screencopy` в переиспользуемый `wl_shm`-буфер, сравнивает 64-битный хэш (при неизменном экране возвращает `changed: false` без записи кадра) и пишет сырой **40-байтный `CSH2`-кадр** (`/dev/shm/comp-use-bridge-<pid>/frame_XX.cshm`, `capture_format = "cshm"` по умолчанию) с `dst_w`/`dst_h` для GPU-даунскейла без CPU-ресайза.
- **Обязательные оптимизации патченного Basalt:**
  - `--vision resident` + `--vision-max-tokens` держат веса ViT и фиксированную рабочую арену постоянно в VRAM до автосайзинга `expert cache` (убирает ежешаговые `cudaDeviceSynchronize()`, выселения слотов и PCIe-перегонку);
  - `ENCM <src> -` + `mmap`/`shm://` + `media://<handle>` убирают дисковый круг `.img`/`.part`/`.sve` и двойной SHA-256 (всё живёт в `MediaCache`);
  - zero-`stbi` парсер BMP/`CSHM`/`CSH2` + fused CUDA-кернел `qwen4_patch_rows_k` (с `--vision-unsharp 0.25`) выполняют BGR→RGB, ресайз, нормализацию и patchify прямо на GPU через переиспользуемые pinned staging-буферы;
  - `POST /v1/vision/encode` обязателен (`404`/`405`/`501` сразу выбрасывает `BasaltError`): `FramePreencoder` запускает ViT асинхронно ещё до `/v1/chat/completions`, сводя `media_ms` на критическом пути до **`~0.1 мс`**.
- **Замеры на RTX 5070 12 GB (Qwen4-35B-A3B, 32K ctx):**
  - стоковый Basalt (`BMP`, `vision: dynamic`, 85 ходов): `avg TTFT = 1039 ms`, `KV-cache hit = 85.5%`;
  - патченный Basalt (`0001..0007`) + `cshm` + `>`-цепочки: **`avg TTFT = 250–495 ms`** (минимум **`68–80 ms`**), **`KV-cache hit = 93.0–96.5%`**.

### 2. Нативная шкала Qwen4 `0..1000 × 0..1000` и чистый кадр `1536×864`
- **Жёсткий инвариант:** все координаты модели (`click!`, `right!`, `drag!`, `scroll!`, а также `pointer` в служебном штампе кадра) передаются строго в **нативной нормализованной шкале Qwen4 `0..1000 × 0..1000`** (`COORD_MAX = 1000`). **Запрещено** просить модель выдавать пиксельные координаты, добавлять чёрные полосы/линейки к кадру или рисовать жёлтые координатные сетки поверх изображения.
- **Почему:** Qwen4 обучена предсказывать координаты как долю всего переданного изображения. Любая чёрная линейка сдвигает все предсказания на долю её толщины, а жёлтая сетка с подписями игнорируется моделью. Даже на чистом `1280×720` требование пикселей вызывает периодические «срывы» в `0..1000`.
- **Результаты локального бенчмарка Basalt (`qwen4`, `temperature=0.0`, `effort=low`, `reasoning_budget=256`, реальные мелкие цели):**

| Конфигурация | Попадания | Медиана `d` | Медиана `\|dx\|` | Медиана `\|dy\|` | Примечание |
| --- | --- | --- | --- | --- | --- |
| `1280×736` (16 px чёрная полоса X, пиксели) | `3/13` (23.1%) | `16.0 px` | `10.0 px` | `13.0 px` | Систематический сдвиг по Y `-13..-16 px` ($720 \times 16/736 = 15.65\text{ px}$) |
| `1312×736` (чёрные полосы X + Y, пиксели) | `1/13` (7.7%) | `33.2 px` | `32.0 px` | `13.0 px` | Дополнительный сдвиг по X `-31.2 px` ($1280 \times 32/1312$) |
| `640×640` кроп с жёлтой сеткой | `0/13` (0.0%) | `233.8 px` | `228.0 px` | `52.0 px` | Модель игнорирует подписи сетки и выдаёт доли кропа |
| Чистый `1280×720` (пиксели) | `13/15` (86.7%) | `4.5 px` | `4.0 px` | `1.0 px` | Срывается в `0..1000` (напр. e-commerce card: `397` вместо `508`) |
| **Чистый `1280×720` + нативная `0..1000 × 0..1000`** | **`15/15` (100.0%)** | **`3.0 px`** | **`2.0 px`** | **`1.0 px`** | **100% попаданий на всех 15 реальных мелких целях** |

- **Чистый full-bleed кадр и кратность ViT:** основной кадр **`1536×864`** (`48×27 = 1296` ViT-токенов, точные `16:9`, кратность `QWEN4_VIT_FACTOR = 32`, `0%` ресемплинга в `basalt-vision`; ранее `1344×768` ужимал иконки тулбара Chrome до `~14.7 px` — меньше одного `16×16` патча ViT).
- **Мультимониторность Hyprland:** `model_to_logical()` зажимает координаты в активную область `1536×864`, переводит в логический размер монитора (`physical / scale`) и прибавляет смещение `(monitor.x, monitor.y)`.
- Позиционирование курсора идёт через Lua-диспетчер Hyprland 0.57+: `dispatch hl.dsp.cursor.move({ x = X, y = Y })` (проверено на двухмониторной L-конфигурации `HDMI-A-1 (0,180)` + `DP-1 (1920,0)`).

### 3. Ввод текста и 2-групповая раскладка `US + RU`
- Ранняя реализация вешала кириллицу на `evdev 130..163`, которые в Linux пересекаются со спецклавишами (`135=KEY_PASTE`, `142=KEY_SLEEP`, `158=KEY_BACK`) и ломали ввод в браузере.
- Сейчас `keyboard.rs` загружает один стандартный 2-групповой XKB keymap (`Group1 = US`, `Group2 = RU` на обычных буквенных `evdev 16..53` и `41` для `ё`/`Ё` с официальными `Cyrillic_*` keysym) и переключает группу через `vk.modifiers(mods, 0, 0, group)`.
- `keyboard.rs` использует единый `KeyTiming` (`mod_settle=6 ms`, `key_hold=8 ms`, `inter_key=4 ms`) и синхронизирует Wayland через `conn.roundtrip()`. Группа `RU` остаётся sticky между стриминговыми чанками `type_text()` (устраняет потерю кириллицы в Qt6/Telegram) и автоматически возвращается в `US (0)` на US-символах и любых `press()` / `keydown()` / `release_all()`. Редкие символы (`«`, `»`, `—`, эмодзи) идут через свободный `evdev 195`.

### 4. Fail-safe и голосовой barge-in
- Угол экрана `(0, 0)` полностью убран.
- `failsafe.rs` слушает физические клавиатуры через `/dev/input/event*` (исключая `BUS_VIRTUAL` и имена с `virtual`/`ydotool`/`comp-use`). Два нажатия `KEY_ESC` за `450 мс` мгновенно выполняют `release_all()` внутри демона и пушат `{"event":"abort","reason":"double_esc"}` в Python.
- `native/tinyasr-worker` работает строго на CPU (основной STT, `0 MB` VRAM). Легаси `stt/worker.py` (GigaAM-v4) также работает строго на CPU (`CUDA_VISIBLE_DEVICES=""` до импорта `torch`/`onnxruntime`). `BargeInDetector` срабатывает один раз на фразу по словам `стоп`/`отмена`/`хватит`/`стой`.
- `VoiceController` дожидается завершения прерванной задачи перед стартом следующей или перед `reset()` и перехватывает все исключения без утечек `Task exception was never retrieved`.

### 5. KV-cache и 3-уровневая память Basalt
- В `basalt/basalt_config.json` включены `"media-cache": true`, `"prompt-cache-root": 512`, `"prompt-cache": 6`, `"max-context": 32768` (`kv: "nvfp4"`) и `"expert-profile-save": "../.cache/qwen4-cua.prof"` для сохранения и обновления профиля MoE expert-cache между перезапусками (директория `.cache/` создаётся автоматически при автозапуске Basalt).
- Каждый запрос идёт с `x-session-conversations: 1`, `x-session-id` и стабильным `session_id`; `AgentSession` сохраняет append-only префикс между командами подряд в `chat` / `voice` (без синхронного сброса `<think>` на старте новой задачи).
- **Level 1 (эпохальная компакция картинок):** на 32K контексте каждые `24` живых скрина (`max_live_images=24`) сворачивает старые кадры до `keep_recent_images=1` и оставляет не больше `max_thumb_images=2` миниатюр, сохраняет `keep_full_reasoning_turns=2` последних рассуждений и очищает старые `<think>`.
- **Level 2 (фоновый warmup после 3 с тишины):** `IdleMemoryManager` (`task_tail_warmup_s=3.0`, `idle_compact_images=3`, устойчив к кратким VAD-всплескам; `VoiceScreenPrimer` ждёт завершение активного Level-2 warmup) сворачивает скриншоты, очищает `<think>` и прогревает `prompt-cache-root` в VRAM.
- **Level 3 (двухветочный LLM-ребейк, `DISTILL_MAX_TOKENS=2048`):** детерминированный `prefilter_hot_tail()` сохраняет фрагменты `type!"..."`, `No-effect actions:`, `Errors:` и `;note!`, после чего дистиллятор обновляет `<session_memory>` (готовый патч кэшируется по `history.version` при отмене прогрева). Branch 3A (мягкий idle `rebake_idle_s=60.0`) чистит хвост до `0` ходов; Branch 3B (жёсткий триггер на `>= 50` ходов / `12K` текстовых токенов, дебаунс `idle_debounce_s=4.0`) оставляет `2` свёрнутых хода хвоста. На `70%` *не-визуального* окна срабатывает аварийный клапан `run_emergency_rebake()` со свёрнутым хвостом (`fold_kept=True`).
- Стрим SSE дочитывается до `[DONE]`, поэтому Basalt завершает запросы чистым `end=stop` и возвращает точные `cached_tokens`.
- Проверено на живых сессиях по 221 и 389 ходов: **KV-cache hit 85.4–85.8%**, 0 сбросов кэша на границах команд, 0 гонок ребейка, медианный TTFA `1236 мс` (`950 мс` TTFT) на изменённом кадре и `466 мс` на статичном кадре.

## Кроссплатформенный слой (OS-независимое ядро + адаптеры)

- **Python Layer 1 (`src/adapters/desktop/`):**
  - `types.py` (`CapturedFrame`, `ExecResult`, `parse_monitor` с опциональным `dpi_scale`);
  - `transport.py` (`BridgeTransport`, `StreamBridgeClient`, `resolve_bridge_binary`);
  - `unix_client.py` (`UnixBridgeClient`, Linux `AF_UNIX` → `wayland-bridge`);
  - `tcp_client.py` (`TcpBridgeClient`, Windows loopback `127.0.0.1:0` + `COMP_USE_BRIDGE_TOKEN` + `ChildProcessJob`);
  - `adapter.py` (`DesktopBridgeAdapter`) и `factory.py` (`create_desktop_backend("auto" | "hyprland" | "windows")`).
- **Python Layer 1 (`src/adapters/audio/`):**
  - `base.py` (`AudioSource`), `subprocess_source.py` (`parec` / `ffmpeg`), `windows_wasapi.py` (`sounddevice` + `WasapiSettings(auto_convert=True)`), `factory.py`.
- **Rust workspace (`native/Cargo.toml`, `default-members = ["bridge-core", "hud-overlay"]`):**
  - `native/bridge-core/`: общий NDJSON-протокол (`mono_ns()` через `CLOCK_MONOTONIC` / `QueryPerformanceCounter`), `FrameRing` + 24-bit BGR BMP энкодер, `DoubleEscDetector` / `MouseOverrideDetector`, `should_use_clipboard_paste()`, `pointer_logic` (авто-детекция Pointer Lock и нарезка относительной дельты `split_relative_motion()`);
  - `native/wayland-bridge/`: Linux/Hyprland адаптер;
  - `native/windows-bridge/`: Windows 10/11 адаптер (DPI v2 с `scale = 1.0` и `dpi_scale`, DXGI Desktop Duplication с кэшем статичного кадра и GDI fallback, `SendInput` + `KEYEVENTF_UNICODE`, Win32 Clipboard с `HWND_MESSAGE` и защитой `Win+V`, lock-free `WH_KEYBOARD_LL`/`WH_MOUSE_LL`, `127.0.0.1:0` + auth token + stdin EOF watchdog).
- **Windows HUD (`native/hud-overlay/src/platform/windows.rs`):** top-down 32-bit DIB (`biHeight = -h`), `UpdateLayeredWindow` (`AC_SRC_ALPHA`), `WDA_EXCLUDEFROMCAPTURE`, `WM_NCHITTEST` click-through, `WM_MOUSEACTIVATE -> MA_NOACTIVATE`, `%APPDATA%\comp-use\hud.json`.

## Roadmap и известные ограничения
1. **Разбивка крупных модулей (`WARN > 280`):** при дальнейшем росте разбить модули, близкие к лимиту `350` строк (`src/engine/session.py`, `src/engine/history.py`, `src/core/memory.py`).
2. **Лёгкий просмотрщик прогонов:** при желании добавить генератор HTML-отчёта по `runs/<run>/turns.jsonl`.
