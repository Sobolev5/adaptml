# AdaptML — сопоставленный план доработки и приёмки

Дата составления: 2026-12-10  
Проверенная ревизия: `459f2534b666c02d33172412879d754fa08283ac`  
Коммит: `459f253 Align research headers and bind late interface translations`  
Проект: `adaptml/`  
Стратегический контекст: `.agents/adaptml-unsloth-plan.md`

## 0. Назначение документа

Это практический чеклист доведения **AdaptML** до предсказуемого desktop-инструмента локальной адаптации LLM. Документ сопоставляет ранее предложенные возможности Unsloth/PEFT/GGUF с тем, что уже находится в текущем `main`.

План не предписывает переписывать продукт. Сначала нужно подтвердить текущий контур, затем заменить ограниченный учебный trainer стандартным interoperable-контуром, сохранив существующие native research, проекты и проверенные сценарии.

**Граница этой работы:** при составлении плана код, зависимости и конфигурация не менялись; новая сборка и тесты текущего HEAD не запускались.

## 1. Принятые продуктовые решения

- [x] Название продукта — **AdaptML**; кодовое пространство имён — **`adaptml`**.
- [x] Переименование относится ко всему актуальному продукту: UI, docs, Rust/JS/Python identifiers, package/module names, protocol fields, metadata, manifests, logs и generated artifacts.
- [x] **AdaptML не должно оставаться внутренним названием текущего продукта.** Старое имя разрешено только в изолированном legacy-migration reader и его historical fixtures, если это необходимо для открытия старых файлов; новые артефакты его не содержат.
- [x] Основное расширение проекта/контейнера — **`.aml`**.
- [x] Сохранить существующий `.aml`: ZIP Stored, `manifest.format = "adaptml"`, `schema_version = 1`, SHA-256 вложений, ограничение размера и атомарное сохранение.
- [x] Не смешивать версии контейнера и адаптера: контейнер `.aml` имеет schema v1; собственный adapter format отдельно поддерживает versions 1/2.
- [x] Сохранить чтение legacy `.mlb`, если оно уже используется, с явной миграцией и без молчаливого изменения исходного файла.
- [x] Целевые основные методы: **QLoRA (4-bit)**, **LoRA (16-bit / BF16)** и ресурсно-ограниченный **Full Fine-Tuning**.
- [x] **DoRA** и **rsLoRA** считать надстройками над LoRA/QLoRA, а не самостоятельными альтернативами в основном списке.
- [x] Unsloth сделать optional accelerator, а не обязательной зависимостью и не единственным backend.
- [x] Стандартным внешним форматом LoRA сделать **PEFT Safetensors**, а не текущий собственный F32 adapter.
- [x] Экспортировать как минимум PEFT adapter, merged HF Safetensors и GGUF; `.aml` остаётся проектным контейнером, а не универсальным model exchange format.
- [x] Оценка датасета должна включать воспроизводимые детерминированные проверки; model-assisted оценка — отдельная необязательная рекомендация, не «истинная» оценка качества.
- [x] **AdaptML — визуальный конструктор PyTorch-workflow.** Формы, мастера и будущий graph editor описывают один workflow: модель → данные → преобразования → split → адаптация → evaluation → export.
- [x] **Каждая содержательная операция должна отображаться Python-кодом на вкладке `Python`.** Это относится к загрузке модели и датасета, mapping/cleaning/split, конфигурации LoRA/QLoRA, обучению, checkpoint/resume, evaluation, merge и экспорту. Навигация по меню сама по себе кодом не является.
- [x] Python-представление не должно быть декоративным pseudocode: UI и исполняемый скрипт обязаны использовать один versioned workflow specification и один публичный execution API.
- [x] Пользователь должен иметь возможность просмотреть, скопировать и сохранить сгенерированный `.py`, а затем запустить его отдельно в том же зафиксированном окружении.
- [x] Не обещать прирост знаний или качества только по успешному экспорту/запуску. Переносимость, сходимость loss и полезность модели проверяются отдельно.

## 2. Как читать статусы

- `[x]` — факт исторически подтверждён ПСИ 2026-12-04 либо является зафиксированным решением; дата и границы доказательства указываются отдельно.
- `[ ] **Есть в main, требует повторной ПСИ**` — в исходниках найден код и/или regression test, но текущий EXE ещё не принят.
- `[ ]` — работа не выполнена или её результат ещё не доказан.
- Старые записи `OPEN` из локального архива приёмки 2026-12-04 не переносятся автоматически: после той ПСИ в `main` добавлено 9 коммитов. Архив не отслеживается в Git.
- Обратное тоже верно: наличие исправления в исходнике не означает «дефект закрыт» без свежей сборки и проверки пользовательского сценария.
- Отчёты за 2026-12-04 сохранять как историю, не переписывать задним числом.

## 3. Фактическое состояние текущего `main`

### 3.1 Сводная матрица

| Область | Что уже есть | Что подтверждено | Чего не хватает |
|---|---|---|---|
| Desktop | Rust, Candle, WebView2, embedded HTML/JS/CSS, Windows x64 | Старая ПСИ подтверждала работу сборки на тогдашнем HEAD | Свежая CPU/CUDA сборка и приёмка текущего HEAD |
| Workflow / Python | Формы и wizard-подобные сценарии управляют отдельными операциями | Исполняемый Python trainer уже существует, но не является общим отображением workflow | Единый workflow graph/spec, вкладка `Python`, исполняемый `.py` и parity UI ↔ script |
| Native research | Qwen2.5-0.5B и SmolLM2-135M; исследование генерации/активаций | Есть исторические UI/CLI проверки | Единая capability-матрица и повторная UI ПСИ |
| Generic models | Transformers generation fallback для поддержанных текстовых HF Safetensors | В коде есть dispatch/fallback | Проверка всех точек загрузки, поддерживаемых архитектур и ошибок |
| Проект `.aml` | Контроль manifest, вложений, SHA-256, atomic persist | Есть Rust-тесты формата | Повторная ПСИ save → close → reopen и миграций |
| Текущий adapter | Собственный F32 Safetensors, legacy metadata `adaptml.lm_head_lora`; format v1/v2 | Исторически проверялись сохранение и GGUF | Переименовать актуальный namespace в `adaptml`, выпустить новую writer version, сохранить legacy read и обеспечить PEFT-совместимость |
| Quick training | Собственный LoRA только для `lm_head` | Исторически выполнялся end-to-end | Не выдавать за универсальный LoRA; сохранить как legacy/быстрый режим либо перевести на стандартный backend |
| Standard training | `q_proj/k_proj/v_proj/o_proj` всех слоёв | Наличие в текущем коде | PEFT mapping, качество, memory/time baseline |
| Extended training | Attention + `gate_proj/up_proj/down_proj` | Наличие в текущем коде | Проверка покрытия слоёв, совместимость и ресурсы |
| Python trainer | `tools/lora_train.py`: FP32, eager, local-only, собственный `LoRALinear`, AdamW, clip 1.0 | Есть unit/regression tests | Transformers + PEFT + TRL, mixed precision, checkpoints, resume |
| Изоляция обучения | Subprocess, cancel с kill child, сохранение предыдущего adapter | Есть реализация и тесты отдельных инвариантов | Versioned protocol, process-tree cleanup, crash/recovery ПСИ |
| Preflight | GPU free-memory check | Есть в `src/training/multilayer.rs` | Оценка полного запроса, RAM/VRAM telemetry, понятные рекомендации |
| Мониторинг | Stage/elapsed/log/cancel; Base/Adapter evaluation и A/B | Исторический UI контур | Resume-safe checkpoints, run manifest, RAM/VRAM и воспроизводимость |
| Dataset | JSONL/JSON scenarios, PDF/TXT documents, split/group validation | Есть текущие validators и fixtures | CSV/TSV/Parquet, normalized snapshot, quality report, optional model review |
| Экспорт | `.aml`, workflow package, custom adapter, merged F16 GGUF по двум pinned templates | Пять GGUF исторически загружены в LM Studio | PEFT, merged HF Safetensors, Q8_0/Q4_K_M, Export all, artifact manifest |
| Качество | Train/validation loss, task-specific checks | Исторически Qwen улучшил цитирование; Smol в целом не улучшился | Доказательство knowledge/behavior gain на непересекающемся holdout |
| Переносимость | Merged GGUF для pinned Qwen/Smol | 23/23 совпадения с native при одинаковых ChatML/greedy prompts на ПСИ 2026-12-04 | Повторить на текущем HEAD; расширить матрицу, не приравнивать к качеству |
| Локализация | RU/EN словари и поздние обновления переводов | Есть много исправлений после старой ПСИ | Полный ручной проход динамических строк, aria, tooltip, plots |
| Документация | Несколько README/guide/status документов | — | Устранить LoRaShop, старые workflow/limits и противоречивые версии |

### 3.2 Что именно доказала старая ПСИ — и чего не доказала

- [x] **Исторически, 2026-12-04:** пять merged GGUF были реально загружены в LM Studio.
- [x] **Исторически, 2026-12-04:** 23/23 сравнения совпали с native при одинаковых ChatML/greedy prompts.
- [x] Это доказательство переносимости конкретных артефактов, а не доказательство улучшения модели.
- [x] **Исторически:** SmolLM2 в целом не показал улучшения; Qwen2.5 улучшил цитирование, но фактический knowledge gain не был доказан.
- [x] **Исторически:** 16 Rust tests PASS + 1 ignored, 12 Python PASS, Node UI PASS относились к состоянию на 2026-12-04.
- [ ] Повторить эти проверки на текущем HEAD и зафиксировать версии ОС, WebView2, Rust, Python, Torch, драйвера, CUDA и железа.
- [ ] Не переносить RTX 5060 Ti 16 GB из старой ПСИ в постоянное минимальное требование продукта.

## 4. Реестр 20 старых дефектов: код отдельно, приёмка отдельно

В последней колонке каждый пункт остаётся незакрытым до проверки на свежем EXE. Старый `status = OPEN` сам по себе больше не описывает текущий source status.

| ID | Фактическое состояние исходников | Обязательная приёмка |
|---|---|---|
| `DOC-001` | **Не закрыт.** README всё ещё содержит LoRaShop; документы описывают разные версии/возможности, встречаются старые limits и workflows | [ ] Сверить RU/EN инструкции с текущим UI, limits, export prerequisites и названием AdaptML |
| `MODEL-001` | **Есть в main:** revision hash преобразуется в `org/model`; `src/model_runtime.rs:11–22`, есть unit test | [ ] Скачать SmolLM2, загрузить и проверить title/tree/status при сохранении настоящего model fingerprint |
| `I18N-001` | **Есть в main:** `Explained variance` локализован и обновляется на `languagechange` | [ ] RU: обычный и expanded plot, series B и explained variance; затем live RU ↔ EN |
| `UI-001` | **Есть в main:** `.fw-document-metrics` имеет `min-width: 650px`; `ui/app.css:565–567` | [ ] Проверить 4/5-column tables RU/EN при 1154×746, прокрутку и отсутствие наложений |
| `I18N-002` | **Частично есть в main:** словари и параметризованные строки расширены, полнота не доказана | [ ] Documents/Search/Evaluate: pages, Base model, train/validation/test и pluralization RU/EN |
| `EXPORT-001` | **Частично смягчён:** поиск template расширен на библиотеку; есть SHA/geometry/atomic guards | [ ] Пройти HF download → train → export без CLI workaround; отдельно проверить отсутствие template и remediation |
| `TRAIN-001` | **Есть в main:** raw inputs проверяются до prompt rendering; `src/adaptation.rs:208–221`, regression test | [ ] Повторить Smart Home contract с train/validation; проверить похожие requests и реальное leakage |
| `EVAL-001` | **Есть в main:** `review_result` учитывает `accepted && rules_ok == true`; `src/adaptation.rs:269–271` | [ ] Accept при failed required rule не даёт зелёный PASS; rejected/pending/stale reports сохраняют смысл |
| `I18N-003` | **Частично есть в main:** добавлены поздние переводы, но полнота dialogs/help/aria не установлена | [ ] Проверить JSON editor, export dialogs/status, GGUF status, behavior help, tooltips, aria и nested schema errors |
| `UX-001` | **Есть в main:** именованный new-project dialog и одна команда создания; `ui/app.js:808–813` | [ ] New project создаёт editable empty project одним подтверждением, имя и RU default корректны |
| `UX-002` | **Есть в main частично:** есть `Save original document…`; `ui/workflows.js:280` | [ ] TXT не называется PDF; EN/RU statuses и pluralization корректны; содержимое исходника не меняется |
| `I18N-004` | **Частично есть в main:** добавлены переводы dynamic statuses, полный охват не доказан | [ ] EN Research A/B/Lens/Attention/Diff/Save/Recovery не содержит русских строк |
| `UX-003` | **Есть в main:** attention selectors получают disabled/empty prerequisites; `ui/app.js:740–755` | [ ] Без run/token действие disabled и объясняет prerequisite в toolbar/pane/palette на RU/EN |
| `KEY-001` | **Не доказано.** В `ui/app.js:1130–1144` явный `Ctrl+Shift+P` не найден; JS synthetic event не проверяет host accelerator | [ ] На Windows/WebView2 при RU и EN раскладках Ctrl+Shift+P открывает palette, не print; проверить остальные accelerators |
| `DEBUG-001` | **Есть в main частично:** cancellation получил отдельное сообщение и сохранение completed runs | [ ] Stop при breakpoint: нет Error/Model is running, busy сброшен, предыдущий B явно обозначен после refresh |
| `EVAL-002` | **Есть в main:** fingerprint исключает training report; `src/training.rs:453–469`, roundtrip regression | [ ] Train → export → reopen `.aml`: tensor identity и current report сохраняются без изменений пользователя |
| `MODEL-002` | **Есть в main:** `open_model` получил Transformers fallback; `src/desktop.rs:560–567` | [ ] Открыть Pythia revision и parent folder; при ошибке прежняя модель/проект не портятся |
| `UI-002` | **Есть в main:** runtime note перемещён в `prompt-content`; `ui/app.js:489–490` | [ ] При 1154×746 и восстановленных tall panels Activations не перекрывает Prompt/Input tokens |
| `PLOT-001` | **Не доказано.** В `ui/plot.js:111` цвет всё ещё зависит от знака; нужно проверить mode-specific legend | [ ] A-only/B-only/pair с известными signed values: legend не называет отрицательный A несуществующим B |
| `SCRIPT-001` | **Есть в main:** default target берётся из активной модели и предварительно валидируется; `ui/app.js:1072–1085` | [ ] Запуск starter plan на Qwen и Smol; decoded target, range и inline errors соответствуют модели и языку |

## 5. P0 — сначала установить достоверный baseline текущего `main`

### 5.1 Собрать и зафиксировать проверяемый артефакт

- [ ] Зафиксировать commit, dirty state, команду сборки и SHA-256 итогового EXE.
- [ ] Собрать текущий HEAD в поддерживаемой CPU конфигурации.
- [ ] Собрать CUDA конфигурацию, если доступны совместимые toolkit/driver/GPU.
- [ ] Записать версии Windows, WebView2, Rust, Python, CUDA, NVIDIA driver и библиотек.
- [ ] Запустить Rust tests текущего HEAD; отдельно зафиксировать passed/failed/ignored.
- [ ] Запустить Python tests текущего HEAD в проектном окружении.
- [ ] Запустить Node/UI smoke текущего HEAD.
- [ ] Запустить `examples/psi_regression.rs` и сохранить фактический вывод.
- [ ] Создать новый каталог `qa/<дата>-current-main/`; старую папку не редактировать.
- [ ] Обновить локальный `qa/<дата>-current-main/defects.json` только на основании новых evidence: `FIXED`, `PARTIAL`, `OPEN` или `NOT_REPRODUCED`, со ссылкой на commit и test. Каталог `qa/` не включается в Git.

**Definition of Done:** есть свежий EXE, полный environment manifest, результаты всех существующих tests и повторная ручная ПСИ. Ни один дефект не закрыт только фразой «в коде исправлено».

### 5.2 Полное переименование в AdaptML без разрушения совместимости

- [ ] Заменить видимое пользователю **LoRaShop** и **AdaptML** на **AdaptML** в `README.md`, `ui/workflows.js`, `ui/i18n.js`, window title, dialogs, about/help, notifications и всей связанной UI/docs.
- [ ] Verify that source code, generated launchers and public documentation use only the AdaptML name; keep local artifacts out of the repository.
- [ ] Переименовать актуальные Rust modules/structs/constants, JS state/events, Python package/modules/classes, CLI commands, environment variables и worker protocol fields в `adaptml`, где такие имена существуют.
- [ ] Переименовать текущий adapter metadata namespace `adaptml.lm_head_lora` в `adaptml.lm_head_lora` либо более общий `adaptml.*` после проверки фактической семантики.
- [ ] Так как writer меняет metadata contract, добавить новую **adapter writer version**; не называть её новой версией `.aml` container.
- [ ] Новые `.aml`, adapters, run manifests, evaluation reports, workflow specs, generated Python и export packages должны содержать только `AdaptML`/`adaptml` как product namespace.
- [ ] Проверить `src/gguf_export.rs`: `general.name`, GGUF metadata и export README используют AdaptML/осмысленное run name, не устаревший бренд.
- [ ] Переименовать user-facing directory/file defaults и temporary/log prefixes, если они раскрывают старое имя; не менять пути существующих пользовательских файлов без migration.
- [ ] Старые keys принимать только через отдельный versioned legacy compatibility layer; не использовать их в новых writes.
- [ ] Добавить dual-read tests для старых metadata/manifest keys и roundtrip test: old project → open → save создаёт актуальный `adaptml` contract без потери tensors/reports.
- [ ] Historical QA reports и immutable fixtures не переписывать; legacy aliases держать только в compatibility module/tests с комментарием о причине.
- [ ] Добавить CI naming guard: вне явно разрешённых legacy/history paths не должно быть старых брендов; новые generated artifacts проверяются отдельным scan.
- [ ] Привести `IMPLEMENTATION_STATUS.md`, `ACCEPTANCE_MATRIX.md`, `EVALUATION.md`, `TRAINING.md`, `DEPLOYMENT.md`, `KNOWN_LIMITATIONS.md` к одной фактической версии.
- [ ] Удалить/исправить старый лимит 28 tokens и другие ограничения, которые больше не соответствуют текущему UI.

**Definition of Done:** актуальный source tree и свежие артефакты используют AdaptML/`adaptml`; старый бренд встречается только в изолированном legacy reader, его fixtures и неизменяемой истории QA; старые проекты открываются, а после сохранения получают новый namespace.

## 6. P0 — закрепить correctness существующего контура

### 6.1 Dataset split и held-out integrity

- [ ] Сохранить immutable fixture для `TRAIN-001`: общий contract prompt не должен создавать ложное leakage.
- [ ] Добавить противоположный fixture: одинаковый исходный user input в train/validation должен быть обнаружен.
- [ ] Проверять leakage по исходному input/group до chat template и prompt rendering.
- [ ] Отделить semantic duplicate detection от token/sequence limits.
- [ ] Сохранять hashes исходного файла, normalized examples и split assignments.
- [ ] Запретить обучающему run молча менять held-out split после старта.

### 6.2 Evaluation и adapter identity

- [ ] Проверить `EVAL-001` для accepted/rejected/pending и failed required rules.
- [ ] Явно отображать semantic acceptance, deterministic rules и итоговый PASS как разные поля.
- [ ] При ручном waiver требовать явное действие и сохранять автора/время/причину, если waiver разрешён продуктом.
- [ ] Проверить `EVAL-002`: report не влияет на semantic adapter fingerprint.
- [ ] Roundtrip test: save → load → save не меняет tensor payload, model identity и validity report.
- [ ] При смене tensors/base model/tokenizer/contract/test set старый report становится stale.
- [ ] При смене только training report текущий evaluation не становится stale.

### 6.3 Model loading и capability dispatch

- [ ] Направить startup, Model → Open, drag/open и экспорт через общий model identity/capability resolver.
- [ ] Проверить native Qwen/Smol и generic Transformers fallback на одинаковых entry points.
- [ ] Различить repo id, revision hash, local path, architecture и SHA фактических весов.
- [ ] При ошибке загрузки сохранить активную модель и проект; не показывать полуподключённое состояние.
- [ ] Для unsupported architecture заранее показывать конкретную причину и доступные действия.
- [ ] Сохранить `trust_remote_code = False` и local-only режим там, где он уже принят.

### 6.4 Отмена, авария и предыдущий адаптер

- [ ] Проверить cancel на этапах load/tokenize/train/save/export.
- [ ] Убивать весь child process tree, а не только родительский launcher.
- [ ] Не перезаписывать последний completed adapter до атомарного завершения нового run.
- [ ] После cancel/exception явно различать `stopped`, `failed`, `completed`.
- [ ] После restart не считать незавершённый temporary output успешным run.
- [ ] Debugger и Training Monitor должны синхронно сбрасывать busy/running state.

### 6.5 Обратная совместимость

- [ ] Открыть representative `.aml` schema v1 и проверить все вложения/SHA.
- [ ] Проверить adapter format v1 и v2 независимо от container schema; legacy metadata читается, но новые writes используют versioned `adaptml` namespace.
- [ ] Проверить legacy `.mlb` import и явную миграцию в `.aml`.
- [ ] Проверить damaged ZIP, missing manifest, wrong hash, oversized input и interrupted write.
- [ ] Не расширять старый формат молча: любые новые поля должны иметь default/optional semantics либо новую schema version.

**Definition of Done раздела:** correctness tests воспроизводимо проходят на свежем EXE; прежние проекты и completed adapters не теряются; ошибки не выдаются за успех.

## 7. P0 — произвольный файловый ingest и оценка качества датасета

### 7.1 Нормализованный импорт

- [ ] Сделать единый ingest API: `source file → parsed records → field mapping → normalized examples → validation report`.
- [ ] На первом этапе поддержать JSON, JSONL, CSV, TSV, TXT и PDF; Parquet добавить отдельным расширением после выбора зависимости.
- [ ] Для JSON/JSONL поддержать существующие scenario shapes и явный mapping `prompt/messages/response`, не угадывать молча.
- [ ] Для CSV/TSV добавить encoding/delimiter/header detection с возможностью ручного исправления.
- [ ] Для PDF сохранять page references; для TXT — source spans/line ranges, где это возможно.
- [ ] Не обещать импорт «любого файла»: неизвестный формат должен получить понятную ошибку и список поддерживаемых вариантов.
- [ ] Показывать preview до подтверждения импорта: исходная строка, mapped fields, итоговый пример.
- [ ] Ошибки указывать с file/row/column/path; одна испорченная строка не должна исчезать молча.
- [ ] Сохранить normalized immutable snapshot внутри `.aml` или рядом как контролируемое вложение с SHA-256.
- [ ] Исходный файл не перезаписывать и не менять его содержимое.

### 7.2 Воспроизводимый deterministic quality report

- [ ] Считать total/imported/rejected examples и причины rejection.
- [ ] Проверять пустые prompt/response, невалидные messages, неизвестные roles и обрезание по max length.
- [ ] Считать exact duplicates и near duplicates на исходных полях; показывать конкретные группы.
- [ ] Считать train/validation/test leakage по group и normalized input.
- [ ] Показывать распределения prompt/response/total tokens, не только символы.
- [ ] Отмечать слишком короткие/длинные ответы, повторяющиеся шаблоны и перекос классов/intents, если labels есть.
- [ ] Отделить ошибки формата от эвристик качества: warning не должен выглядеть как доказанный брак.
- [ ] Сформировать объяснимый summary score с видимыми компонентами и весами; не называть его объективным качеством данных.
- [ ] Экспортировать machine-readable report JSON с dataset hash, версией правил и параметрами.

### 7.3 Optional local model-assisted review

- [ ] Добавить отдельную команду «Оценить с локальной моделью», отключённую по умолчанию.
- [ ] Не требовать сетевой LLM; использовать выбранную локальную модель и фиксированный prompt/schema.
- [ ] Сохранять model id/revision/weights hash, prompt version, sampling settings и дату оценки.
- [ ] Получать structured verdict по понятным критериям: clarity, relevance, answerability, possible contradiction.
- [ ] Помечать результат как `model_assisted`, а не ground truth.
- [ ] Не позволять judge молча переписывать датасет или менять split.
- [ ] Добавить sampling для больших файлов и ручное подтверждение найденных проблем.
- [ ] Проверить deterministic checks на fixture с известным результатом; model review тестировать на стабильность схемы, а не на одинаковые рассуждения.

### 7.4 Split после нормализации

- [ ] Делить данные только после parse/mapping/deduplication policy.
- [ ] Поддерживать group-aware split для вариаций одного запроса и страниц одного документа.
- [ ] Фиксировать seed, ratios и assignment hash в run manifest.
- [ ] Не допускать test examples в prompt few-shot/context обучения.

**Definition of Done:** один и тот же вход даёт одинаковый normalized snapshot, split и deterministic report; ошибки локализованы; model-assisted оценка явно отделена и воспроизводима по конфигурации.

## 8. P0 — архитектура нового training backend

### 8.1 Versioned worker protocol

- [ ] Ввести versioned request/response protocol между Rust desktop и Python worker.
- [ ] В handshake передавать protocol version, backend version, Python/Torch/Transformers/PEFT/TRL versions и capabilities.
- [ ] Стандартизировать события `started`, `progress`, `metric`, `checkpoint`, `artifact`, `completed`, `stopped`, `failed`.
- [ ] Передавать structured error codes и user-actionable message отдельно от raw traceback.
- [ ] Поддержать heartbeat, cancel, timeout и диагностический log path.
- [ ] Не блокировать UI ожиданием stdout; защититься от deadlock и большого log buffer.
- [ ] Добавить protocol compatibility tests для unknown version/field и malformed message.

### 8.2 Capability registry

- [ ] Описывать возможности модели/backend данными: architectures, target modules, quantization, attention implementation, save/load/export support.
- [ ] Не определять доступность QLoRA/DoRA/rsLoRA только названием модели.
- [ ] Разделять `supported`, `experimental`, `unsupported` и `not_tested`.
- [ ] Показывать пользователю причину недоступности до начала длительного обучения.
- [ ] Проверять local files, free disk, RAM/VRAM и write permissions в preflight.

### 8.3 Immutable run manifest

- [ ] Сохранять run id, created_at, AdaptML version/commit и backend versions.
- [ ] Сохранять base model repo/path/revision/weights hash и tokenizer/chat template hash.
- [ ] Сохранять dataset/snapshot/split/report hashes.
- [ ] Сохранять полный effective config, а не только значения видимых полей UI.
- [ ] Сохранять `WorkflowSpec`, его schema version/hash, generated Python hash и путь к standalone script.
- [ ] Сохранять seed, precision, device, CUDA/driver, package lock и ресурсные limits.
- [ ] Сохранять parent checkpoint для resume и hashes всех итоговых artifacts.
- [ ] Не включать секреты, абсолютные пользовательские пути в публичный export manifest без необходимости.

**Definition of Done:** по одному run manifest можно повторно создать эквивалентную команду обучения; несовместимый worker отклоняется до запуска; cancel/crash не оставляет ложный успешный результат.

### 8.4 Единый Workflow graph — источник истины для UI и Python

- [ ] Ввести versioned `WorkflowSpec`: типизированные nodes, typed inputs/outputs, dependencies, parameters и artifact references.
- [ ] Предусмотреть базовые nodes: `ModelSource`, `DatasetSource`, `FieldMapping`, `Transform`, `QualityChecks`, `Split`, `AdapterConfig`, `Train`, `Checkpoint`, `Evaluate`, `Merge`, `Quantize`, `Export`.
- [ ] Один и тот же `WorkflowSpec` используют мастер, формы, будущий graph editor, Python generator, validator, preflight и worker.
- [ ] Не создавать независимые конфигурации для UI и Python: они неминуемо разойдутся.
- [ ] Отображать workflow как понятную цепочку уже в P0; визуальное редактирование узлов и связей добавить в P1 поверх той же спецификации.
- [ ] Формы и graph editor не должны конкурировать: изменение параметра в одном представлении обновляет другое и Python-код.
- [ ] Валидировать graph до запуска: отсутствующие inputs, несовместимые types, циклы, unsupported capabilities и недоступные artifacts.
- [ ] Хранить в `.aml` исходный `WorkflowSpec`, schema version и hash сгенерированного кода; код можно регенерировать после reopen.
- [ ] Сохранять effective resolved spec отдельно от пользовательского spec, чтобы defaults конкретной версии были видимы и воспроизводимы.
- [ ] Не выполнять произвольный Python из открытого `.aml` автоматически; проектные данные и executable custom code разделяются.

### 8.5 Обязательная вкладка `Python`

- [ ] Добавить вкладку `Python` рядом с обзором/workflow/monitoring, доступную до запуска обучения.
- [ ] Показывать полный код текущего workflow, а не только вызов `train()`: imports, versions/config, model loading, dataset ingest, transforms, split, trainer, evaluation и export.
- [ ] Дополнительно показывать код выбранного node; выбор узла подсвечивает связанный code block и наоборот.
- [ ] Обновлять код при каждом изменении формы/graph до старта run; после старта зафиксировать snapshot кода конкретного run.
- [ ] Во время выполнения подсвечивать активный stage и связывать log/metric/error с node и code block.
- [ ] По умолчанию сгенерированный код read-only, с подсветкой синтаксиса, поиском, `Copy` и `Save as .py`.
- [ ] Добавить `Open generated folder` и показывать paths к spec, config, script, logs и manifests.
- [ ] Если пользователь хочет редактировать код, создавать явную копию `Custom Python`; не имитировать двустороннюю синхронизацию произвольного Python с формами.
- [ ] Для `Custom Python` показывать, что это отдельный режим, и сохранять исходный generated script для сравнения.
- [ ] Код должен использовать понятные имена переменных и относительные/параметризованные paths, а не временные GUID без пояснения.
- [ ] Не включать tokens, credentials и другие секреты в код, проект или logs.
- [ ] Не генерировать небезопасный `shell=True` или конкатенированные shell-команды; внешние converters запускать через явный argument list.

### 8.6 Код должен быть исполняемым и эквивалентным UI-run

- [ ] Создать публичный `adaptml.workflow` Python API либо эквивалентный стабильный SDK; UI не должен зависеть от приватных snippets, недоступных пользователю.
- [ ] Генерировать последовательность реальных SDK/PyTorch/Transformers/PEFT/TRL calls с effective parameters; одного непрозрачного `run_everything()` недостаточно.
- [ ] Разрешить helper functions для повторяющейся логики, но сохранить видимыми все существенные параметры и стадии.
- [ ] UI-run и saved script должны ссылаться на одинаковые model/dataset/spec hashes и pinned environment.
- [ ] Сгенерированный `.py` обязан запускаться отдельным процессом без открытого desktop UI и без скрытого состояния текущей сессии.
- [ ] Скрипт должен поддерживать те же результаты: checkpoints, metrics, adapter, evaluation report, export artifacts и machine-readable summary.
- [ ] Любая новая операция считается завершённой только вместе с Python projection; нельзя добавлять кнопку, для которой вкладка показывает заглушку.
- [ ] Для native-only research операции либо предоставить реальный Python equivalent, либо явно показать `Not available in Python workflow`; нельзя подставлять фиктивный код.
- [ ] Не выдавать planned API за уже существующий: до реализации вкладка и примеры помечаются как design/target.
- [ ] Snapshot tests должны проверять код для каждого workflow и метода, включая QLoRA, LoRA, DoRA/rsLoRA, evaluation и каждый export.
- [ ] Запускать `compile`/syntax validation каждого generated fixture и integration test реального tiny workflow.
- [ ] Parity test: UI-run и standalone `.py` на одних inputs дают одинаковые artifact structure/hashes там, где формат детерминирован, и сопоставимые metrics/outputs в согласованных tolerances.
- [ ] При расхождении сохранять оба specs, environment и logs; результат не считать PASS.

**Definition of Done раздела:** пользователь видит весь workflow как graph/цепочку и как полный Python-код; сохранённый скрипт реально выполняется отдельно и воспроизводит UI-run; ни одна поддержанная операция не существует только как скрытое desktop-действие.

## 9. P0 — стандартный Transformers + PEFT + TRL SFT baseline

### 9.1 Минимальный interoperable trainer

- [ ] Добавить зафиксированные версии Transformers, PEFT, TRL, Torch и необходимых quantization dependencies в проектное окружение.
- [ ] Реализовать baseline SFT через Transformers model/tokenizer, PEFT LoRA и TRL SFT API выбранной зафиксированной версии.
- [ ] Использовать tokenizer chat template конкретной модели; не подставлять ChatML безусловно.
- [ ] Сохранить response-only labels/masking там, где выбран соответствующий recipe.
- [ ] Корректно обрабатывать padding, attention mask, EOS и max sequence length.
- [ ] Поддержать gradient accumulation и gradient checkpointing.
- [ ] Поддержать FP32 как debug baseline и BF16/FP16 только при подтверждённой device capability.
- [ ] Добавить per-example/batched execution с контролируемым batch size.
- [ ] Считать train/validation loss на фиксированном split и сохранять историю метрик.
- [ ] Сохранять стандартные `adapter_model.safetensors` и `adapter_config.json`.
- [ ] Запретить remote code по умолчанию и документировать offline/model cache behavior.

### 9.2 Target modules вместо жёсткого предположения

- [ ] Сохранить presets текущих Quick/Standard/Extended как явные конфигурации на переходный период.
- [ ] Определять доступные linear modules по фактической architecture и capability registry.
- [ ] Не называть текущий `lm_head`-only Quick универсальным LoRA.
- [ ] Проверить число затронутых слоёв и отсутствие непреднамеренно обучаемых базовых весов.
- [ ] Для unsupported target module выдавать список допустимых модулей до запуска.

### 9.3 Checkpoint и resume

- [ ] Сохранять model/adapter, optimizer, scheduler, RNG, global step, dataloader position и run manifest.
- [ ] Писать checkpoint атомарно; иметь последний завершённый checkpoint при interrupted run.
- [ ] При resume сверять base model, dataset, split и effective config; несовпадение запрещает молчаливый resume.
- [ ] Разрешить явный новый run from weights, отдельный от точного resume.
- [ ] Проверить resume equivalence на маленьком fixture: uninterrupted и interrupted runs сопоставимы в пределах заданной политики determinism.

### 9.4 Legacy adapter policy

- [ ] Сохранить чтение текущего собственного adapter для старых проектов.
- [ ] Не объявлять его PEFT-совместимым.
- [ ] Добавить конвертер только после доказательного mapping tensor names/shapes/scaling/base weights.
- [ ] Для `lm_head`-only adapter использовать отдельный явный migration path либо оставить read-only legacy.
- [ ] Проверить converted adapter численно на одинаковых prompts до разрешения production export.

### 9.5 Тесты обучения

- [ ] Unit: masking, templates, target selection, config serialization, checkpoint manifest.
- [ ] Integration: tiny local model, несколько примеров, один train step и сохранение PEFT adapter.
- [ ] Reload: PEFT load возвращает ту же структуру и численно сопоставимый output.
- [ ] Overfit smoke: маленький fixture способен снизить loss; это test обучаемости, не доказательство полезности.
- [ ] Holdout: ни один test fixture не попадает в train.
- [ ] Cancel/resume/crash/disk-full/invalid-model получают отдельные тесты.
- [ ] Сравнить новый backend с текущим native/Python baseline по времени, памяти и outputs без обещания побитовой идентичности разных стеков.

**Definition of Done:** стандартный PEFT adapter обучается, сохраняется, загружается сторонним supported loader и воспроизводимо связан с run manifest; текущие проекты остаются читаемыми.

## 10. P1 — методы обучения и понятный выбор в UI

### 10.1 Основной список — только три варианта

- [ ] **QLoRA (4-bit)** сделать рекомендуемым default для совместимой GPU-сборки.
- [ ] Подпись: «Экономия VRAM; обычно подходит для карт 8–16 ГБ — зависит от модели, контекста и batch size».
- [ ] **LoRA (16-bit / BF16)** показывать с подписью «Больше памяти и точность базовых вычислений; ориентир 24+ ГБ VRAM».
- [ ] Не формулировать «максимальная точность» как гарантию лучшего итогового качества.
- [ ] **Full Fine-Tuning** показывать как experimental/optional и скрывать либо disable при недостаточном ресурсном preflight.
- [ ] Для FFT на картах менее 48 ГБ использовать подсказку «Вероятно недостаточно видеопамяти» с фактической оценкой, а не считать 48 ГБ универсальной гарантией.
- [ ] Если QLoRA backend недоступен, не выбирать его молча: объяснить missing capability и предложить поддержанный fallback.

### 10.2 Advanced toggles

- [ ] Предусмотреть в схеме конфигурации `use_dora` и `use_rslora` как modifiers выбранного LoRA/QLoRA.
- [ ] До реализации backend не показывать их как работающие: скрыть или disable с `not available in this build`.
- [ ] После реализации добавить `Use DoRA (Weight-Decomposed LoRA)` с tooltip о возможном улучшении и дополнительных вычислениях.
- [ ] Добавить `Use rsLoRA (Rank-Stabilized LoRA)` с tooltip о высоких ranks (`r ≥ 64`) без утверждения, что это всегда улучшает результат.
- [ ] Проверить допустимые комбинации: QLoRA+DoRA, QLoRA+rsLoRA, LoRA+DoRA, LoRA+rsLoRA.
- [ ] Запретить применение toggles к FFT и показывать причину.
- [ ] Сохранять modifiers в effective config, checkpoint и export manifest.

### 10.3 Resource preflight вместо жёстких обещаний

- [ ] Оценивать base weights, trainable params, optimizer states, gradients и activations отдельно.
- [ ] Учитывать model size, sequence length, batch, accumulation, checkpointing и quantization.
- [ ] Показывать estimate как диапазон/приближение и оставлять safety margin.
- [ ] Во время run собирать RAM/VRAM peak, elapsed time, tokens/s и step time, если backend это поддерживает.
- [ ] После run использовать фактические measurements для улучшения последующих рекомендаций.

### 10.4 Optional Unsloth integration

- [ ] Реализовать Unsloth как отдельный optional backend поверх общего protocol/config, не ветвя весь UI.
- [ ] Автоматически определять совместимость версии, GPU, модели и режима.
- [ ] При отсутствии Unsloth сохранять полный Transformers/PEFT/TRL путь.
- [ ] Сравнить одинаковый effective config на reference model: adapter structure, loss trajectory, outputs, time и peak VRAM.
- [ ] Не смешивать performance gain и model quality в один показатель.
- [ ] Разрешать Unsloth только для проверенных combinations; остальные направлять в baseline.

**Definition of Done:** три основных выбора понятны и предварительно проверяются по ресурсам; QLoRA/LoRA дают стандартный adapter; DoRA/rsLoRA не имитируют работу; Unsloth необязателен и имеет parity report.

## 11. P1 — экспорт PEFT, Safetensors и GGUF

### 11.1 Export contract

- [ ] Разделить в UI: `Project (.aml)`, `PEFT adapter`, `Merged HF Safetensors`, `GGUF`, `Workflow package`.
- [ ] Для каждого типа заранее показывать prerequisites и итоговый список файлов.
- [ ] Не выдавать `.aml` за PEFT/GGUF и не выдавать adapter-only archive за полную модель.
- [ ] Сохранять каждый output атомарно во временный каталог с последующим rename.
- [ ] При повторном export не смешивать файлы разных runs.

### 11.2 PEFT adapter export

- [ ] Экспортировать `adapter_config.json`, `adapter_model.safetensors`, tokenizer/chat template files при поддержке лицензии и backend.
- [ ] Проверять base model name/revision, target modules, rank/alpha/dropout и DoRA/rsLoRA fields.
- [ ] Добавить load-back test через независимый PEFT load path.
- [ ] Не включать custom F32 adapter в этот пункт без явного `legacy` label.

### 11.3 Merged HF Safetensors

- [ ] Выполнить merge только на совместимой base revision.
- [ ] Проверить dtypes, tied/shared weights, missing/unexpected keys и итоговый model config.
- [ ] Сохранять Safetensors shards и index по правилам выбранного Transformers backend.
- [ ] Включать tokenizer/config/generation config/chat template, необходимые для загрузки.
- [ ] Загрузить merged model новым процессом без adapter и сравнить output с base+adapter в согласованных tolerances.
- [ ] Проверять, что экспортирован не base-only: adapter hash и merge completion должны быть в manifest.

### 11.4 GGUF pipeline

- [ ] Сохранить существующий проверенный merged F16 path для двух pinned templates как legacy/verified path.
- [ ] Добавить универсальный HF→GGUF conversion через зафиксированный compatible llama.cpp toolchain, если architecture поддерживается.
- [ ] Добавить как минимум F16, Q8_0 и Q4_K_M; фактический список определяется converter support.
- [ ] Зафиксировать converter/quantizer version и SHA исполняемых tools в manifest.
- [ ] Проверять architecture, tensor geometry, tokenizer, chat template и metadata до длительного conversion.
- [ ] Не скрывать unsupported architecture за общей ошибкой «no template».
- [ ] Загрузить результат в llama.cpp и выполнить greedy smoke prompts.
- [ ] Проверить загрузку в LM Studio; добавить Ollama Modelfile/import smoke как отдельный adapter упаковки, не как доказательство качества.
- [ ] Для quantization сравнивать с unquantized merged output по заранее выбранным метрикам/tolerances.
- [ ] GGUF LoRA adapter, dynamic quant и compressed formats вынести в P2 после стабильного merged pipeline.

### 11.5 Export all и artifact manifest

- [ ] `Export all` должен иметь независимый status для каждого artifact: pending/running/completed/failed/skipped.
- [ ] Не показывать общий SUCCESS, если хотя бы один обязательный output failed.
- [ ] Разрешить повтор failed artifact без повторения всех успешных, если inputs не изменились.
- [ ] Сохранять `artifact-manifest.json`: run id, base/adapters hashes, dataset/run hashes, formats, dtypes, quantization, tool versions, prompts/tests и individual SHA-256.
- [ ] Добавить human-readable README с командами загрузки и ограничениями.
- [ ] Показывать итоговый размер и требуемый свободный disk space до старта.
- [ ] Проверить partial success, cancel, insufficient disk и повторный export.

**Definition of Done:** PEFT и merged Safetensors загружаются независимо; GGUF запускается в supported runtimes; manifest доказывает происхождение каждого файла; partial export невозможно принять за полный успех.

## 12. P1/P2 — recipes, evaluation и дополнительные методы

### 12.1 Сначала стабилизировать существующие сценарии

- [ ] Behavior: SFT на instruction/response с response masking и deterministic rules.
- [ ] Tool Calling: SFT с проверкой JSON/schema/tool arguments на отдельном holdout.
- [ ] Documents/Search: различать retrieval/citation improvement и weight adaptation; не приписывать RAG-эффект обучению.
- [ ] Knowledge: сначала citation/retrieval evaluation; CPT добавлять как отдельный recipe после baseline SFT.
- [ ] Для каждого recipe определить обязательный dataset schema, default method, metrics и export prerequisites.
- [ ] Не использовать единый «passed» без расшифровки метрик и правил.

### 12.2 Дополнительные методы — после SFT/QLoRA/export gates

- [ ] **P2:** CPT для продолжения предобучения на документном корпусе с отдельным data packing/masking contract.
- [ ] **P2:** DPO для пар chosen/rejected с проверкой dataset pairs и reference model requirements.
- [ ] **P2:** ORPO и KTO после DPO baseline и отдельных dataset schemas.
- [ ] **P2/research:** GRPO только с явным reward/verifier, ресурсной оценкой и отдельным UI, не как обычный SFT toggle.
- [ ] **P2:** включить DoRA/rsLoRA после базовой QLoRA/LoRA parity и resource measurements.
- [ ] **P2/experimental:** FFT после checkpoints, memory telemetry и защиты от случайного запуска.
- [ ] **P2:** dynamic quantization, GGUF LoRA и дополнительные compressed formats после универсального merged GGUF.
- [ ] **Не включать в ближайший release:** multimodal, multi-GPU и distributed training до отдельного архитектурного плана.

### 12.3 Evaluation, которая не подменяет качество переносимостью

- [ ] Для каждого run хранить fixed smoke prompts и неизменный held-out test.
- [ ] Сравнивать Base и Adapter при одинаковых tokenizer/template/decoding settings.
- [ ] Показывать loss, task metrics, rule checks и runtime compatibility как разные измерения.
- [ ] Для knowledge claims требовать отдельные факты, отсутствующие в prompt/context, и проверку leakage.
- [ ] Для GGUF проверять как numerical/behavioral drift после conversion, так и загрузку runtime.
- [ ] Сохранять отрицательный результат: «улучшение не обнаружено» является допустимым результатом ПСИ.
- [ ] Не повышать качество модели в release notes на основании одного удачного примера.

## 13. P1 — UI, локализация и эксплуатационная завершённость

- [ ] Закрыть приёмку всех 20 дефектов из раздела 4 на свежем EXE.
- [ ] Добавить полноценную вкладку `Python` и связь `workflow node ↔ code block ↔ run log`; она является обязательной частью каждого recipe, а не developer-only панелью.
- [ ] Добавить graph view конструктора: Model → Dataset → Transform/Split → Train → Evaluate → Export; пользователь может выбрать node, изменить parameters и увидеть обновлённый Python.
- [ ] Оставить простые guided workflows поверх graph: новичок видит готовый recipe, продвинутый пользователь может раскрыть узлы, config и код.
- [ ] Добавить в Training Monitor method/backend, effective config, current step, validation metric, checkpoint и ETA с оговоркой о приближении.
- [ ] Показывать RAM/VRAM peak и фактические artifact paths после завершения.
- [ ] Сделать ошибки actionable: что произошло, какой файл/строка/capability, что можно изменить.
- [ ] Проверить RU/EN динамические statuses, pluralization, dialogs, tooltips, aria и plots.
- [ ] Проверить клавиатурные accelerators именно в Windows/WebView2 при RU и EN раскладках; synthetic JS event недостаточен.
- [ ] Проверить 1154×746 и большие persisted panel sizes для всех research/evaluation views.
- [ ] Не скрывать предыдущий completed run после cancel; явно маркировать его как предыдущий.
- [ ] Обновить Help/README по реальным меню и workflows, включая ограничения текущего native research.
- [ ] В release status указывать tested/not tested configurations, а не предполагать поддержку по наличию кнопки.

## 14. Общая тестовая матрица

### 14.1 Обязательные слои тестов

- [ ] **Unit:** dataset normalize/split, config, fingerprint, model identity, protocol, workflow graph, Python generation, export manifest.
- [ ] **Regression:** все 20 старых дефектов с отдельным scenario ID.
- [ ] **Integration:** local tiny model → train → checkpoint → adapter → merged model.
- [ ] **Generated Python:** syntax/compile, standalone execution и UI ↔ script parity для каждого поддержанного recipe/method/export.
- [ ] **UI native:** свежий Windows EXE/WebView2, RU/EN, keyboard layouts, cancel/restart.
- [ ] **Compatibility:** `.aml` v1, adapter v1/v2, legacy `.mlb`, old completed run.
- [ ] **Export load-back:** PEFT, Safetensors, GGUF; никакого PASS только по наличию файла.
- [ ] **Failure injection:** invalid dataset, missing weights, unsupported arch, OOM, disk full, cancel, worker crash, corrupted output.
- [ ] **Offline:** после подготовки моделей/dependencies обучение не требует скрытого network access.
- [ ] **Security/safety:** no `trust_remote_code` by default, path traversal/ZIP limits, no secret leakage в logs/manifests.

### 14.2 Reference configurations

- [ ] Qwen2.5-0.5B: сохранить как native/reference regression.
- [ ] SmolLM2-135M: сохранить как второй native/reference regression и быстрый CPU smoke.
- [ ] Pythia или другой поддержанный generic model: проверить именно Transformers fallback и понятную capability notice.
- [ ] Один tiny model добавить в новый PEFT trainer tests; не полагаться только на два native research template.
- [ ] CPU smoke обязателен для базового локального контура, даже если полный QLoRA тест требует GPU.
- [ ] CUDA test фиксировать с фактическим GPU/VRAM; 8/16/24/48 ГБ считать тестовыми классами, а не заявленными гарантиями без измерений.
- [ ] Если какой-то класс железа недоступен, отметить `NOT_TESTED`, а не `PASS`.

### 14.3 Критерии численной и поведенческой проверки

- [ ] Для одинакового backend определить допустимые tensor/logit tolerances.
- [ ] Для разных backend не требовать побитового равенства без доказанной determinism policy.
- [ ] Для greedy runtime smoke фиксировать prompts, templates, token limits и versions.
- [ ] Для quantized GGUF отдельно фиксировать ожидаемый drift и failed cases.
- [ ] Сохранять сырые результаты, а не только сводный процент PASS.

## 15. Release gates и порядок выполнения

### Gate A — текущий `main` снова измерим

- [ ] Свежие сборки и все существующие tests запущены.
- [ ] 20 дефектов имеют новые evidence и честные статусы.
- [ ] Naming/docs/internal namespaces приведены к AdaptML/`adaptml`; naming guard и artifact scan не находят старого бренда вне legacy/history allowlist.
- [ ] Историческая GGUF/LM Studio проверка повторена либо явно обозначена как неповторённая.

### Gate B — существующий контур безопасен

- [ ] Held-out split, evaluation rules и adapter fingerprint покрыты regression tests.
- [ ] Все model entry points используют общий loader/capability path.
- [ ] Cancel/crash/resume не разрушают последний completed adapter.
- [ ] Старые `.aml`/adapter versions читаются.

### Gate C — новый SFT baseline готов

- [ ] Dataset snapshot/report/split и run manifest реализованы.
- [ ] Versioned worker protocol и capability registry работают.
- [ ] Единый `WorkflowSpec` управляет UI, validation, worker и Python generator.
- [ ] Вкладка `Python` показывает полный код; standalone `.py` проходит parity test с UI-run.
- [ ] Transformers + PEFT + TRL SFT создаёт interoperable adapter.
- [ ] Checkpoint/resume и load-back tests проходят.

### Gate D — основные методы готовы

- [ ] QLoRA default работает на поддержанной конфигурации.
- [ ] LoRA BF16/FP16 выбирается по device capability.
- [ ] FFT либо реально работает как experimental, либо остаётся disabled.
- [ ] Resource estimates и фактическая telemetry показываются без гарантий по одному числу VRAM.
- [ ] Unsloth optional; отключение не ломает baseline.

### Gate E — экспорт готов

- [ ] PEFT adapter и merged Safetensors проходят независимый load-back.
- [ ] GGUF F16/Q8_0/Q4_K_M проходят supported runtime smoke.
- [ ] Export all и artifact manifest не допускают base-only/partial-success false positive.
- [ ] Текущие pinned GGUF regressions не деградировали.

### Gate F — release candidate

- [ ] Нет незакрытых P0/P1 correctness defects.
- [ ] Каждый поддержанный workflow имеет graph/spec, полный Python projection и успешный standalone parity test; скрытых operation-only кнопок нет.
- [ ] UI RU/EN и Windows keyboard acceptance завершены.
- [ ] Документация соответствует фактическому EXE.
- [ ] Tested/not tested hardware и model matrix опубликованы.
- [ ] Никакие claims о качестве не выходят за фактические evaluation evidence.

## 16. Рекомендуемая последовательность правок

1. **Повторная ПСИ текущего HEAD**, а не новая переработка вслепую: собрать EXE, прогнать tests, обновить 20 статусов.
2. **AdaptML naming + документация + compatibility tests**, чтобы зафиксировать единый продуктовый контур.
3. **Correctness P0**: split/leakage, evaluation, adapter fingerprint, model loader, cancel и сохранность completed runs.
4. **Dataset ingest + deterministic quality + normalized snapshot**; model judge добавить после воспроизводимого базового отчёта.
5. **WorkflowSpec + вкладка `Python`**: единый graph/spec для UI и кода, сохранение `.py`, standalone execution и parity tests.
6. **Worker protocol + run manifest + capabilities**, чтобы новые backends не превратились в разрозненные скрипты.
7. **Transformers + PEFT + TRL SFT**, стандартный adapter и checkpoint/resume.
8. **QLoRA и LoRA**, затем ресурсно-ограниченный FFT; DoRA/rsLoRA включать только после реальной backend-поддержки.
9. **PEFT/merged Safetensors/GGUF export**, load-back tests и Export all с manifest; каждый этап сразу отображается Python-кодом.
10. **Optional Unsloth и дополнительные recipes** — после parity и стабильного основного пути; CPT/DPO/ORPO/KTO/GRPO не смешивать с первым релизом нового trainer.

## 17. Явные non-goals ближайших этапов

- Не переписывать native research и desktop UI только ради перехода на Python trainer.
- Не делать вкладку `Python` декоративным viewer или генерировать pseudocode, который нельзя запустить.
- Не требовать от пользователя обязательного ручного программирования: guided UI остаётся основным простым путём, а Python делает его прозрачным и расширяемым.
- Не удалять существующий `.aml`, legacy `.mlb` reader или собственный adapter reader без migration window.
- Не делать Unsloth обязательным для CPU/базового Transformers path.
- Не добавлять одновременно все RL methods до стабильного SFT и evaluation.
- Не называть model-assisted dataset score объективной оценкой качества.
- Не обещать поддержку произвольной HF architecture, multimodal или multi-GPU без capability tests.
- Не считать успешный GGUF export доказательством дообучения.
- Не закрывать старые QA defects по одному чтению исходников.

## 18. Итоговый минимальный продуктовый путь

Целевой путь, который должен работать end-to-end перед расширением методов:

- [ ] Пользователь выбирает локальную поддержанную модель и видит её фактические capabilities.
- [ ] Загружает файл поддержанного формата, проверяет mapping/preview и получает воспроизводимый quality report.
- [ ] Фиксирует normalized dataset и непересекающийся split.
- [ ] Видит собранный workflow как понятный graph/цепочку узлов и может открыть каждый параметр.
- [ ] На вкладке `Python` видит полный исполняемый код всех стадий, копирует/сохраняет `.py` и при желании запускает его без desktop UI.
- [ ] Выбирает QLoRA/LoRA, видит resource preflight, effective config и соответствующие изменения Python-кода.
- [ ] Запускает обучение, наблюдает метрики, может отменить и возобновить из checkpoint.
- [ ] Получает стандартный PEFT adapter с run/artifact manifest.
- [ ] Сравнивает Base/Adapter на held-out evaluation без смешения semantic/rules/runtime результатов.
- [ ] Экспортирует PEFT, merged Safetensors и/или GGUF с независимыми статусами.
- [ ] Загружает экспортированный artifact поддержанным runtime и получает честный отчёт о переносимости и качестве.
- [ ] Сохраняет весь проект в `.aml`, закрывает AdaptML и открывает его без потери identity, split, reports и artifacts.
