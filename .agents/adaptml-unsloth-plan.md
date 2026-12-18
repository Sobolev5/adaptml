# План доработки AdaptML по методам Unsloth

Дата анализа: 2026-12-10  
Статус: проектный план, реализация не начата  
Область: локальное обучение, оценка, экспорт и запуск текстовых LLM

Название продукта — **AdaptML**. Собственные файлы адаптеров используют расширение **`.aml`**; необходимо сохранить совместимость с существующими версиями `.aml` v1/v2.

## 1. Решение в одном абзаце

Не переписывать AdaptML на Unsloth и не делать Unsloth обязательной зависимостью. Сначала устранить дефекты текущего контура обучения и оценки, затем построить воспроизводимый baseline на Hugging Face Transformers + PEFT + TRL. Unsloth подключать как отдельный, версионированный и необязательный training backend с автоматическим определением возможностей и A/B-сравнением против baseline. Rust/Candle остаётся research/inference engine; Python worker становится единым протоколом для расширенного обучения. Новые алгоритмы добавлять только после стандартного PEFT-экспорта, универсального HF → GGUF pipeline и доказанной оценки качества на непересекающемся test-наборе.

**Итоговый контур первого рабочего релиза:**

1. Три понятных основных варианта: **QLoRA по умолчанию**, LoRA и скрытый experimental FFT; DoRA/rsLoRA — только Advanced-надстройки после baseline.
2. Локальная модель и произвольный пользовательский файл проходят content-aware ingest, preview/mapping, нормализацию и обязательный deterministic quality report; оценка локальной нейросетью остаётся вспомогательной.
3. Единый SFT baseline обеспечивает честный split/eval, checkpoints, мониторинг и A/B base/candidate; прикладные карточки лишь подбирают версионированный recipe и не подменяют проверку качества.
4. Результат экспортируется как PEFT adapter, merged Safetensors и выбранные GGUF; Export all переиспользует промежуточные файлы, а manifest и независимые runtime tests подтверждают переносимость.
5. CPT и DPO идут следующими; ORPO/KTO, GRPO, DoRA/rsLoRA, Dynamic quantization, GGUF LoRA и compressed serving-форматы не блокируют первый рабочий SFT/QLoRA/export контур.

## 2. Что означает снимок Unsloth для AdaptML

Снимок полезен как карта возможностей, но не как готовая спецификация:

- LoRA/QLoRA, SFT и continued pretraining — разные режимы обучения, а не варианты одного переключателя «качества».
- DPO, ORPO, KTO и GRPO требуют других данных и других метрик, чем SFT.
- Dynamic 4-bit — это схема квантования с выборочным сохранением чувствительных параметров в более высокой точности, а не синоним обычного NF4.
- LoRA adapter, merged Safetensors и GGUF — разные артефакты. vLLM — inference/serving runtime, а не формат весов.
- Поддержка семейства моделей не означает поддержки каждой архитектуры, модальности, режима обучения и экспорта одновременно.
- Заявления об ускорении и экономии VRAM зависят от модели, GPU, версии стека, длины контекста и конфигурации. В AdaptML нельзя заранее обещать «2×» или «без потери точности».
- Актуальные материалы Unsloth шире старого тезиса «одна NVIDIA GPU»: заявлены разные платформы и multi-GPU, но каждую комбинацию нужно проверять отдельно.
- Лицензии неоднородны: Unsloth Core распространяется под Apache-2.0, а Studio и отдельные компоненты — под AGPL-3.0. Интерфейс Studio и его код нельзя без проверки переносить в продукт.

## 3. Исходное состояние AdaptML

Проверены исходники `adaptml` и локальный архив приёмки 2026-12-04, который не отслеживается в Git.

| Область | Что есть сейчас | Основное ограничение |
|---|---|---|
| Приложение | Rust, Candle, WebView2, встроенные HTML/JS/CSS; Python/PyTorch для многослойного обучения | Нет единого расширяемого backend-контракта для новых trainer'ов |
| Quick | Собственный LoRA только для `lm_head` | Не эквивалент полноценному SFT по attention/MLP-слоям |
| Standard | `q_proj`, `k_proj`, `v_proj`, `o_proj` всех слоёв | Жёстко заданная схема target modules |
| Extended | Attention + `gate_proj`, `up_proj`, `down_proj` | Нет capability registry под конкретную архитектуру |
| Адаптер | Собственный F32 Safetensors, metadata `adaptml.lm_head_lora`, версии 1/2 | Не стандартный Hugging Face PEFT adapter |
| Загрузка обучения | `AutoModelForCausalLM`, `torch.float32`, `attn_implementation="eager"`, локальные файлы | База целиком загружается в FP32; нет QLoRA и оптимизированного attention |
| Цикл обучения | Собственный `LoRALinear`, AdamW, clipping 1.0, обработка по одному примеру | Нет gradient accumulation/checkpointing, packing, response-only masking и preference/RL trainer |
| Лимиты | Rank 1–8, epochs 1–12, до 48 train+validation, до 420 кешированных токенов | Подходят для демонстрации, но не для полноценного fine-tuning |
| Проверка backend | Сравнение native/PyTorch по top-8 logits с допуском 0.05 | Полезно как smoke-test, но не доказывает эквивалентность обучения |
| Модели | Generic Transformers generation; строгие ограничения native research tools | Несколько путей загрузки и разные фактические возможности |
| Шаблоны | Native ChatML-поведение фактически задано для Qwen и SmolLM | Нет универсального использования tokenizer chat template |
| Экспорт GGUF | Два pinned-шаблона: SmolLM2-135M и Qwen2.5-0.5B; merged F16; SHA-256 | Это не универсальный HF → GGUF pipeline |
| Качество | Для Qwen показано ограниченное улучшение отдельных сценариев; для Smol общего улучшения в основном нет | Loss нельзя приравнивать к качеству или переносимости |
| QA | 20 открытых дефектов, приёмка не пройдена | Расширение функций сейчас закрепит ненадёжный контур |

### Блокирующие дефекты, которые нельзя потерять в новом backlog

- `TRAIN-001`: ложная утечка train/validation из-за общего контракта.
- `EVAL-001`: ручной Accept может скрыть нарушение правил оценки.
- `EXPORT-001`: свежая HF-модель не проходит до GGUF без ручного шаблона.
- `MODEL-002`: различаются пути загрузки модели.
- `UI-001`: нечитаемая таблица.

`EXPORT-001` в этапе 0 должен получить честную диагностику unsupported path и отсутствие ложного success; полноценное универсальное решение выполняется в этапе 3.

## 4. Разбор методов и их применимость

| Метод / возможность | Что делает и какие данные нужны | Что потребуется AdaptML | Метрики приёмки | Приоритет |
|---|---|---|---|---|
| **SFT + LoRA** | Замороженная база и обучаемые low-rank матрицы. Данные: instruction/output или conversations с корректным chat template | Стандартный PEFT, выбор target modules, response-only loss, mixed precision, accumulation, checkpointing, нормальные dataset limits | Held-out task quality, формат ответов, регрессии общих навыков, loss только как диагностика | **P0** |
| **QLoRA** | LoRA поверх замороженной 4-bit базы; в исходном методе NF4, double quantization и paged optimizers | BitsAndBytes/совместимый backend, BF16/FP16 compute, capability detection, проверка merge/export | Память и скорость против LoRA, то же качество на одинаковых данных, отсутствие скрытого fallback | **P1** |
| **DoRA — надстройка** | Разделяет вес на magnitude и direction; LoRA обновляет направление. Может комбинироваться с квантованной базой, но не является заменой QLoRA | `use_dora` в поддержанном PEFT/backend, проверка trainable state, merge/reload и совместимости с Unsloth | Качество против обычного LoRA/QLoRA при том же бюджете, дополнительное время и память; никакого гарантированного «почти Full SFT» | **P2**, после baseline |
| **rsLoRA — надстройка** | Меняет scaling с `lora_alpha / r` на `lora_alpha / sqrt(r)`; особенно релевантно при экспериментах с высоким rank | `use_rslora`, запись фактического scaling в manifest, тесты save/reload/merge и сочетания с QLoRA/DoRA | Стабильность и held-out качество против обычного scaling при одинаковых rank/alpha/LR; `r ≥ 64` — подсказка, не жёсткий порог | **P2**, после baseline |
| **Continued pretraining (CPT)** | Продолжает языковое моделирование на сыром доменном тексте; это не instruction tuning | Raw corpus JSONL/text, streaming, packing с корректными границами, длительные runs, контроль catastrophic forgetting | Domain perplexity/задачи + фиксированный general eval; сравнение base/SFT/CPT | **P1**, после SFT/export |
| **DPO** | Прямая оптимизация по парам `prompt/chosen/rejected`; использует policy и frozen reference, коэффициент β | Контракт preference dataset, TRL DPO, reference memory policy, защита от дублирования chosen/rejected | Reward accuracy/margin, KL, held-out preference win rate, длина и качество генераций | **P1**, первый preference-метод |
| **ORPO** | Объединяет SFT loss и odds-ratio preference penalty; reference model не нужна | Отдельный trainer и UI-режим, те же пары chosen/rejected, настройка веса preference-компоненты | NLL + odds/reward metrics, сравнение с SFT и SFT→DPO при равном бюджете | **P2** |
| **KTO** | Использует бинарную оценку desirable/undesirable, обязательные пары не нужны | Другой dataset schema, контроль баланса классов, reference/KL-диагностика согласно выбранной реализации | Метрики по классам, KL, качество на held-out, устойчивость к дисбалансу | **P2** |
| **GRPO** | Для одного prompt сэмплирует группу ответов, нормализует их rewards и оптимизирует policy без critic; KL к reference остаётся в objective | Prompt set, воспроизводимые reward functions/verifiers, групповая генерация, reference policy, управление сэмплированием, большой compute budget | Reward и pass@1 на held-out, KL, response length, reward hacking, zero-variance groups, seeds | **P2**, последним |
| **Dynamic 4-bit** | Model-specific quant plan: чувствительные слои/тензоры остаются точнее остальных | Calibration dataset, per-tensor quant plan, универсальный GGUF pipeline, сравнение со стандартными Q4_K_M/Q8_0/F16 | Качество на калибровочно-независимом test, размер, RAM/VRAM, tokens/s | **P2** |
| **PEFT adapter export** | Малый adapter, который требует ровно указанную базу | `adapter_config.json`, adapter Safetensors, tokenizer/chat metadata, base revision и hashes | Загрузка независимым PEFT, повторный merge, round-trip и совместимость .aml v1/v2 | **P0** |
| **Merged 16-bit Safetensors** | Adapter встраивается в полную базу для автономной модели | Диск/RAM preflight, атомарная запись, полный config/tokenizer/generation metadata | Transformers load, generation smoke, hashes, сравнение adapter-vs-merged | **P1** |
| **GGUF** | Формат для llama.cpp, Ollama, LM Studio; квантование — отдельный выбор | Pinned llama.cpp converter/quantizer, поддержка architecture matrix, никаких новых hardcoded templates | Реальный запуск во всех заявленных runtime, chat template, Unicode RU/EN, deterministic prompt smoke | **P1** |
| **vLLM compatibility** | Serving совместимого HF/PEFT артефакта; не отдельный формат экспорта | Отдельная проверка версии runtime и model architecture, merged или LoRA serving | Реальный server startup, chat request, adapter selection если заявлен | **P2** |
| **Мультимодальность** | Image/text и другие модальности требуют processor, data collator и model-specific targets | Отдельный modality contract и capability registry; не выдавать текстовый AutoModel path за поддержку vision | Отдельные vision datasets/eval/export/runtime tests | **P2**, после текстового контура |

### Важные различия для UI

1. **SFT** отвечает на вопрос «как нужно отвечать».
2. **CPT** отвечает на вопрос «какой язык/доменный корпус нужно дополнительно усвоить».
3. **DPO/ORPO/KTO** отвечают на вопрос «какие ответы предпочтительнее».
4. **GRPO** отвечает на вопрос «как максимизировать проверяемый reward», и не заменяет SFT по умолчанию.
5. **Квантование** меняет представление весов и стоимость запуска, но не является самостоятельным методом обучения.

Для обычного пользователя начальный сценарий должен оставаться простым: выбрать базу → SFT LoRA/QLoRA → проверить качество → экспортировать. Остальные методы должны быть продвинутыми режимами с объяснением требований к данным.

### 4.1. Предложение по UX: три основных варианта и Advanced

Это предложение для последующего дизайн-и-технического review, а не уже утверждённый UI.

#### Главный список режимов

Оставить только три варианта, непосредственно влияющих на представление базы и потребление VRAM:

| Вариант | Состояние и черновая подпись | Обязательное уточнение |
|---|---|---|
| **QLoRA (4-bit)** | **По умолчанию / Recommended**, если backend и модель поддержаны. «Экономия VRAM, подходит для карт 8–16 ГБ» | 8–16 ГБ — ориентир для части небольших моделей, а не гарантия. Рядом показывать оценку для выбранных модели, контекста и batch; при несовместимости выбрать доступный baseline с объяснением |
| **LoRA (16-bit / BF16)** | Не квантовать базу; обучать adapter. Безопасная подпись: «Без 4-bit квантования базы; обычно требует больше VRAM. Ориентир: 24+ ГБ» | Не обещать «максимальную точность»: LoRA не всегда превосходит QLoRA, а BF16/FP16 и итоговое качество зависят от оборудования и задачи. 24+ ГБ — heuristic, не универсальное требование |
| **Full Fine-Tuning — Experimental / опционально** | Полное обновление весов. Может быть скрыт за Advanced или disabled. При нехватке: «Недостаточно видеопамяти для текущей конфигурации» | Порог 48+ ГБ допустим только как консервативный начальный heuristic. Окончательное решение принимает preflight по модели и параметрам; на маленькой модели FFT может быть возможен и с меньшей VRAM, а на большой — недоступен и с 48 ГБ |

Доступность и подсказка должны учитывать как минимум число параметров, dtype/quantization, trainable parameters, optimizer states, длину контекста, micro-batch, target modules, gradient checkpointing и фактически доступную, а не только установленную VRAM. До запуска показывать estimate и запас; при нехватке предлагать уменьшить context/micro-batch/rank или выбрать QLoRA. Нельзя разблокировать режим по одному признаку «у GPU 48 ГБ».

#### Advanced: DoRA и rsLoRA

DoRA и rsLoRA размещать не в главном списке, а в сворачиваемом блоке **«Расширенные настройки / Advanced»** для adapter-based режимов:

- `[ ] Use DoRA (Weight-Decomposed LoRA)`  
  Безопасный tooltip: «Разделяет вес на magnitude и direction. Может улучшить качество относительно LoRA, но увеличивает стоимость обучения; результат проверяется на вашей задаче».  
  Не использовать без оговорки «повышает качество ближе к Full SFT» — это возможный результат отдельных экспериментов, а не гарантия.
- `[ ] Use rsLoRA (Rank-Stabilized LoRA)`  
  Tooltip: «Меняет scaling на `alpha / sqrt(rank)`; попробуйте при экспериментах с высоким рангом, например `r ≥ 64`, и сравните с обычным LoRA».  
  Высокий rank — повод для A/B-проверки, а не обязательное условие; размер датасета сам по себе не определяет необходимость rsLoRA.

Правила отображения и совместимости:

1. Оба toggles по умолчанию выключены.
2. Для Full Fine-Tuning они скрыты или disabled, поскольку там нет LoRA-надстройки.
3. Для LoRA/QLoRA показываются только при поддержке выбранной версии PEFT/backend и target modules.
4. Сочетания `QLoRA + DoRA`, `QLoRA + rsLoRA` и `DoRA + rsLoRA` допускаются только после отдельных train/save/reload/merge тестов; неподдержанное сочетание блокируется с причиной.
5. Для Unsloth поддержка не предполагается автоматически: каждая комбинация должна присутствовать в capability registry, иначе используется HF PEFT baseline.
6. Manifest сохраняет `use_dora`, `use_rslora`, rank, alpha, фактический scaling, backend version и quantization config.
7. Экспорт обязан проверить сохранение DoRA magnitude и rsLoRA scaling, независимый adapter reload и merged quality.

**DoD для UX-предложения:** QLoRA остаётся рекомендуемым только на совместимых конфигурациях; VRAM-подписи сопровождаются фактическим estimate; недоступный FFT объясняет конкретную причину; DoRA/rsLoRA не меняют основной метод в отчёте и проходят A/B против обычного LoRA/QLoRA без обещаний качества.

### 4.2. Предложение по информационной архитектуре: задача → trainer → ресурсы

Разделить три уровня, чтобы не смешивать пользовательскую цель, objective и представление весов:

1. **Прикладной сценарий** — карточка на главном экране: Tool Calling, JSON, RAG, стиль, alignment, код, reasoning или классификация. Она открывает подходящий dataset wizard, валидаторы и eval template.
2. **Trainer** — SFT, CPT, Preference (DPO/ORPO/KTO) или RL (GRPO). Этот уровень определяет структуру данных и функцию потерь.
3. **Execution profile** — QLoRA/LoRA/FFT, precision, context, batch, rank и Advanced-надстройки DoRA/rsLoRA. Этот уровень определяет ресурсы и численное поведение.

Карточка может предложить versioned recipe, но не должна незаметно включать DoRA/rsLoRA или GRPO. До доказанного A/B-выигрыша эти надстройки остаются выключенными. Значения `r`, learning rate, epochs и context из заметок — стартовые гипотезы для экспериментов, а не универсальные настройки. Утверждение «SFT закрывает 85% задач» в UI и документацию не переносить без собственной оценки.

#### Черновая матрица прикладных сценариев

| Карточка | Начальный recipe | Dataset и обязательная оценка | Что требует отдельного обоснования |
|---|---|---|---|
| **Tool Calling / Агенты** | SFT; QLoRA или LoRA по preflight | Messages + versioned tool schemas + вызовы/результаты; exact tool name, schema-valid arguments, полный task success | `DoRA`, `r=32` и tool-specific template — только после проверки на выбранной модели |
| **Structured Output (JSON)** | SFT; QLoRA как типичный memory profile | JSON Schema, эталонные значения и негативные примеры; validity, exact/field accuracy, отсутствие лишнего текста | GRPO допустим позже с deterministic validator; ни DoRA, ни высокий rank не нужны по умолчанию |
| **RAG-ассистент / База знаний** | SFT на контекстно-зависимых ответах; отдельный retrieval runtime | Контексты, релевантные и distractor-документы, ссылки на источники; faithfulness, answer correctness, retrieval recall и abstention | RAFT-подобная генерация данных — отдельный recipe. SFT не гарантирует отсутствие галлюцинаций; Chroma/Qdrant и `context=4096+` не являются обязательными для всех задач |
| **Стиль, тон и техподдержка** | SFT; QLoRA/LoRA; `r=16–32` можно исследовать как начальный диапазон | Регламенты, диалоги и контрпримеры; rubric-based + human review, safety/policy regression | Число эпох и rank выбираются по held-out результату, а не фиксируются заранее |
| **Исправление ошибок / Alignment** | SFT при наличии исправленных ответов; DPO/ORPO при парах; KTO при бинарных метках | Данные должны соответствовать выбранному trainer; отдельные tests на повторы, отказ от шаблонных фраз, JSON/факты | ORPO — не универсальная замена SFT/DPO. «Низкий LR=5e-5» и отсутствие второй модели не гарантируют лучший результат или минимальную общую стоимость |
| **Код и Text-to-SQL** | SFT; далее verifier-based GRPO при наличии безопасных tests | Parser/compile checks; SQL на read-only fixture database; код только в sandbox; functional correctness, а не similarity строки | `DoRA`, `r=32–64`, `context=4096–8192` и GRPO — экспериментальные профили, не дефолт |
| **Рассуждения / Reasoning** | Сначала SFT на проверенных решениях; GRPO только при надёжном verifier | Held-out задачи, final-answer accuracy, validity и resource budget | Не требовать от пользователя публикации скрытой цепочки рассуждений. `rsLoRA`, `r=64`, `context=8192+` и GRPO требуют отдельного доказательства выигрыша |
| **Классификатор / Роутер** | SFT с короткой меткой в рамках текущего causal-LM контура | Stratified split по классам; accuracy/macro-F1, confusion matrix, unknown/ambiguous cases | `context=512` и `r=8` — возможный лёгкий профиль, но реальная длина входа и сложность классов важнее |

Первыми после SFT baseline логично собрать **Structured Output**, **Стиль/техподдержка** и **Классификатор**: они используют один trainer и дают понятные проверки. Tool Calling требует versioned tool schema; RAG — retrieval/eval контура; Code/SQL — sandbox; Reasoning с GRPO относится к позднему P2.

### 4.3. Предложение по полному циклу проекта в десктопном UI

#### Шаг 1. Модель и оборудование

- Выбор локальной папки или явное скачивание из Hugging Face; offline/local source не заменяется сетевым без действия пользователя.
- Единый model resolver, проверка hashes/revision и capability report.
- До выбора trainer показать estimate VRAM/RAM/disk и допустимые execution profiles.
- Если 16-bit LoRA не помещается, предложить QLoRA или уменьшение context/batch с объяснением компромиссов; не менять режим молча.

#### Шаг 2. Конструктор и валидатор датасета

Полный ingest и двухуровневый quality report описаны в разделе 4.4.

- JSONL/CSV/Parquet через schema mapping, а не угадывание колонок; preview исходной и normalized записи.
- Поддержать raw text, instruction, conversations, preference и prompt+verifier только для соответствующего trainer.
- Показывать фактический tokenizer chat template и rendered sample до запуска; template hash попадает в manifest.
- Подсветка слишком длинных/пустых/битых записей, неизвестных ролей, невалидных JSON/tool calls и дублей.
- До tokenization выполнять group/content split, dedup/decontamination и immutable test; показать число удалённых/отклонённых записей.
- Явная политика truncation: пользователь видит, какая часть потенциально обрезается; молча обрезать ответ недопустимо.

#### Шаг 3. Training Monitor

- Раздельные train/validation curves, learning rate, step/epoch, elapsed/throughput и последний checkpoint.
- Peak/current VRAM и RAM, utilization; температура GPU — optional telemetry с честным `N/A`, если датчик недоступен.
- Автоматические атомарные checkpoints; ручной «Сохранить checkpoint» не заменяет resume-safe state.
- Cancel/pause/resume по возможностям backend; ошибки и логи доступны без потери последнего хорошего adapter.
- Loss не оформлять как единственный индикатор улучшения качества.

#### Шаг 4. A/B Playground

- Два параллельных ответа: base и candidate; одинаковые messages, template, decoding, max tokens и seed, когда sampling применим.
- Сохранять model/adapter revisions и весь decoding config в transcript.
- Показывать latency/tokens/s и validation results; для JSON/tool/SQL подключать соответствующий verifier.
- Ручная оценка полезна, но не отменяет immutable test и machine-checkable failures.
- Не делать вывод о качестве по одному удачному примеру; предусмотреть запуск заранее заданного eval set.

#### Шаг 5. Экспорт результата

- **Adapter only:** стандартный `adapter_model.safetensors` + config/tokenizer/base revision/hashes. Размер зависит от rank, target modules и модели; не обещать всем «50–200 МБ».
- **Merged model:** полная автономная Safetensors-модель с preflight диска/RAM и reload test.
- **GGUF:** F16/Q8_0/Q4_K_M и другие поддержанные методы через pinned converter; реальные smoke-tests в заявленных Ollama/LM Studio/llama.cpp.
- Экспорт доступен только для выбранного проверенного checkpoint; failed export не затирает предыдущий результат.

**Общий DoD продуктового цикла:** пользователь может пройти путь от локальной модели и валидного набора до A/B и независимо загруженного артефакта; каждая автоматическая настройка видна в recipe/manifest, а неподдерживаемые функции имеют понятную причину вместо молчаливого fallback.

### 4.4. Загрузка произвольного файла и оценка качества датасета

**Продуктовая идея:** пользователь перетаскивает локальный файл с произвольным расширением, программа пытается распознать содержимое, показывает normalized preview и формирует отчёт о качестве. Даже простая проверка обязательна; оценка нейросетью — дополнительный, отключаемый слой.

#### 4.4.1. Ingest: произвольное расширение, но не безграничный формат

1. Определять содержимое по magic bytes и пробному декодированию, а не доверять только расширению.
2. Нативно поддержать JSONL/JSON, CSV/TSV, Parquet, TXT и Markdown. PDF/DOCX и OCR — отдельные extractor capabilities с собственными проверками, а не обещание «любой файл».
3. Для текстового fallback проверять BOM/UTF-8/UTF-16 и допустимые legacy encodings; показывать preview до подтверждения. Бинарный или повреждённый контент отклонять с причиной.
4. Большие файлы читать потоково; ограничивать размер/число записей только явными настройками и заранее показывать лимиты.
5. Не обучаться непосредственно на исходном файле: создать immutable normalized snapshot с source hash, parser version, mapping и record provenance.
6. Для свободного текста предлагать CPT raw corpus. Автоматически превращать произвольный документ в instruction/response пары только по отдельному действию и с отдельной проверкой синтетических примеров.
7. Для таблиц пользователь подтверждает column mapping и роли полей. Нельзя незаметно угадывать `prompt`, `completion`, `chosen` или `rejected`.
8. Файл не отправляется внешнему API без явного действия пользователя; парсинг и локальная model-assisted оценка работают offline.

#### 4.4.2. Обязательный базовый quality report без нейросети

Проверки выполняются для всего набора и не зависят от доступности GPU:

- процент успешно разобранных записей, ошибки парсинга, пустые поля и replacement characters;
- exact/near duplicates, противоречивые метки и пересечения train/validation/test;
- token length distribution, превышения context и потенциально обрезанные ответы;
- допустимые роли, структура messages, сбалансированность классов и распределение источников;
- повторяющийся boilerplate, чрезмерные повторы, HTML/noise и подозрительно короткие/длинные ответы;
- scenario-specific validators: JSON Schema, tool arguments, SQL parse/read-only tests, preference chosen≠rejected;
- язык/смешение алфавитов как диагностика, а не автоматический признак плохого качества.

Отчёт должен содержать **pass / warning / fail по измерениям**, количество затронутых записей и кликабельные примеры. Нельзя свести всё к одному среднему баллу, который скроет битые 20% данных. Structural fail, test leakage и невозможность нормализации блокируют запуск; эвристические warning можно подтвердить, но предупреждение остаётся в run report.

#### 4.4.3. Optional model-assisted оценка

Можно использовать выбранную локальную базовую модель, в том числе ту же, которая будет обучаться, как дешёвого помощника для разметки:

- оценивать понятность prompt, полноту/релевантность ответа, соответствие стилю и наличие очевидного шаблонного мусора;
- возвращать строго structured result: per-dimension labels/scores, короткое обоснование и evidence span из записи;
- для RAG оценивать groundedness только относительно предоставленного контекста, не выдумывая внешние факты;
- запускать на стратифицированной выборке больших datasets; показывать sample size и долю фактически проверенных записей;
- сохранять judge model/revision, prompt/rubric version, decoding, seed, coverage и отчёт hash;
- позволять пользователю просмотреть flagged examples, исключить запись или оставить её с видимым override.

Ограничения, которые нужно явно показать в UI:

1. **Самооценка той же модели не является независимой проверкой.** Возможны self-preference, пропуск собственных систематических ошибок и ложная уверенность.
2. Модельный балл не проверяет фактическую истинность без надёжного источника и не отменяет deterministic validators.
3. Нельзя автоматически удалять записи только по мнению judge: сначала preview и обратимое исключение.
4. Judge нельзя использовать как единственный held-out evaluator того же обученного adapter.
5. Если judge недоступен или выдаёт невалидный результат, базовый quality report всё равно работает; статус — `model_review_unavailable`, а не молчаливый pass.

Для первой версии достаточно deterministic report + optional review небольшой выборки локальной моделью. Более сильный независимый judge, калиброванный на размеченной пользователем выборке, рассматривается позже. Пороги автоматической фильтрации появляются только после проверки согласия judge с человеческой разметкой.

#### 4.4.4. Definition of Done

- Файл с неизвестным расширением, но валидным текстом корректно распознаётся по содержимому; битый бинарный файл не попадает в обучение.
- Пользователь видит исходную и normalized записи, mapping, отклонённые строки и причины.
- Датасет имеет source/snapshot/test hashes и воспроизводимый quality report.
- Model-assisted оценка локальна, отменяема, сохраняет coverage/config и не принимает независимых решений о качестве.
- RU/EN, смешанные языки, длинные записи, дубли, malformed JSON/CSV, невалидный judge output и большой streaming file покрыты тестами.
- Ни одна эвристика или model score не скрывает machine-checkable fail и не превращается в утверждение «датасет качественный» без оговорок.

## 5. Целевая архитектура

### 5.1. Единый версионированный worker protocol

Rust orchestrator запускает изолированный Python worker и обменивается с ним структурированными сообщениями. Версия протокола обязательна.

Минимальные операции:

- `capabilities`: оборудование, backend versions, поддерживаемые модели/алгоритмы/экспорт.
- `validate`: проверка base model, dataset, template, памяти, диска и параметров до старта.
- `train`: SFT/CPT/preference/RL с единым run manifest.
- `evaluate`: одинаковый immutable test для base и candidate.
- `export`: adapter/merged/GGUF с отдельным artifact manifest.
- `cancel`: кооперативная отмена с безопасным сохранением checkpoint.

Минимальные события:

- `started`, `progress`, `metric`, `checkpoint`, `artifact`, `completed`, `cancelled`, `error`;
- monotonic step/timestamp, текущий этап, ETA только при достаточных данных;
- peak RAM/VRAM, tokens/s, elapsed time, сохранённые пути и коды ошибок;
- понятное различие `unsupported`, `failed`, `cancelled` и `completed`.

Нельзя возвращать success по одному факту создания файла.

### 5.2. Два training backend, один контракт

**Baseline: Transformers + PEFT + TRL**

- обязателен для расширенного Python-контура;
- версии фиксируются lockfile и проверяются при запуске;
- служит эталоном совместимости и численного сравнения;
- не зависит от Unsloth.

**Optional: Unsloth**

- включается только при наличии совместимой модели, ОС, GPU и версий;
- не заменяет dataset/eval/export contracts;
- работает в отдельном процессе и окружении, потому что применяет model-specific patches и чувствителен к Transformers/TRL/Triton;
- при недоступности честно предлагает baseline, а не молча меняет алгоритм;
- любое преимущество подтверждается локальным A/B benchmark.

### 5.3. Capability registry

Для каждой модели фиксировать:

- `architecture`, `model_type`, base revision и source hash;
- modality: text/vision/audio;
- tokenizer и фактический chat template;
- допустимые LoRA target modules и modules to save;
- поддержку LoRA, QLoRA, Full Fine-Tuning, CPT, DPO/ORPO/KTO/GRPO;
- поддержку DoRA/rsLoRA и каждого разрешённого сочетания с базовым режимом;
- поддержку baseline/Unsloth и ограничения dtype/device;
- поддержку merged/GGUF/vLLM и требуемые версии converter/runtime;
- известные ограничения длины контекста и памяти.

Неизвестная комбинация должна быть `unsupported` с причиной, а не «вероятно работает».

### 5.4. Неизменяемый run manifest

Каждый запуск сохраняет:

- run ID, timestamp, случайный seed и статус;
- scenario ID, recipe version и все пользовательские overrides, если запуск начат с прикладной карточки;
- путь и revision базовой модели, hashes конфигурации и весов;
- dataset source/snapshot hashes, parser/mapping versions, quality report и template hash;
- правила split/decontamination; для model-assisted review — judge model/revision, rubric, decoding, seed и coverage;
- algorithm, backend, все гиперпараметры и версии пакетов;
- hardware/OS, dtype, quantization config;
- checkpoints, метрики, отмену/ошибки и итоговые artifact hashes;
- ссылку на базовый адаптер для preference/RL-цепочек.

Это позволит воспроизвести результат и не смешивать несовместимые адаптеры и базы.

## 6. Поэтапный план

### Этап 0 — P0: восстановить доверие к обучению и оценке

**Цель:** до добавления алгоритмов получить корректные split, оценку, загрузку и статус операций.

Задачи:

1. Исправить `TRAIN-001`: split по исходному примеру/группе и content hash до template rendering и tokenization; запретить пересечения train/validation/test.
2. Исправить `EVAL-001`: ручной Accept не изменяет machine-checkable нарушения; нарушение остаётся видимым и блокирует автоматический pass.
3. Ввести immutable held-out test, недоступный для обучения и подбора гиперпараметров.
4. Сравнивать base, существующий .aml-адаптер и candidate на одинаковых prompt/decoding settings.
5. Исправить `MODEL-002`: единый model resolver/validator либо явный общий слой capability/integrity для всех путей.
6. Исправить `UI-001`: читаемые колонки, переносы, tooltip/детали и RU/EN-тексты ошибок.
7. Для `EXPORT-001` убрать ложный успех и заранее сообщать о неподдерживаемой архитектуре.
8. Сохранить текущий .aml v1/v2 import и прежние адаптеры; никаких destructive migrations.
9. Зафиксировать baseline качества SmolLM2 и Qwen2.5, не утверждая улучшение там, где его нет.

**Основные модули:** dataset/split и evaluation contracts, `src/training.rs`, `src/training/multilayer.rs`, `tools/lora_train.py`, model loading/resolution, export validation, embedded UI, QA fixtures.

**Definition of Done:**

- пересечения split обнаруживаются автоматическими тестами, включая одинаковый текст в разных исходных записях;
- machine-checkable fail нельзя скрыть ручным Accept;
- base/candidate report содержит одинаковые prompts, template, decoding и test hash;
- ошибочные/неподдерживаемые операции не помечаются успешными;
- перечисленные P1-дефекты закрыты или повторно классифицированы с доказательствами;
- старые .aml-файлы открываются, предыдущий adapter не перезаписывается при неудаче.

### Этап 1 — P0: стандартный SFT LoRA baseline

**Цель:** заменить демонстрационный Python loop на воспроизводимый PEFT SFT, сохранив Candle research path.

Задачи:

1. Реализовать worker protocol и run manifest.
2. Добавить dataset schemas:
   - SFT instruction: `instruction`, optional `input`, `output`;
   - SFT conversation: `messages` с ролями;
   - внутренний normalized record с provenance и hash.
3. Использовать tokenizer `apply_chat_template`; если template отсутствует, требовать явный выбор/подтверждение шаблона, а не молча применять ChatML.
4. Добавить response-only loss masking и проверки special tokens/EOS.
5. Перейти к стандартному `LoraConfig`/PEFT adapter; target modules выбирать из capability registry.
6. Добавить gradient accumulation, gradient checkpointing, BF16/FP16 по поддержке GPU, scheduler/warmup, configurable max steps/epochs/context.
7. Packing сделать отдельной опцией; проверить attention/document boundaries и masking, не объединять образцы бездумно.
8. Сохранять checkpoints атомарно, поддерживать cancel/resume и свободное место на диске.
9. Экспортировать стандартный PEFT adapter с tokenizer/config/base revision и hashes.
10. Добавить конвертер существующего .aml v1/v2 → PEFT только там, где mapping доказан; иначе сохранять legacy read-only режим.
11. Сформировать отчёт base vs SFT: loss отдельно, task/general quality отдельно, ресурсы отдельно.

**Definition of Done:**

- независимый Python smoke-test загружает adapter через PEFT без AdaptML;
- adapter нельзя применить к другой base revision без явного предупреждения;
- одинаковый seed/config даёт воспроизводимый run в пределах заранее зафиксированных численных допусков;
- cancellation не оставляет повреждённый «последний хороший» adapter;
- RU/EN multi-turn data, длинные записи, пустые поля и неверные роли покрыты тестами;
- качество оценивается на unseen test, а не только по train/validation loss.

### Этап 2 — P1: QLoRA baseline и измеримый Unsloth backend

**Цель:** снизить потребление памяти, не смешивая выигрыш от квантования с выигрышем от Unsloth.

Задачи:

1. Добавить HF QLoRA baseline: замороженная NF4 base, LoRA compute dtype, double quantization как отдельная зафиксированная настройка; paged optimizer — при поддержке окружения.
2. Сделать preflight GPU/dtype/bitsandbytes и предельный disk/RAM/VRAM report.
3. Реализовать отдельный Unsloth worker с тем же run/dataset/eval contract.
4. Закрепить поддержанную матрицу версий Python/PyTorch/Transformers/TRL/Triton/Unsloth; несовместимая комбинация не запускается.
5. Провести три сравнения на одинаковых данных и бюджете:
   - LoRA baseline;
   - QLoRA baseline;
   - QLoRA + Unsloth.
6. Замерять wall time, tokens/s, peak RAM/VRAM, disk, качество и стабильность loss; маркетинговые цифры не использовать как критерий приёмки.
7. Проверить parity forward/gradients/adapter quality на маленькой фиксированной задаче. Существующего top-8 logits check недостаточно.
8. Разрешить Unsloth только для registry-approved конфигураций; остальные идут в baseline с объяснением.

**Definition of Done:**

- QLoRA работает независимо от Unsloth;
- Unsloth является необязательным и может быть удалён без поломки SFT baseline;
- A/B report содержит фактические версии, оборудование и настройки;
- нет скрытого изменения dataset, шаблона, seed, precision или evaluation;
- преимущество/регрессия записываются по измерениям, без универсальных обещаний.

### Этап 3 — P1: переносимые артефакты и универсальный экспорт

**Цель:** любой поддержанный текстовый run должен заканчиваться проверенным артефактом, а не ручным GGUF-шаблоном. «Универсальный» означает единый pipeline для registry-supported архитектур, а не обещание поддержать любую HF-модель без теста.

#### 3.1. Что заимствуем из реализации Unsloth

По `unsloth/save.py` подтверждён основной маршрут **PEFT adapter → merged 16-bit HF/Safetensors → `convert_hf_to_gguf` → при необходимости `llama-quantize`**. Для AdaptML важны следующие решения:

- `save_pretrained_merged` различает `lora`, `merged_16bit` и `merged_4bit`, использует Safetensors, sharding и preflight ресурсов. `merged_4bit` требует forced-варианта: это отдельный компромиссный артефакт, а не источник для последующего качественного GGUF.
- `save_pretrained_gguf` сохраняет merged 16-bit модель, проверяет tokenizer, chat template и BOS-метаданные до запуска converter. Неверные template/BOS после экспорта способны вызвать повторы, бессмысленный текст и бесконечную генерацию, поэтому их проверка обязательна.
- F32/BF16/F16/Q8_0 в поддержанных конфигурациях могут быть получены прямым `convert_hf_to_gguf --outtype`; K-кванты и imatrix используют high-precision промежуточный GGUF и `llama-quantize`. Для нескольких квантов base GGUF создаётся один раз и переиспользуется.
- IQ-кванты требуют importance matrix и calibration data. Их нельзя показывать как обычную кнопку без отдельного calibration/preflight контура.
- `save_method="lora"` в GGUF API создаёт **GGUF LoRA adapter**, а не полную merged GGUF-модель. Это отдельный P2 target с проверкой совместимости runtime.
- Ollama `Modelfile` создаётся только при распознанном chat template. Сам файл не доказывает корректность весов или генерации.
- Экспорт может одновременно требовать место под merged checkpoint, base GGUF и выходные кванты; quantization также использует системный RAM. Нужен preflight суммарного пика, а не только размера итогового файла.

#### 3.2. Матрица артефактов AdaptML

| Target | Состав | Назначение и приоритет |
|---|---|---|
| **PEFT adapter** | `adapter_model.safetensors`, `adapter_config.json`, tokenizer files, base model/revision, hashes | Минимальный переносимый результат обучения; обязателен с этапа 1 |
| **Merged Safetensors** | BF16/F16 weights, shards/index при необходимости, `config.json`, tokenizer, chat template, generation/special-token config | Автономная HF/Transformers-модель и источник GGUF; **P1** |
| **Full-model GGUF** | Сначала BF16/F16, Q8_0 и Q4_K_M; затем Q5_K_M и другие K-variants только после capability/runtime tests | llama.cpp и совместимые локальные runtimes; **P1** |
| **Ollama package** | Проверенный GGUF + `Modelfile`, сгенерированный из фактического chat template и metadata | Удобный локальный запуск; **P1**, только после Ollama smoke-test |
| **GGUF LoRA adapter** | Adapter GGUF + точная совместимая base GGUF/revision | Отдельный adapter workflow, не замена full GGUF; **P2** |
| **Compressed Safetensors** | FP8/NVFP4 и другие форматы только при поддержке модели, calibration и serving runtime | Serving-оптимизация, не обязательная часть MVP; **P2** |

Merged 4-bit не входит в обязательный MVP. Если он будет добавлен, UI обязан называть его отдельным lossy artifact и не использовать как промежуточный источник GGUF. Для QLoRA merge в quantized representation нельзя выдавать за full-precision merge: предпочтителен проверенный merge adapter с исходными весами базы.

#### 3.3. Единый export pipeline и «Export all»

1. Принять только выбранный checkpoint с immutable run manifest; повторно разрешить base revision и проверить adapter/config hashes.
2. Для adapter-only сохранить стандартный PEFT bundle. Для merged/GGUF загрузить исходную поддержанную базу, применить adapter и проверить, что в merged weights действительно есть обученные изменения.
3. Сохранить merged BF16/F16 Safetensors вместе с tokenizer/config/template/generation metadata. Неизвестная архитектура или неподдержанный wrapper завершают экспорт статусом `unsupported`/`failed`, а не молчаливым сохранением одной базы.
4. Для GGUF вызвать version-pinned llama.cpp tools. F16/BF16/Q8_0 использовать как прямой target, если это подтверждено capability; Q4_K_M и другие K-кванты получать из общего high-precision base GGUF.
5. В **Export all** пользователь отмечает adapter, merged и нужные GGUF. Pipeline переиспользует один merged checkpoint и один base GGUF, не повторяя merge/conversion для каждого кванта.
6. Промежуточные merged/base GGUF сохранять или удалять по явной настройке. Очистке подлежат только файлы, созданные этим export run; чужие и предыдущие результаты не удаляются.
7. Кванты по умолчанию выполнять последовательно; параллелизм допустим только после RAM/VRAM/disk preflight. Отмена должна останавливать дочерний процесс и оставлять понятный partial/cancelled статус.
8. Ollama `Modelfile` и инструкции запуска создавать только после успешной проверки GGUF. Hub upload и автоматическая установка/обновление llama.cpp — только по явному согласию пользователя.

#### 3.4. Artifact manifest и безопасность файлов

Для каждого export run сохранять машиночитаемый manifest:

- run/checkpoint IDs, base model + immutable revision, adapter и dataset snapshot hashes;
- фактические LoRA/QLoRA/DoRA/rsLoRA flags и merge provenance;
- tokenizer, chat template, BOS/EOS и generation-config hashes;
- converter/quantizer versions и commit, command arguments без секретов, quantization type и imatrix/calibration provenance;
- список artifacts, размеры, SHA-256, статусы reload/runtime tests и предупреждения.

Все выходы сначала писать во `.partial` внутри нового output directory, проверять, затем атомарно переименовывать. Аргументы subprocess передавать списком без shell interpolation; обязательны тесты пробелов, Unicode и длинных путей Windows. При нехватке ресурсов, cancel или converter failure нельзя создавать success manifest или затирать предыдущий экспорт.

#### 3.5. Проверка экспорта

1. **Adapter:** независимый PEFT reload на заявленной base revision; сравнение base+adapter с исходным trained checkpoint.
2. **Merged:** независимый Transformers load/generate, проверка config/shards/tokenizer/template/special tokens и отсутствия base-only export.
3. **GGUF:** реальные llama.cpp/Ollama/LM Studio smoke-tests только для заявленных targets; vLLM отдельно проверяет merged HF и/или PEFT serving, а не псевдоформат «vLLM export».
4. Одинаковые RU/EN prompts, chat roles, многострочный текст, BOS/EOS и decoding config для base+adapter/merged/GGUF. Проверять завершение генерации, отсутствие повторов/gibberish и task eval после quantization, а не требовать побайтового совпадения текстов.
5. Регрессионные сценарии: неверно распознанный PEFT wrapper, merged checkpoint/config mismatch, converter build failure/OOM, пробелы и Unicode в путях, повреждённый template/BOS, нехватка диска и отмена на каждом этапе.
6. Старые два pinned GGUF path оставить regression fixtures; новый pipeline не должен зависеть от их hardcoded SHA/templates.

**Definition of Done:**

- `EXPORT-001` закрыт на новой registry-supported модели без ручного шаблона;
- adapter грузится независимым PEFT, merged — Transformers, GGUF — реальными заявленными runtimes;
- Export all создаёт выбранный набор без повторного merge/conversion и с полным manifest;
- RU/EN, многострочный текст, special tokens, chat template и BOS/EOS не повреждены;
- base-only или частично записанный artifact невозможно ошибочно признать успешным;
- нехватка диска/RAM, unsupported architecture, cancel и converter failure не создают success artifact и не затирают предыдущий экспорт.

### Этап 4 — P1: continued pretraining

**Цель:** добавить доменное обучение на сыром тексте после надёжного SFT/export.

Задачи:

1. Добавить raw corpus schema (`text`) и потоковую обработку больших файлов.
2. Реализовать token budget, max steps, packing с корректными границами документов и resume.
3. Явно различить Base → CPT и Base/Instruct → SFT; UI не должен называть CPT обычным обучением инструкциям.
4. Поддержать LoRA-CPT первым; full fine-tuning не включать в ближайший объём.
5. Ввести domain held-out eval и фиксированный general capability eval.
6. Добавить контроль catastrophic forgetting и optional replay/general data mixture.
7. Проверить экспорт CPT adapter и последующую совместимость с SFT/preference цепочкой.

**Definition of Done:** улучшение domain metrics не сопровождается недопустимой просадкой general eval; границы допустимой просадки задаются до запуска эксперимента.

### Этап 5 — P1/P2: preference optimization

#### 5A. DPO — P1, первым

1. Добавить schema `prompt/chosen/rejected`, validation различий и дедупликацию по группам.
2. Использовать SFT checkpoint как явную исходную policy.
3. Настроить frozen reference и β; отображать дополнительную память до запуска.
4. Логировать reward accuracy, chosen/rejected rewards, margin и KL.
5. Проводить held-out pairwise eval и generation review с одинаковыми decoding settings.
6. Проверять reward hacking через длину, повторы и формат, а не только через preference loss.

#### 5B. ORPO — P2, отдельным экспериментом

1. Использовать те же пары и общий split, что у DPO.
2. Сравнить ORPO с SFT и SFT→DPO при сопоставимом бюджете.
3. Показывать NLL и odds-ratio/preference метрики раздельно.
4. Не утверждать, что отсутствие reference всегда означает меньший общий расход или лучший результат.

#### 5C. KTO — P2, при наличии бинарных оценок

1. Добавить schema `prompt/completion/label` и provenance оценки.
2. Проверять class balance, дубли, противоречивые метки и распределение длин.
3. Сохранять reference/KL-настройки выбранной реализации в manifest.
4. Сравнить с DPO только на корректно преобразуемых задачах, не подменяя бинарные данные искусственными парами без отметки.

**Общий DoD этапа:** preference-метрики не подменяют held-out качество; machine rules остаются неизменными; исходный SFT adapter сохраняется и может быть восстановлен.

### Этап 6 — P2: GRPO как verifier-driven research mode

**Цель:** поддержать узкий класс задач с проверяемым reward, а не добавить кнопку «улучшить рассуждения».

Первые сценарии:

- точный численный/математический ответ с нормализацией;
- JSON/schema validity и набор проверяемых полей;
- код с изолированными тестами только после отдельного security design;
- форматные ограничения как вспомогательный, а не единственный reward.

Задачи:

1. Ввести prompt-only dataset + versioned reward functions.
2. Для каждого prompt генерировать группу completions с фиксированным sampling config и seed.
3. Сохранять rewards, advantages, KL, response lengths, invalid rate и zero-variance groups.
4. Добавить old/reference policy handling и лимиты generation/training memory.
5. Начать без обязательного vLLM; ускоренный sampling backend подключать только после корректности baseline.
6. Добавить reward unit tests, adversarial examples и reward hacking suite.
7. Сравнивать против исходной SFT policy на held-out prompts и нескольких seeds.
8. Выполнять code execution только в изолированном sandbox с лимитами; в ближайший объём безопаснее включить non-executable verifiers.

**Definition of Done:** воспроизводимый verifier, отсутствие test leakage, контроль KL и длины, доказанный held-out выигрыш, честный отчёт стоимости генерации. GRPO не включается для произвольного чат-датасета без reward function.

### Этап 7 — P2: Dynamic quantization и расширение моделей

#### Dynamic quantization

1. Работает поверх завершённого универсального GGUF pipeline.
2. Создаёт versioned per-model/per-tensor quant plan.
3. Calibration dataset не пересекается с итоговым test.
4. Сравнивает стандартные кванты и dynamic plan по качеству, размеру, RAM/VRAM и скорости.
5. Не использует формулировку «почти без потерь» без результата на конкретной модели и задаче.

#### Новые архитектуры и мультимодальность

1. Добавлять по одному семейству через capability registry, а не общим переключателем «все Llama/Qwen/Gemma».
2. Для vision ввести processor, image schema, collator, vision-specific targets и отдельные export/runtime tests.
3. Multi-GPU рассматривать отдельно от наличия нескольких устройств: нужен конкретный parallelism backend и recovery semantics.
4. CPU/AMD/Intel/Vulkan/macOS заявлять только после реальных тестов конкретного режима; inference support не приравнивать к training support.

## 7. Матрица оценки и тестирования

### 7.1. Обязательные сравнения

Для каждого алгоритма:

- base model без adapter;
- существующий legacy adapter, если применимо;
- baseline trainer;
- новый trainer/backend;
- exported artifact после reload.

Каждый отчёт содержит:

- task quality и отдельные проверки формата/правил;
- general capability regression set;
- train/validation/test hashes и подтверждение отсутствия пересечений;
- минимум фиксированные seeds для оценки вариативности;
- wall time, tokens/s, peak RAM/VRAM, disk usage;
- версии пакетов, модель revision, decoding и template hash;
- открытые ошибки и unsupported combinations.

### 7.2. Минимальная функциональная матрица

| Контур | Smoke | Регрессия / приёмка |
|---|---|---|
| Legacy .aml v1/v2 | Открытие и генерация | Нет потери старых адаптеров; mapping либо доказан, либо запрещён |
| PEFT SFT | Независимый load + generate | Base vs SFT, response masking, RU/EN, multi-turn, resume/cancel |
| QLoRA | Train на поддержанной GPU | Память/скорость/качество против LoRA, явный unsupported на остальных |
| Unsloth | Тот же mini-run | Parity и A/B против QLoRA baseline; нет скрытых config changes |
| DoRA / rsLoRA | Train + save + reload + merge для каждого разрешённого сочетания | A/B против LoRA/QLoRA, фактические VRAM/time, сохранение magnitude/scaling |
| Full Fine-Tuning | Только registry-supported small model | Preflight памяти, resume/cancel, качество против PEFT; никакого доступа по одному объёму GPU |
| CPT | Raw text mini-run | Domain gain + general regression budget |
| DPO | Малые chosen/rejected pairs | Reward accuracy/margin/KL + held-out generations |
| ORPO/KTO | Их собственные schemas | Сравнение с SFT/DPO, отдельные метрики |
| GRPO | Deterministic verifier | Reward unit/adversarial tests, KL/length/reward hacking |
| Merged | Transformers reload | Adapter-vs-merged quality и metadata |
| GGUF | llama.cpp/Ollama/LM Studio по заявленной поддержке | RU/EN, chat template, special tokens, quality после quantization |
| vLLM | Server + chat request | Поддержанная architecture/version, merged или LoRA semantics |
| UI | Чтение статуса и отчёта | RU/EN, ошибки, отмена, отсутствие ложного Accept/success |

### 7.3. Критерий «метод работает»

Метод нельзя считать готовым, если выполнен только training exit code 0. Нужны одновременно:

1. корректный run и восстановимый artifact;
2. независимая загрузка/запуск;
3. held-out качество по заранее заданной методике;
4. отсутствие недопустимой общей регрессии;
5. измеренные ресурсы;
6. отмена, ошибки и backward compatibility;
7. отсутствие скрытого изменения правил оценки.

Пороги качества и допустимой регрессии должны быть зафиксированы до эксперимента для конкретной задачи. Универсальный процент улучшения для всех моделей не устанавливать.

## 8. Зависимости и порядок разблокировки

```text
Этап 0: split / eval / model resolution / UI / честные статусы
   │
   ▼
Этап 1: PEFT SFT + worker protocol + run manifest + adapter export
   │
   ├──────────────► Этап 2: QLoRA baseline ─► optional Unsloth A/B
   │                                      │
   ▼                                      ▼
Этап 3: merged + universal GGUF ◄──────────┘
   │
   ├──────────────► Этап 4: CPT
   │
   ├──────────────► Этап 5A: DPO ─► 5B: ORPO / 5C: KTO
   │                         │
   │                         ▼
   │                  Этап 6: GRPO + verifiers
   │
   └──────────────► Этап 7: Dynamic quantization / новые modality и runtimes
```

Нельзя начинать GRPO до стабильного SFT, eval и reward harness. Нельзя начинать Dynamic 4-bit до универсального экспорта и независимой оценки квантования.

## 9. Приоритетный backlog

### P0 — сначала

1. `TRAIN-001`, `EVAL-001`, `MODEL-002`, `UI-001`; честная диагностика `EXPORT-001`.
2. Immutable test и base/candidate quality report.
3. Content-aware file ingest, normalized snapshot и обязательный deterministic dataset quality report.
4. Worker protocol, run manifest, capability registry.
5. PEFT SFT LoRA, tokenizer chat templates, response-only masking.
6. Checkpoint/cancel/resume, атомарность и сохранение предыдущего adapter.
7. Стандартный PEFT export и legacy .aml compatibility.

### P1 — рабочий локальный продукт

1. QLoRA baseline.
2. Optional Unsloth backend с parity/performance gates.
3. Merged Safetensors, универсальный pinned llama.cpp GGUF export, Export all и artifact manifest.
4. Реальные external runtime smoke-tests и Ollama packaging только для проверенных targets.
5. Dataset builder, Training Monitor и A/B Playground по общему run/eval contract; optional local model-assisted review поверх deterministic checks.
6. Versioned scenario recipes; первыми Structured Output, Стиль/техподдержка и Классификатор на SFT baseline.
7. CPT.
8. DPO.

### P2 — продвинутые режимы

1. DoRA и rsLoRA как Advanced-надстройки после PEFT LoRA/QLoRA baseline.
2. Experimental Full Fine-Tuning только после точного resource preflight; большие модели не входят в обязательный объём.
3. ORPO и KTO.
4. GRPO и verifier/sandbox infrastructure.
5. Dynamic quantization.
6. GGUF LoRA adapters и compressed Safetensors FP8/NVFP4 с отдельными calibration/runtime gates.
7. vLLM serving validation.
8. Tool Calling с versioned schemas, RAG с retrieval/faithfulness eval, Code/SQL с sandbox и Reasoning с verifier; не как простые пресеты гиперпараметров.
9. Мультимодальность, новые аппаратные платформы и multi-GPU — по отдельным capability records.

## 10. Лицензии, безопасность и offline-режим

- Перед интеграцией проверить лицензии конкретных версий и файлов Unsloth. Apache-2.0 Core не означает, что Studio/AGPL-компоненты можно свободно копировать в кодовую базу.
- Не копировать Unsloth Studio UI, kernels или model patches без отдельного лицензионного решения. Предпочтителен вызов официально установленного пакета через собственный backend contract.
- Процессная изоляция упрощает стабильность и заменяемость, но не должна рассматриваться как способ обойти лицензионные обязательства.
- Зафиксировать и отображать third-party notices для Transformers, PEFT, TRL, bitsandbytes, llama.cpp, vLLM и моделей.
- После установки поддержанного окружения обучение и generation должны работать из локальных файлов; сетевые вызовы и Hub upload — только по явному действию пользователя.
- `trust_remote_code` остаётся отключённым по умолчанию. Любое исключение требует отдельного threat model и явного согласия.
- GRPO code verifier нельзя запускать в основном процессе: нужен sandbox, filesystem/network limits, timeout и resource quotas.
- Не записывать токены Hugging Face или содержимое приватных datasets в общие logs/artifacts без необходимости.

## 11. Риски и способы контроля

| Риск | Контроль |
|---|---|
| Версионная хрупкость Unsloth/Transformers/TRL/Triton | Отдельное окружение, lockfile, version preflight, baseline fallback |
| Monkey patches меняют численное поведение | Изолированный worker, gradient/forward parity и качество adapter |
| Loss улучшается, а ответы нет | Immutable task/general eval, manual review в дополнение к автоматике |
| Train/test contamination | Content/group hashes до tokenization, decontamination report |
| Ошибочный merge после QLoRA | Явная provenance базы, adapter-vs-merged eval, full-precision merge policy |
| GGUF поддержан только для двух моделей | Pinned llama.cpp converter + architecture matrix + реальные runtime tests |
| Экспорт молча сохраняет базу без adapter или повреждает template/BOS | Проверка применённых весов и metadata, независимый reload/generate, fail вместо success |
| Несколько квантов исчерпывают RAM/диск или затирают результаты | Общий merged/base GGUF, последовательный режим, суммарный preflight, `.partial` и atomic rename |
| Dynamic quant ухудшает чувствительные задачи | Calibration/test split, per-tensor plan, сравнение со стандартными квантами |
| GRPO взламывает reward | Adversarial verifier tests, KL/length/repetition monitoring, held-out eval |
| Нехватка RAM/VRAM/диска | Preflight, меньшие validation runs, checkpoints, атомарный export |
| UI обещает неподдержанную комбинацию | Capability-driven controls и объяснимый `unsupported` |
| Прикладная карточка навязывает непроверенный DoRA/GRPO/rank/context | Versioned recipe, простой SFT baseline, A/B gate и видимые пользовательские overrides |
| RAG/JSON/Tool card выглядит гарантией отсутствия ошибок | Task-specific held-out eval, явные ограничения и никаких обещаний «без галлюцинаций» |
| Та же модель одобряет собственные ошибки в dataset/eval | Deterministic checks, независимый test, sample coverage, human review и запрет judge-only accept |
| Произвольный файл неверно распознан | Content detection, preview/mapping, immutable normalized snapshot и fail вместо угадывания |
| Обновление ломает старые .aml | Versioned readers, fixtures v1/v2, никаких destructive migrations |

## 12. Non-goals ближайших этапов

- Полный перенос AdaptML на Unsloth.
- Копирование Unsloth Studio или его интерфейса.
- Гарантированный Full Fine-Tuning больших моделей; поздний experimental FFT для небольших поддержанных моделей рассматривается отдельно и не входит в P0/P1.
- Автоматическая поддержка любой новой HF-архитектуры без registry record и тестов.
- Обещание одинакового ускорения на всех GPU.
- Обещание отсутствия потерь при 4-bit quantization.
- GRPO для произвольных данных без проверяемого reward.
- Обещание «без галлюцинаций» для RAG или автоматического повышения качества от DoRA/rsLoRA/высокого rank.
- Встроенные Chroma/Qdrant, выполнение кода/SQL и GRPO reasoning как обязательная часть первого SFT-релиза.
- Мультимодальность и multi-GPU до стабилизации текстового SFT/QLoRA/export контура.

## 13. Предположения

- Первый продуктовый сценарий — локальные небольшие текстовые модели на одной машине.
- Текущий Rust/Candle engine нужен и сохраняется; расширенное обучение может использовать Python.
- Наличие GPU и его модель не заданы, поэтому аппаратные профили определяются во время реализации.
- Unsloth должен быть ускорителем, а не условием запуска приложения.
- Снимок является ориентиром возможностей, а не требованием реализовать все пункты одновременно.
- Этот документ только планирует работу; никакие этапы не считаются выполненными.

## 14. Источники

### Unsloth

- [Fine-tuning LLMs Guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) — SFT, LoRA/QLoRA, pretraining, preference/RL и deployment.
- [Datasets Guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/datasets-guide) — raw corpus, instruct, conversation и RLHF-данные.
- [Unsloth Notebooks](https://unsloth.ai/docs/get-started/unsloth-notebooks) — CPT, DPO, ORPO, KTO, GRPO, tool calling и multimodal examples.
- [Preference Optimization Training](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/preference-dpo-orpo-and-kto) — поддерживаемые preference-методы.
- [Saving to GGUF](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf) — GGUF quantization methods.
- [`unsloth/save.py`, зафиксированный HEAD `beccb98`](https://github.com/unslothai/unsloth/blob/beccb98f6274a4bdcb08d6f64b13e6b6955d3dd2/unsloth/save.py) — фактические merged/GGUF pipelines, quantization, resource handling и metadata.
- [Troubleshooting and FAQs](https://unsloth.ai/docs/basics/troubleshooting-and-faqs) — влияние chat template/BOS на генерацию, memory tuning и ручной HF → GGUF fallback.
- [Issue #11698](https://github.com/unslothai/unsloth/issues/11698) и другие export issues — источник регрессионных сценариев, а не утверждение, что каждая старая проблема сохраняется в текущем main.
- [Export models](https://unsloth.ai/docs/new/studio/export) — LoRA only, merged 16-bit и GGUF как разные export targets.
- [Unsloth repository](https://github.com/unslothai/unsloth) — актуальные возможности, установка и лицензии.
- [Dynamic 4-bit](https://unsloth.ai/blog/dynamic-4bit) и [Dynamic V2](https://unsloth.ai/blog/dynamic-v2) — model-specific selective quantization.
- [Gradient Checkpointing](https://unsloth.ai/blog/long-context) и [Re-introducing Unsloth](https://unsloth.ai/blog/reintroducing) — механизмы оптимизации и заявленные ограничения/результаты.
- [Unsloth Benchmarks](https://unsloth.ai/docs/basics/unsloth-benchmarks) — примеры benchmark-условий; не универсальная гарантия.

### Первичные работы и совместимый baseline

- [QLoRA, arXiv:2305.14314](https://arxiv.org/abs/2305.14314) — NF4, double quantization, paged optimizers и LoRA поверх замороженной 4-bit базы.
- [DoRA, arXiv:2402.09353](https://arxiv.org/abs/2402.09353) — weight decomposition на magnitude и direction; результаты авторов не являются универсальной гарантией качества.
- [rsLoRA, arXiv:2312.03732](https://arxiv.org/abs/2312.03732) и [официальный репозиторий rsLoRA](https://github.com/Damjan-Kalajdzievski/rsLoRA_Blog) — rank-stabilized scaling `alpha / sqrt(rank)`.
- [Hugging Face PEFT LoRA Guide](https://huggingface.co/docs/peft/main/en/developer_guides/lora) — LoRA/QLoRA, конфигурация, merge и ограничения совместимости.
- [DPO, arXiv:2305.18290](https://arxiv.org/abs/2305.18290) — direct preference optimization.
- [ORPO, arXiv:2403.07691](https://arxiv.org/abs/2403.07691) и [EMNLP 2024](https://aclanthology.org/2024.emnlp-main.626/) — monolithic preference optimization без reference model.
- [KTO, arXiv:2402.01306](https://arxiv.org/abs/2402.01306) — обучение по бинарному desirable/undesirable сигналу.
- [DeepSeekMath / GRPO, arXiv:2402.03300](https://arxiv.org/html/2402.03300v3) — group-relative baseline без critic, sampled outputs и KL к reference.
- [Hugging Face PEFT SFT examples](https://github.com/huggingface/peft/blob/main/examples/sft/README.md) — baseline SFT/QLoRA и интеграция Unsloth.

### Продуктовые материалы пользователя

- `reference-desktop-notes.txt` — исходные идеи прикладных карточек, трёх уровней настроек и пяти шагов проекта. Предложенные там ранги, learning rate, context и сочетания методов не считаются подтверждёнными benchmark results.
