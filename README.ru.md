<p align="center">
  <img src="assets/adaptml-icon.png" alt="Логотип AdaptML" width="180">
</p>

<p align="center">
  <a href="README.md">EN English</a> | <a href="README.ru.md">ru Русский</a>
</p>

<p align="center">
  <a href="https://github.com/Sobolev5/adaptml/releases/tag/v0.1.0">
    <img src="https://img.shields.io/badge/release-v0.1.0-009485" alt="Release v0.1.0">
  </a>
  <img src="https://img.shields.io/badge/platform-Windows%20x64-0078D4" alt="Windows x64">
  <img src="https://img.shields.io/badge/training-LoRA%20%2B%20QLoRA-6E56CF" alt="LoRA and QLoRA">
</p>

<h1 align="center">AdaptML</h1>

<p align="center"><strong>Версия 0.1.0 — активная разработка.</strong></p>

AdaptML — локальная настольная IDE для обучения текстовых генеративных моделей, таких как Qwen2.5 и SmolLM2, методами **LoRA** и **QLoRA**. В состав входит автономная среда Python, поддерживаются CPU и NVIDIA GPU, веса базовой модели остаются замороженными, а обученные адаптеры можно экспортировать для настольного приложения и Python-агентов.

## 🤖 Работа через агента

**На чистой Windows x64-машине достаточно только URL репозитория.** Вставьте этот адрес в coding-агента с возможностью выполнять команды:

```text
https://github.com/Sobolev5/adaptml
```

Корневой **[AGENTS.md](AGENTS.md)** предписывает агенту клонировать репозиторий и самостоятельно выполнить локальное развертывание:

```powershell
git clone https://github.com/Sobolev5/adaptml.git
Set-Location adaptml
powershell -NoProfile -ExecutionPolicy Bypass -File tools/agent_bootstrap.ps1
```

Bootstrap-скрипт скачивает и проверяет установщик релиза, устанавливает автономную среду Python и SmolLM2 в `dist/AdaptML`, а затем проверяет установленный harness. Пользователю не нужны системный Python, pip, Rust, инструкции по скачиванию модели или права администратора. Для первоначальной загрузки требуется интернет.

AdaptML содержит локальные инструкции и универсальный Python-harness для coding-агентов. **AGENTS.md** описывает точные правила LoRA/QLoRA, формат датасета, команды обучения, детерминированную оценку, контрольные отпечатки адаптера и повторное использование через публичный Python API.

```text
Read AGENTS.md in https://github.com/Sobolev5/adaptml, train QLoRA on
examples/smart-home-commands.jsonl, compare base and adapter on the held-out
test split, and return only measured results with the reproduction command.
```

Клонированный репозиторий содержит [agent harness](tools/agent_harness.py), правила обучения и датасеты. Используйте установщик, существующий дистрибутив `dist/AdaptML` или собственную локальную модель и среду Python. Установщик также копирует `AGENTS.md`, `tools/` и `examples/` в AdaptML, поэтому после установки весь процесс работы агента остаётся полностью локальным.

В подготовленном дистрибутиве агент может воспроизвести входящий в комплект QLoRA-эксперимент из корня репозитория:

```powershell
dist/AdaptML/runtime/Scripts/python.exe -I tools/agent_harness.py train `
  --model dist/AdaptML/models/SmolLM2-135M-Instruct `
  --dataset examples/smart-home-commands.jsonl `
  --method qlora --targets standard --rank 8 --epochs 8 `
  --learning-rate 0.001 --seed 42 `
  --output .local/agent-runs/smart-home-qlora-001
```

Harness создаёт переносимую папку адаптера с `adapter.safetensors`, метаданными SHA-256, историей потерь, генерациями базовой и адаптированной модели, а также проверенным загрузчиком `adaptml`. Для полноточного LoRA укажите `--method lora`: trainer и формат результата останутся теми же. Пути для установленного приложения, команды генерации и примеры для других Python-harness приведены в [AGENTS.md](AGENTS.md).

## 🖥️ Работа через GUI

Используйте графический интерфейс, если хотите управлять тем же локальным процессом без команд:

1. Установите AdaptML и откройте модель из локальной библиотеки **Model**.
2. Откройте **Workflow**, импортируйте датасет и выберите **LoRA** или **QLoRA · 4-bit NF4 base**.
3. Нажмите **Train**, затем **Evaluate**, **Check quality** или **Task on test**, чтобы посмотреть измеренные результаты.
4. Исследуйте слои модели, активации, attention, токены и Logit Lens в **Explorer**.
5. При необходимости отредактируйте видимый Python workflow и экспортируйте обученный адаптер для AdaptML или другого Python-harness.

GUI и agent harness используют один общий многослойный trainer и формат адаптера. Базовые веса остаются замороженными, а обучение, оценка и генерация выполняются локально.

### 💾 Установка в Windows x64

Запустите **AdaptML-Setup-0.1.0.exe**, выберите папку установки и следуйте инструкциям установщика. Будут установлены AdaptML, обе стартовые модели, примеры проектов и автономная среда Python со всеми зафиксированными зависимостями. Системный Python, pip и ручная установка пакетов не требуются. Установщик также проверяет WebView2 и устанавливает его при отсутствии; для этой проверки на системе без WebView2 может потребоваться подключение к интернету.

Начальной моделью при запуске является Qwen2.5-0.5B-Instruct. SmolLM2 135M входит в комплект для готовых сценариев обучения. Установщик создаёт ярлыки на рабочем столе и в меню «Пуск».

Сборку для NVIDIA и разработку см. в [DEVELOPMENT.md](.agents/DEVELOPMENT.md).

## 🎓 Обучение небольшой модели

1. Откройте **Model → Open SmolLM2 135M** и **Workflow → More examples → Ticket Routing**.
2. В **Workflow** выберите **LoRA** или **QLoRA · 4-bit NF4 base**, затем нажмите **Train** и **Evaluate**. Для собственной задачи загрузите JSONL с парами вопрос–ответ или нативными сообщениями `system` / `user` / `assistant`. Поле `page` можно оставить пустым.
3. В **Saving and export** нажмите **Export GGUF for LM Studio**. См. [проверку импорта и запуска](.agents/DEPLOYMENT.md).

В QLoRA замороженные линейные веса transformer хранятся как блочные 4-битные значения NF4: 64 значения на блок, два 4-битных кода на байт и FP32-масштаб для каждого блока. Обучаются только матрицы LoRA, а выходная голова не квантуется. Экспортированный адаптер содержит веса LoRA и остаётся совместимым с исходной полноточной базовой моделью. Этот путь обучения автономен и не требует `bitsandbytes`.

## 🏠 Пример QLoRA: детерминированные команды умного дома

Репозиторий и установленное приложение содержат **[examples/smart-home-commands.jsonl](examples/smart-home-commands.jsonl)**. Этот синтетический англоязычный датасет включает 60 нативных записей `system` / `user` / `assistant`: 48 для обучения, 6 для валидации и 6 для тестирования. Задача — преобразовывать запросы на естественном языке в строгие JSON-команды с `action`, `device` и необязательным числовым `value`, без Markdown и пояснений.

Например, запрос `Dim the bedroom light to 35%.` должен давать ровно `{"action":"set_brightness","device":"bedroom_light","value":35}`.

1. В **Workflow** импортируйте `examples/smart-home-commands.jsonl` из папки репозитория или установки.
2. Выберите **QLoRA · 4-bit NF4 base** и нажмите **Train**. Потери вычисляются только по финальному ответу ассистента; базовая модель остаётся замороженной.
3. Нажмите **Evaluate**, чтобы измерить валидационные потери, затем **Check quality** или **Task on test**, чтобы сравнить сгенерированные команды с отложенными эталонами.

Воспроизводимая оценка ниже использует жадное декодирование (`do_sample=False`) и не более 64 новых токенов. Неизменённая instruct-модель и instruct-модель с QLoRA-адаптером получают одинаковые промпты и настройки генерации.

### 📊 Фактический результат: до и после QLoRA

Реальный запуск на CUDA использовал **SmolLM2-135M-Instruct**, QLoRA NF4 с рангом 8 на стандартных attention-целях, 8 эпох, скорость обучения 0.001 и seed 42. Потери только по ответам снизились с **1.365087 до 0.000391**, а валидационные потери — с **1.363254 до 0.003608**. Лучшим валидационным checkpoint стала эпоха 8.

**Базовая модель в обеих таблицах — это SmolLM2-135M-Instruct без LoRA-адаптера.** Она уже прошла instruction tuning; слово «базовая» лишь отличает неизменённую instruct-модель от её копии с QLoRA-адаптером.

| Метрика на отложенном тесте | Базовая instruct-модель (без адаптера) | После QLoRA |
|---|---:|---:|
| Точные совпадения команд | 0 / 6 | **6 / 6** |
| Разобранный JSON совпадает с ожидаемой командой | 0 / 6 | **6 / 6** |

Ниже показаны все шесть отложенных случаев, включая значения, которых не было в обучающей выборке: 65%, 24 градуса и 35%. В колонке базовой модели полностью воспроизведены сгенерированные строки из отчёта эксперимента, без пропусков и ручного дописывания. Ответы, заканчивающиеся внутри строки, достигли ограничения в 64 новых токена. Ответы QLoRA полные и точно совпадают с эталонами. Настройки, потери и те же генерации в формате JSON приведены в [полном отчёте эксперимента](examples/smart-home-results.json).

| Запрос | Вывод базовой instruct-модели (без адаптера) | Вывод QLoRA (после) |
|---|---|---|
| Could you turn on the living room light? | <code>Here's a JSON command that turns on the living room light:<br><br>```json<br>{<br>&nbsp;&nbsp;"action": "turn_on",<br>&nbsp;&nbsp;"device": "Lighting",<br>&nbsp;&nbsp;"action_type": "turn_on",<br>&nbsp;&nbsp;"device_type": "Lighting",<br>&nbsp;&nbsp;"action_value": "</code> | `{"action":"turn_on","device":"living_room_light"}` |
| I am going to sleep; turn off the bedroom light. | <code>Here's a JSON command that converts the request to a JSON smart-home command:<br><br>```json<br>{<br>&nbsp;&nbsp;"action": "turn_on",<br>&nbsp;&nbsp;"device": "bedroom",<br>&nbsp;&nbsp;"action_type": "turn_on",<br>&nbsp;&nbsp;"device_type": "light",<br>&nbsp;&nbsp;"action_</code> | `{"action":"turn_off","device":"bedroom_light"}` |
| Set the living room light to 65 percent. | <code>{<br>&nbsp;&nbsp;"action": "set_brightness",<br>&nbsp;&nbsp;"device": "Luxe",<br>&nbsp;&nbsp;"value": 65<br>}</code> | `{"action":"set_brightness","device":"living_room_light","value":65}` |
| Please make the thermostat 24 degrees. | <code>Here's the JSON command:<br><br>```json<br>{<br>&nbsp;&nbsp;"action": "turn_on",<br>&nbsp;&nbsp;"device": {<br>&nbsp;&nbsp;&nbsp;&nbsp;"type": "thermostat",<br>&nbsp;&nbsp;&nbsp;&nbsp;"action": "turn_on",<br>&nbsp;&nbsp;&nbsp;&nbsp;"value": 24<br>&nbsp;&nbsp;},<br>&nbsp;&nbsp;"device_type": "thermostat"</code> | `{"action":"set_temperature","device":"thermostat","value":24}` |
| Turn on my desk lamp. | <code>{<br>&nbsp;&nbsp;"action": "turn_on",<br>&nbsp;&nbsp;"device": "desk",<br>&nbsp;&nbsp;"action_type": "turn_on",<br>&nbsp;&nbsp;"device_type": "lamp",<br>&nbsp;&nbsp;"action_value": "on",<br>&nbsp;&nbsp;"device_value": "100",<br>&nbsp;&nbsp;"action_type</code> | `{"action":"turn_on","device":"desk_lamp"}` |
| Dim the bedroom light to 35%. | `The bedroom light to 35% is a 35% light bulb.` | `{"action":"set_brightness","device":"bedroom_light","value":35}` |

### 🎯 Как QLoRA изменил следование инструкциям

Исходный checkpoint уже был instruct-моделью. До адаптации она могла распознать просьбу выдать JSON, но ненадёжно следовала точным инструкциям по формату: добавляла пояснения и Markdown, придумывала лишние ключи, выбирала неправильные устройства, а иногда достигала лимита токенов до завершения JSON.

После QLoRA на [датасете умного дома](examples/smart-home-commands.jsonl) та же instruct-модель стала точно выполнять инструкции этой задачи: выдавать только JSON, использовать требуемые ключи, правильно определять действие и устройство и подставлять запрошенное числовое значение. Результат — **6/6 точных совпадений на отложенных тестовых случаях**. Измеренное улучшение относится к этому контракту вывода для умного дома, а не означает идеальное следование любым инструкциям в любых задачах.

## 🐍 Читаемый Python, а не чёрный ящик

AdaptML — не закрытый чёрный ящик: его LoRA/QLoRA-процесс представляет собой удобную настольную оболочку над обычными локальными Python-скриптами. Интерфейс превращает выбранные параметры в видимый словарь `SETTINGS`, запускает `workflow.py` и показывает журналы и результаты скрипта. **Check quality** работает так же через `check.py`.

Если вы знаете Python, вы можете точно понять происходящее и изменить это. Нажмите **Edit Python**, чтобы просмотреть или изменить исходный код, либо **Export Python script**, чтобы запустить и настроить его вне интерфейса с помощью входящей в комплект среды Python. UI — удобная отправная точка, а не скрытый протокол обучения.

![Редактируемый workflow.py с видимыми настройками модели и обучения](docs/screenshots/adaptml-python-settings.png)

![Фактическая реализация обучения на Python внутри AdaptML](docs/screenshots/adaptml-python-training.png)

## 📸 Скриншоты

### 🗂️ Библиотека локальных текстовых моделей

![Библиотека AdaptML с локальными текстовыми моделями Qwen2.5 и SmolLM2](docs/screenshots/adaptml-model-library.png)

### 🔬 Исследование модели изнутри

Откройте дерево модели, чтобы изучить embeddings, слои декодера, нормализацию, attention, MLP и выходную голову. Выберите токен, чтобы проследить его внутреннее представление по слоям в Activation space, а затем рассчитайте предсказания каждого слоя с помощью **Logit Lens** в **Token inspector**.

![AdaptML Explorer с деревом слоёв Qwen2.5, активациями токенов и Logit Lens](docs/screenshots/adaptml-explorer-activations.png)

### 🔤 Токенизация любого промпта

Введите произвольный текст и нажмите **Tokenize**, чтобы разбить его токенизатором выбранной модели. Полученные токены отображаются по отдельности; их можно выбирать для анализа активаций, attention и Logit Lens.

![AdaptML разбивает пользовательский промпт на токены Qwen2.5](docs/screenshots/adaptml-tokenization.png)

### ⚙️ Настройка QLoRA и сгенерированный workflow.py

![Настройки AdaptML QLoRA NF4 и сгенерированный Python workflow](docs/screenshots/adaptml-qlora-workflow.png)

### 📈 Реальный результат обучения QLoRA на SmolLM2

![Журнал выполнения AdaptML после обучения QLoRA на SmolLM2](docs/screenshots/adaptml-qlora-result.png)

## 🧭 Панели и прокрутка

Перетаскивайте разделитель под промптом или токенами, чтобы менять их высоту. Вертикальные разделители управляют шириной Explorer, Inspector и Workflow. Стрелки в заголовках разделов сворачивают их. Нижнюю панель можно открыть через вкладку или стрелку справа. Размеры и состояния разделов сохраняются. Колесо мыши прокручивает содержимое, а Ctrl+колесо изменяет масштаб графика.

## 🚀 Первый эксперимент

1. Откройте **Prompt**, введите запрос и нажмите **Tokenize**. На вкладке **Activations** нажмите **Run Base**, чтобы получить A.
2. Выберите входной или выходной токен в **View → Show Output A/B**. Щёлкните точку слоя на графике. **View → Toggle Inspector** показывает токен, Logit Lens и метрики.
3. Настройте концепт в **Tools → Intervention Settings**. Укажите слой и вес в inspector. Нажмите **Run Edited**, чтобы получить B.
4. Используйте **Analyze → Find First Divergence**, чтобы перейти к первому различающемуся токену. Проверьте совпадение входного префикса.
5. Нажмите **F9** на слое, чтобы переключить breakpoint, или выберите границу в контекстном меню слоя. **F5** запускает эксперимент с breakpoints и продолжает выполнение после паузы. **View → Show Debugger** открывает текущий контекст.
6. **Run → Fork Selected Run** сохраняет вариант в дереве Experiments. Следующий B становится дочерней ветвью. **File → Save Workspace As** сохраняет запуски, ветви и PCA-базис в `.aml`.
7. **Tools → Experiment Script** запускает серию измерений для выбранного токена. **File → Recent Workspaces** и **Recover Last Session** открывают историю рабочих областей.

## ✅ Артефакты и проверка

- [Новый визуальный референс](design/ide-reference.png)
- [Чек-лист](design/CHECKLIST.md)
- [Результаты проверки CPU](design/CPU-CHECK.json)
- [Проверка двух shard-файлов](design/SHARDED-CHECK.json)
- [Результаты проверки CUDA](design/CUDA-CHECK.json)
- [Статус покрытия спецификации](.agents/IMPLEMENTATION_STATUS.md)

## 🛠️ Разработка

Требуются Rust с целью `x86_64-pc-windows-msvc`, Visual Studio Build Tools с C++ и Windows SDK. Запускайте команды из Developer PowerShell:

```powershell
cargo build --release --locked
cargo test --release --locked --lib
cargo test --release --locked --test reference -- --ignored --nocapture
```

Команда проверки модели использует уже собранный EXE:

```powershell
$check = Start-Process .\target\release\adaptml.exe -ArgumentList '--self-test','design/CPU-CHECK.json' -Wait -PassThru
Get-Content -Raw design/CPU-CHECK.json
$check.ExitCode
```

Подробности сборки и флаги GPU приведены в [DEVELOPMENT.md](.agents/DEVELOPMENT.md). Поддерживаемые архитектуры описаны в [MODEL_SUPPORT.md](.agents/MODEL_SUPPORT.md).

## 📚 Workflow

Откройте **Workflow → Document Chat**. Пример включает PDF пылесоса AeroMini, датасет и настройки поиска. После обучения выберите **LoRA + RAG**. Базовая модель и LoRA-модель получают одинаковый вопрос и фрагменты PDF. **Open A/B in debugger** показывает обе трассы в центральном viewer и сохраняет предыдущие запуски в Experiments. В **Smart Home** разберите команду, проверьте аргументы на вкладке **Calls**, а затем выполните один шаг Python.

[Руководство по Workflow](.agents/KNOWLEDGE_STUDIO.md) · [Учебный сценарий](.agents/TUTORIALS.md) · [Формат проекта](.agents/PROJECT_FORMAT.md) · [Проверка Workflow](.agents/QA_REPORT.md)

## 📏 Локальный benchmark Workflow

Нативные chat-записи используют непустой массив `messages`, последним сообщением которого является целевой `assistant`. Chat template токенизатора обрабатывает все предыдущие сообщения с их исходными ролями; потери обучения покрывают только содержимое последнего assistant и EOS. LoRA и QLoRA используют одинаковые подготовленные примеры, а benchmark, Explorer и Agent API применяют одинаковый rendering. Не смешивайте записи `messages` и записи вопрос–ответ в одном датасете. Если `document_id` отсутствует, для проверки пересечений используется `family`.

При импорте JSONL, ZIP или AML диалог **Dataset split** показывает количество записей train, validation и test. Неразмеченные записи по умолчанию делятся как 80/10/10. Если несколько строк принадлежат одному документу, источнику или диалогу, выберите поле с их общим идентификатором. Связанные строки попадут в один split. После подтверждения подготовленный ZIP сохраняется в `Documents/AdaptML/datasets`. Существующие метки используются как заданы. Evaluate вычисляет валидационные потери, а **Quality check** запускает сценарий на test.

На шаге **1 · Training** редактор отображает `workflow.py`. После обучения перейдите к **2 · Quality check**, выберите папку адаптера и нужный сценарий. Редактор открывает `check.py` с функцией `check_case`, а панель показывает контрольную запись датасета. Значение Case 0 запускает все тесты; положительное число выбирает один случай по позиции. Оба файла можно редактировать и сохранять в AML. Python Export сохраняет файл текущего открытого шага.

Экспортированный скрипт запускается тем же Python, который использовался для обучения:

```powershell
python check.py --model MODEL_DIR --dataset PROJECT.aml --output ADAPTER_DIR
python check.py --model MODEL_DIR --dataset PROJECT.aml --output ADAPTER_DIR --case 1
python check.py --rescore PATH_TO_REPORT_JSON
```

Каждая проверка создаёт отдельную папку в каталоге адаптера с `report.html` и `report.json`. JSON хранит предсказания базовой модели и адаптера, эталоны, критерии, время inference, а также отпечатки датасета и адаптера. `--rescore` повторяет только оценку и записывает новый отчёт. Для текстовых сценариев выберите нужное правило на панели. Стенд Tool Calling распознаёт `set_light` и `list_lights` и использует локальный словарь состояния. Проверка инструментов включает дополнительный запрос чтения, который не должен менять состояние. Открытые ответы поддержки требуют ручной оценки в отчёте.

## 🔌 AdaptML Python API

Экспортируйте **Base + separate adapter**, чтобы получить переносимую папку с проверенной базовой моделью, весами адаптера и Python-пакетом `adaptml/`. Любой Python-harness с `torch`, `transformers` и `safetensors` может загружать и сравнивать одну и ту же модель. Запускайте harness из папки экспорта или добавьте её в `PYTHONPATH`:

```python
from adaptml import load, generate

model, tokenizer = load(enabled=True)
print(generate("Answer exactly: 2 + 2 = ?", enabled=True))
print(generate("Answer exactly: 2 + 2 = ?", enabled=False))  # unchanged base
print(generate(messages=[
    {"role": "system", "content": "Answer precisely."},
    {"role": "user", "content": "2 + 2 = ?"},
], max_new_tokens=20))
```

Для экспорта **Adapter only** передайте `base=r"/path/to/original/base"` в `load()` или `generate()`. Загрузчик проверяет SHA-256-отпечатки файлов базовой модели и адаптера перед применением LoRA. `load_model()` и `load_tokenizer()` также доступны по отдельности.

Программное обучение через `tools/lora_train.py` использует те же два метода, что и приложение: `quantization: "none"` для LoRA и `quantization: "nf4"` для QLoRA. Необязательная настройка `mode` выбирает целевые модули (`standard` для attention, `extended` для attention и MLP); она не выбирает другой trainer. Оба метода создают многослойные адаптеры, поддерживаемые этим загрузчиком экспорта.

Для пакетных запусков используйте `tools/benchmark_suite.py` из репозитория с Python, входящим в пакет AdaptML. Передайте каталог доверенных AML-файлов, каталог обученных адаптеров (подкаталоги с именами AML-файлов без расширений) и имя нового каталога отчёта. Скрипт выполняет встроенный `check.py` каждого проекта (или `workflow.py check` в старых AML-файлах) и создаёт `index.html` и `summary.json`.

## 🤝 Контрибьюторы

- [Sobolev5](https://github.com/Sobolev5) — создатель и maintainer проекта.
- [Kimi / Moonshot AI](https://github.com/MoonshotAI) — AI-контрибьютор: agent harness, LoRA/QLoRA workflow, установщик, документация и проверка.
