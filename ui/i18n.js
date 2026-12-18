"use strict";
// Only explicitly registered interface text is translated. Model data is never scanned.
const uiDictionary = new Map();
function uiWords(lines) {
  for (const line of lines.trim().split("\n")) {
    const [en, ru] = line.split("|\t");
    if (ru) {
      uiDictionary.set(en, [en, ru]);
      uiDictionary.set(ru, [en, ru]);
    }
  }
}
uiWords(`
Starting Python|	Запуск Python
Loading Python libraries|	Загрузка библиотек Python
Verifying dataset and adapter|	Проверка датасета и адаптера
Loading base model|	Загрузка базовой модели
Applying adapter|	Подключение адаптера
Generating answer|	Генерация ответа
Answer generated|	Ответ получен
Scoring answers and writing report|	Оценка ответов и запись отчёта
Example projects|	Примеры проектов
Projects|	Проекты
Choose a model for your project|	Выберите модель для проекта
Back to projects|	К проектам
Could not read the dataset.|	Не удалось прочитать датасет.
Maximum tokens per example (0 = model context)|	Максимум токенов на пример (0 = контекст модели)
Maximum tokens per example|	Максимум токенов на пример
Dataset validation|	Проверка датасета
Training tokens|	Токенов в train за эпоху
Maximum|	Максимум
Known document IDs|	Известных документов
Rows without document_id|	Строк без document_id
Model context|	Контекст модели
Configured token limit|	Заданный лимит
Document overlap can only be checked for rows with document_id.|	Проверка пересечений учитывает только строки с document_id. Для остальных число документов неизвестно.
Documents shared across splits|	Документы, попавшие в несколько выборок
Rows over the effective limit|	Строк сверх допустимого лимита
Skipped rows|	Пропущено строк
Created automatically when training starts|	Создаётся при запуске обучения
First record|	Первая запись
Dataset|	Данные
Preview|	Посмотреть
Validate|	Проверить данные
Create example…|	Создать пример…
Question field|	Поле вопроса
Answer field|	Поле ответа
Skip empty answers|	Пропускать пустые ответы
Gradient clip|	Норма градиента
Adapter folder|	Папка адаптера
Open adapter…|	Открыть адаптер…
Export weights|	Экспорт весов
Workflow examples|	Примеры Workflow
Current AML project|	Текущий AML-проект
Dataset browser|	Просмотр датасета
Search all records|	Поиск по всем записям
Previous page|	Назад
Next page|	Далее
Records|	Записи
Page|	Страница
Reading dataset…|	Чтение датасета…
Searching…|	Поиск…
No matching records|	Совпадений нет
Dataset is empty|	Датасет пуст
Dataset preview|	Пример данных
Execution log|	Журнал выполнения
Export dataset…|	Экспорт датасета…
Import…|	Импорт…
Save AML…|	Сохранить AML…
Benchmark|	Бенчмарк
Check scenario|	Проверить сценарий
Show check code|	Код проверки
Exact answer|	Точное совпадение
Test number (0 = all)|	Номер теста (0 — все)
1 · Train|	1 · Обучение
2 · Check quality|	2 · Проверка качества
Test rows|	Тестовых записей
No matching test row|	Тестовая запись не найдена
Quick run|	Быстрый прогон
Balanced|	Сбалансированный
Low memory|	Мало памяти
Edit Python|	Редактировать Python
Examples per batch|	Примеров в батче
Gradient accumulation|	Накопление градиента
LoRA alpha (0 = rank)|	Альфа LoRA (0 = ранг)
LoRA dropout|	Dropout LoRA
Weight decay|	Регуляризация весов
Warmup ratio|	Доля шагов warmup
Learning rate schedule|	Расписание скорости обучения
Attention projections|	Проекции внимания
Shuffle training rows|	Перемешивать примеры
Execution log height|	Высота журнала выполнения

Expand activation space|	Развернуть пространство активаций
Restore activation space · Esc|	Вернуть пространство активаций · Esc
Experiment|	Эксперимент
Project|	Проект
New project|	Новый проект
New project…|	Новый проект…
Open project…|	Открыть проект…
Save project as…|	Сохранить проект как…
Recent projects…|	Недавние проекты…
Transfer|	Импорт и экспорт
Import…|	Импорт…
Export…|	Экспорт…
Recovery|	Восстановление
Recovery…|	Восстановление…
Restore a saved session or an Explorer prompt draft.|	Восстановите сохранённый сеанс или черновик промпта исследования.
Wait for the current operation to finish.|	Дождитесь завершения текущей операции.
Load a model first.|	Сначала загрузите модель.
This model supports generation only.|	Для этой модели доступна только генерация текста.
Enter a prompt in Explorer first.|	Сначала введите промпт в режиме «Исследование».
Generate both A and B runs first.|	Сначала получите ответы A и B в режиме «Исследование».
Generate run A first.|	Сначала получите ответ A в режиме «Исследование».
Create or open a project first.|	Сначала создайте или откройте проект.
Select a captured token first.|	Сначала выберите токен с записанными активациями.
No running generation to pause.|	Сейчас нет генерации, которую можно приостановить.
No recovery session available.|	Нет сохранённого сеанса для восстановления.
Save the current project before starting a new one. Model weights will stay loaded.|	Перед созданием нового проекта сохраните текущий. Веса модели останутся загруженными.
Start new project|	Создать новый проект
Switch model…|	Сменить модель…
Choose a model.|	Выберите модель.
Device selected. Choose a model.|	Устройство выбрано. Выберите модель.
Project selected. Choose a model with research tools.|	Проект выбран. Выберите модель с поддержкой исследовательских инструментов.
Model information|	Сведения о модели
Backend|	Движок
Layers|	Слои
Hidden size|	Размер скрытого состояния
Settings|	Настройки
Open generation controls in Explorer.|	Открыть параметры генерации на экране исследования.
Inspect weight file…|	Просмотреть файл весов…
Browse tensors in a Safetensors file. Does not replace the loaded model.|	Просмотр тензоров Safetensors. Загруженная модель не меняется.
Workspace mode|	Режим работы
Switch to Explorer|	Перейти к исследованию модели
Panels|	Панели
Research panels…|	Панели исследования…
Panels belong to Explorer. Choosing a panel opens that workspace.|	Эти панели находятся в режиме «Исследование». При выборе панели откроется этот экран.
Model layers|	Слои модели
Token inspector|	Свойства токена
Explorer runs|	Запуски в исследовании
Analysis|	Анализ
Compare runs…|	Сравнение запусков…
Compare recorded A/B runs and inspect their differences.|	Сравните записанные запуски A и B и исследуйте различия.
Debug model…|	Отладка модели…
Inspect generation layer by layer in Explorer.|	Пошаговое исследование генерации по слоям модели.
Application|	Приложение
Getting started|	Начало работы
Find command…|	Найти команду…
No matching commands.|	Подходящих команд нет.
About AdaptML|	О программе AdaptML
Local text-model research and adaptation.|	Локальное исследование и адаптация текстовых моделей.
Explore layers and tokens, define a task, evaluate responses, train on reviewed examples and export the result.|	Исследуйте слои и токены, задайте требования, оцените ответы, обучите модель на проверенных примерах и экспортируйте результат.
Tool Calling prepares model responses for your harness. AdaptML does not execute tools in this workflow.|	Сценарий вызова инструментов подготавливает ответы модели для вашего приложения. Выполнение инструментов остаётся на стороне вашего приложения.
Explorer: inspect the model, prompt, tokens and layer activations.|	Исследование: просмотр модели, промпта, токенов и активаций слоёв.
Workflow: choose a task and follow its six steps from requirements to export.|	Адаптация: выберите задачу и пройдите шесть шагов от требований до экспорта.
File → Import adds sources, contracts or scenarios to the active task. File → Export saves projects and opens model export.|	«Файл → Импорт» добавляет документы, контракты или сценарии в текущую задачу. «Файл → Экспорт» позволяет сохранить проект и перейти к экспорту модели.
Use the ? buttons beside headings for help with the current step.|	Кнопки ? рядом с заголовками объясняют текущий шаг.
Choose what to import. Project data is added to the active adaptation task.|	Выберите, что импортировать. Данные проекта добавляются в текущий сценарий адаптации.
Document · PDF / text…|	Документ · PDF / текст…
Add a source to Document Chat.|	Добавить источник для чата по документам.
Question dataset · JSONL…|	Вопросы и ответы · JSONL…
Import training, validation and test questions.|	Импортировать вопросы для обучения, валидации и тестирования.
Document adapter…|	Адаптер проекта документов…
Import an existing adapter for this document project.|	Загрузить готовый адаптер для текущего проекта документов.
Output contract · JSON…|	Контракт ответа · JSON…
Import tools or the expected output schema.|	Импортировать описание инструментов или схему ожидаемого ответа.
Scenarios · JSON…|	Сценарии · JSON…
Add examples to the active task, preserving their data splits.|	Добавить примеры в текущую задачу с сохранением разбиения данных.
Prompt · text…|	Промпт · текст…
Open a text file in the Explorer prompt editor.|	Открыть текстовый файл в редакторе промпта исследования.
Experiment plan · JSON…|	План эксперимента · JSON…
Open a local research measurement plan.|	Открыть локальный план измерений для исследования.
Choose the result to save. Model export availability is shown on the Export step.|	Выберите результат для сохранения. Доступные варианты экспорта модели показаны на шаге «Экспорт».
Project · AML…|	Проект · AML…
Save the project, experiments and adaptation settings.|	Сохранить проект, эксперименты и настройки адаптации.
Adaptation results…|	Результаты адаптации…
Review packages, adapters and merged model export.|	Открыть варианты экспорта пакета, адаптера и объединённой модели.
Prompt · TXT…|	Промпт · TXT…
Save the Explorer prompt as a text file.|	Сохранить промпт исследования в текстовый файл.
Save the steering direction from the research model.|	Сохранить вектор направления для управления генерацией.
Ctrl+O · Open project   Ctrl+S · Save project as|	Ctrl+O · Открыть проект   Ctrl+S · Сохранить проект как
Ctrl+Shift+P · Find command   Ctrl+B · Show/hide model layers|	Ctrl+Shift+P · Найти команду   Ctrl+B · Показать/скрыть слои модели
Explorer only: F5 · Run / Continue   F6 · Pause   Shift+F5 · Stop|	В исследовании: F5 · Запуск / Продолжить   F6 · Пауза   Shift+F5 · Стоп
F9 · Breakpoint   F10 · Next layer   F11 · Step into|	F9 · Точка останова   F10 · Следующий слой   F11 · Шаг внутрь
Dataset split|	Разбиение датасета
Reading dataset…|	Читаю датасет…
Import dataset|	Импортировать датасет
Records|	Записей
Keep related records together|	Поле для группировки записей
Distinct groups|	Количество групп
Split individual rows|	Делить по отдельным строкам
This dataset already has a split. Import it as supplied.|	В датасете уже указаны выборки. При импорте сохранится исходное разбиение.
Train fits the model. Validation compares recipes. Test measures final quality.|	Train — примеры для обучения. Validation помогает выбрать настройки. Test показывает итоговое качество.
Choose the document, source or conversation ID if several rows share a source. Use individual rows for independent examples.|	Если несколько строк взяты из одного документа, источника или диалога, выбери поле с его идентификатором. Все строки с одним значением попадут в одну выборку. Независимые примеры можно делить по строкам.
Previously assigned rows keep their split.|	Уже размеченные записи сохранят свою выборку.
The test set is small. A single answer can change the score substantially.|	Тестовая выборка мала. Один ответ может заметно изменить итоговый балл.
Use percentages that total 100, with positive train and test shares.|	Сумма долей должна равняться 100%. Для train и test укажи положительные доли.
Too few independent groups for these shares. Reduce the number of splits or add more sources.|	Для этих долей мало независимых групп. Добавь источники или задай validation 0%, если достаточно двух выборок.
A group already belongs to more than one split. Choose another grouping field.|	Записи одной группы уже размечены в разных выборках. Проверь разметку или выбери другое поле.
The existing split needs both train and test rows.|	В готовом разбиении нужны записи и для train, и для test.
Menus: ↑ ↓ · Select   Enter · Activate   Esc · Close|	Меню: ↑ ↓ · Выбор   Enter · Выполнить   Esc · Закрыть
`);
uiWords(`
File|	Файл
Edit|	Правка
View|	Вид
Model|	Модель
Run|	Запуск
Debug|	Отладка
Analyze|	Анализ
Tools|	Инструменты
Help|	Справка
Task objective|	Цель задачи
Goal|	Сценарий
Return the reference answer exactly.|	Дать ответ, точно совпадающий с эталоном.
Extract the requested data as JSON. Keys, values and their types must match the reference.|	Извлечь запрошенные данные в JSON. Ключи, значения и их типы должны совпасть с эталоном.
Choose the tool and arguments that produce the expected result and state in the local harness.|	Выбрать инструмент и аргументы так, чтобы результат вызова и состояние тестового стенда совпали с эталоном.
Answer from the manual. The checker compares the duration and page when supplied, otherwise the full answer.|	Ответить по инструкции. Проверка сверяет время и страницу, если они указаны в эталоне. В остальных случаях сравнивает ответ целиком.
Give a brief support reply with one clarifying question. The checker counts words and questions. A reviewer judges relevance.|	Кратко ответить клиенту и задать один уточняющий вопрос. Скрипт проверяет длину ответа и число вопросительных знаков. Уместность вопроса оценивает человек.
LoRA / QLoRA|	LoRA / QLoRA
Training method|	Способ обучения
LoRA · full-precision base|	LoRA · полновесная база
QLoRA · 4-bit NF4 base|	QLoRA · 4-bit NF4 база
Frozen transformer weights use blocked 4-bit NF4 storage. Only LoRA matrices are trained; the exported adapter remains compatible with the original base.|	Замороженные веса трансформера хранятся в 4-bit NF4 блоках. Обучаются только LoRA-матрицы; экспортированный адаптер остаётся совместимым с исходной базой.
This project uses an edited check.py. Open Check quality to see the active scoring rule.|	В проекте изменён check.py. Действующее правило оценки можно посмотреть на этапе «Проверка качества».
Open|	Открыть
Text|	Текст
Answer a question using a manual excerpt and cite the page.|	Ответ по фрагменту инструкции с указанием страницы.
Write a short support reply with a clarifying question.|	Краткие ответы службы поддержки с уточняющим вопросом.
Extract the item name and quantity.|	Извлечение названия товара и количества.
Return the tool name and arguments as JSON.|	Запрос → имя инструмента и аргументы в JSON.
Classify warm and cool colors as 0 and 1.|	Тёплый или холодный цвет: классы 0 и 1.
Classify circles and squares as 0 and 1.|	Круг или квадрат: классы 0 и 1.
Generate colored disks from text descriptions.|	Цветные диски с текстовыми подписями.
Generate square tiles from text descriptions.|	Квадратные плитки с текстовыми подписями.
Transcribe spoken navigation commands.|	Синтезированная речь: навигационные команды.
Transcribe spoken numbers.|	Синтезированная речь: короткие числа.
Identify motion to the right or left.|	Направление движения: вправо или влево.
Identify upward or downward motion.|	Направление движения: вниз или вверх.
Compare in Explorer|	Сравнить в Explorer
Recent projects|	Недавние проекты
No model loaded|	Модель не загружена
Minimize|	Свернуть
Maximize|	Развернуть
Close|	Закрыть
Explorer|	Исследование
Workflow|	Адаптация
Inspector|	Инспектор
Document Chat|	Чат по документам
Tool Calling|	Вызов инструментов
Structured Output|	Структурированный ответ
Response Behavior|	Поведение модели
Documents|	Документы
Search|	Поиск
Chat|	Чат
Evaluate|	Оценка
Improve|	Обучение
Export|	Экспорт
Contract|	Контракт
Scenarios|	Сценарии
Playground|	Проверка запроса
Output schema|	Схема ответа
Instructions|	Инструкции
Examples|	Примеры
Ready|	Готово
Workflow saved|	Изменения сохранены
← Back|	← Назад
Stop|	Остановить
Open AML…|	Открыть AML…
Save AML…|	Сохранить AML…
New project|	Новый проект
Not evaluated|	Ещё не проверено
Recheck required|	Нужна повторная проверка
Validation only|	Только валидация
Evaluation available|	Есть результаты оценки
Review required|	Нужна ручная проверка
Checks passed|	Проверки пройдены
Checks failed|	Проверки не пройдены
Start a project|	Создание проекта
Create project|	Создать проект
Choose a task above. Model weights stay loaded when switching workflows.|	Выберите задачу сверху. При переключении задач веса модели остаются загруженными.
Base model|	Исходная модель
Adapted model|	Модель с адаптером
Model version|	Версия модели
Model instructions|	Инструкции модели
Instructions supplied to the model|	Инструкции, передаваемые модели
Task instructions|	Инструкции задачи
Output JSON Schema|	JSON Schema ответа
Model output framing|	Обрамление ответа
Raw JSON|	Чистый JSON
JSON inside <tool_call> tags|	JSON внутри тегов <tool_call>
Import JSON…|	Импортировать JSON…
Format JSON|	Форматировать JSON
Supported schema keywords|	Поддерживаемые ключевые слова схемы
Save requirements|	Сохранить требования
Load starter example|	Загрузить пример
Save changes before running or training the model.|	Сохраните изменения перед запуском или обучением модели.
Automatic checks|	Автоматические проверки
Required phrases|	Обязательные фразы
Forbidden phrases|	Запрещённые фразы
Required phrases · one per line · case-sensitive|	Обязательные фразы · по одной на строку · с учётом регистра
Forbidden phrases · one per line|	Запрещённые фразы · по одной на строку
Maximum characters · optional|	Максимум символов · необязательно
Human review decides whether a response meets the task.|	Соответствие ответа смыслу задачи определяется при ручной проверке.
Import a tools array or your output_schema. Tool execution belongs to your harness.|	Импортируйте массив tools или output_schema. Инструменты выполняет ваше внешнее приложение.
Define the output fields and types. Use scenarios to check extracted values.|	Задайте поля и типы ответа. Сценарии проверяют правильность извлечённых значений.
Add scenario|	Добавить сценарий
Edit scenario JSON|	Редактировать JSON сценариев
Validate and save|	Проверить и сохранить
How to split scenarios|	Как разделить сценарии
Train examples teach the model. Validation guides iteration. Held-out tests measure acceptance. Import appends scenarios; duplicates and groups spanning splits are rejected.|	Train — примеры для обучения. Validation — проверка в процессе настройки. Test — независимая итоговая проверка. Импорт добавляет сценарии. Дубликаты и группы из разных выборок не допускаются.
No scenarios yet|	Сценариев пока нет
Add a request and the expected response, or import a JSON scenario file.|	Добавьте запрос и ожидаемый ответ или импортируйте JSON со сценариями.
Request|	Запрос
Expected result|	Ожидаемый результат
Split|	Выборка
Remove|	Удалить
Scenario request|	Запрос сценария
Expected output|	Ожидаемый ответ
Train|	Обучение
Validation|	Валидация
Held-out test|	Независимый тест
train|	обучение
validation|	валидация
test|	тест
Add reviewed scenario|	Добавление проверенного сценария
Edit scenario|	Редактирование сценария
Reference answer|	Эталонный ответ
Expected JSON|	Ожидаемый JSON
Group · related prompts stay in one split|	Группа · связанные запросы относятся к одной выборке
Save scenario|	Сохранить сценарий
Workflow request|	Запрос к модели
Generate|	Получить ответ
Save as scenario|	Сохранить как сценарий
Model output|	Ответ модели
Format valid|	Формат корректен
Format invalid|	Ошибка формата
Schema valid|	Схема соблюдена
Schema mismatch|	Несоответствие схеме
Raw model output · unchanged|	Исходный ответ модели · без изменений
Raw model output|	Исходный ответ модели
Parsed result and checks|	Разобранный ответ и проверки
Correct / add to training|	Исправить / добавить в обучение
Inspect in Explorer|	Исследовать ответ
No response yet|	Ответа пока нет
Enter a request and select Generate. The original model output and validation checks appear here.|	Введите запрос и нажмите «Получить ответ». Здесь появятся исходный ответ модели и результаты проверки.
Generation settings|	Настройки генерации
Greedy decoding · 512 input tokens · up to 128 output tokens. Oversized contracts are rejected explicitly.|	Жадное декодирование · до 512 входных токенов · до 128 токенов ответа. При превышении лимита контракта появится ошибка.
Earlier requests|	Предыдущие запросы
Compare base / adapter|	Сравнить исходную модель и адаптер
Run baseline|	Оценить исходную модель
Evaluation split|	Выборка для оценки
Acceptance criteria|	Критерии готовности
No evaluation yet|	Оценка ещё не проводилась
Add scenarios, then run a baseline before training.|	Добавьте сценарии и оцените исходную модель до обучения.
Rules passed|	Правила соблюдены
Pending review|	Ожидают проверки
Passed|	Пройдено
Failed|	Не пройдено
Expected|	Ожидаемый ответ
Checks|	Проверки
Accept|	Принять
Reject|	Отклонить
Supervised fine-tuning|	Обучение на примерах
Epochs|	Эпохи
Rank|	Ранг
Learning rate|	Скорость обучения
Seed|	Сид
Training limits|	Ограничения обучения
Train new adapter|	Обучить новый адаптер
Train a new adapter|	Обучение нового адаптера
Start training|	Начать обучение
Add training examples before training an adapter.|	Добавьте примеры в выборку обучения перед запуском.
Add held-out test scenarios before training.|	Добавьте независимые тестовые сценарии перед обучением.
Training report · loss is not task acceptance|	Отчёт обучения · снижение ошибки не гарантирует качество
Verify improvement|	Проверка улучшения
Go to evaluation →|	Перейти к оценке →
Workflow package|	Пакет проекта
Export package…|	Экспортировать пакет…
Model artifact|	Файл модели
Export merged GGUF…|	Экспортировать модель в GGUF…
Verified GGUF template available.|	Доступен проверенный шаблон GGUF.
This base model has no verified GGUF template.|	Для этой модели нет проверенного шаблона GGUF.
No trained adapter for this task.|	Для этой задачи ещё нет обученного адаптера.
Reproduce the result|	Как воспроизвести результат
Document library|	Библиотека документов
Import document…|	Импортировать документ…
Edit project|	Редактировать проект
Search before generation|	Проверка поиска до генерации
Retrieval query|	Поисковый запрос
Retrieval settings|	Настройки поиска
Build / inspect index|	Построить / проверить индекс
Open source|	Открыть источник
Document question|	Вопрос по документам
Ask the documents|	Вопрос по документам
Ask|	Задать вопрос
Inspect latest run|	Исследовать последний запуск
Exact model input / raw answer|	Точный вход модели / исходный ответ
Conversation and retrieval settings|	Настройки диалога и поиска
Question set|	Набор вопросов
No dataset yet|	Датасет пока не добавлен
Edit JSONL|	Редактировать JSONL
Import JSONL…|	Импортировать JSONL…
Run evaluation|	Запустить оценку
Version|	Версия
Exact match|	Точное совпадение
Retrieval recall|	Полнота поиска
Citation precision|	Точность ссылок
Sources and checks|	Источники и проверки
Inspect comparison|	Исследовать сравнение
Open comparison in Explorer|	Открыть сравнение в исследовании
Source page|	Страница источника
Previous|	Назад
Next|	Далее
Save original PDF…|	Сохранить исходный PDF…
Extracted page text|	Извлечённый текст страницы
Select a document or a source reference to view its page here.|	Выберите документ или ссылку на источник, чтобы увидеть его страницу.
Check input|	Проверьте данные
What to fix|	Что нужно исправить
Suggested correction · review before saving|	Предложенное исправление · проверьте перед сохранением
Review corrected example|	Проверить исправленный пример
Open contract|	Открыть контракт
Technical details|	Технические подробности
The JSON is readable, but its fields do not match the contract.|	JSON читается, но его поля не соответствуют контракту.
The contract expects name; the model returned tool. Rename the field to name.|	Контракт требует поле name, а модель вернула tool. Замените название поля на name.
Return only valid JSON, without Markdown fences or surrounding prose.|	Ответ должен содержать только корректный JSON, без блоков Markdown и поясняющего текста.
Return JSON inside the required <tool_call> tags.|	Ответ должен содержать JSON внутри обязательных тегов <tool_call>.
No automatic correction is available. Compare the output with the contract and enter a reviewed reference answer.|	Автоматического исправления нет. Сравните ответ с контрактом и введите проверенный эталонный ответ.
This is a proposed training target, not a new model response. Check the tool and arguments yourself.|	Это предложенный эталон для обучения, а не новый ответ модели. Проверьте инструмент и аргументы вручную.
This request belongs to validation or test. Enter a separate training request; the original check stays unchanged.|	Этот запрос относится к валидации или тесту. Введите отдельный учебный запрос; исходная проверка останется без изменений.
Enter a distinct training request and verify its expected answer.|	Введите отдельный учебный запрос и проверьте ожидаемый ответ для него.
A scenario with this request already exists. Edit it in Scenarios or use a distinct request.|	Сценарий с таким запросом уже существует. Отредактируйте его на шаге «Сценарии» или введите другой запрос.
After saving: open Improve to train, then Evaluate to compare with the base model. Saving an example alone does not train the model.|	После сохранения перейдите в «Обучение», затем в «Оценку» для сравнения с исходной моделью. Сохранение примера само по себе не обучает модель.
Open a model|	Открытие модели
Preparing model|	Подготовка модели
Working…|	Выполняется…
Local models|	Локальные модели
Model folder|	Папка модели
Browse…|	Обзор…
Download|	Скачать
Model ID|	ID модели
AML projects|	Проекты AML
Open project…|	Открыть проект…
Remove selection|	Снять выбор
Refresh|	Обновить
Available on this computer|	Доступно на этом компьютере
Example repositories|	Примеры репозиториев
Select a model folder|	Выберите папку модели
Model workspace|	Рабочая область моделей
Explore model weights or open a supported text model for generation and training.|	Изучайте веса в Explorer или выберите поддерживаемую текстовую модель для генерации и обучения.
Open a saved project with workflows, documents and tool definitions. Model weights are loaded separately.|	Откройте проект с процессами адаптации, документами и контрактами инструментов. Веса модели загружаются отдельно.
Select a local model or download one from Hugging Face.|	Выберите локальную модель или скачайте её с Hugging Face.
Run Base|	Исходная
Continue|	Продолжить
Compare Base / Edited|	Сравнить исходную / изменённую
Base only|	Только исходная
Edited only|	Только изменённая
Prompt|	Промпт
Tokens|	Токены
Console|	Консоль
Attention|	Внимание
Weights|	Веса
Concepts|	Концепты
Interventions|	Вмешательства
Selection|	Выделение
Settings|	Настройки
Cancel|	Отмена
Save|	Сохранить
Reset|	Сбросить
Apply|	Применить
Clear|	Очистить
`);
uiWords(`
Import sources and check their extracted text.|	Добавьте документы и проверьте извлечённый текст.
Check retrieval before generating an answer.|	Проверьте, находит ли поиск нужный фрагмент, до генерации ответа.
Ask a question and verify the answer against its source.|	Задайте вопрос и сверьте ответ с источником.
Define the instructions and output your application expects.|	Задайте инструкции и формат ответа, который ожидает ваше приложение.
Keep training examples and held-out checks separate.|	Разделите примеры для обучения и независимой проверки.
Try a request. Inspect the original response and its checks.|	Введите запрос, получите ответ и проверьте его формат и содержание.
Measure the base model and compare it with your adapter.|	Оцените исходную модель и сравните её с обученным адаптером.
Train on reviewed examples, then measure the result.|	Обучите модель на проверенных примерах, затем оцените результат.
Save the project or export a model artifact.|	Сохраните проект или экспортируйте файл модели.
Answer from documents, cite the source, and acknowledge missing information.|	Отвечать по документам, ссылаться на источник и сообщать об отсутствии информации.
Produce the correct tool request and arguments in your contract. Execution belongs to your harness.|	Выдавать правильное имя инструмента и аргументы по контракту. Выполнение остаётся за вашим приложением.
Return data that matches your schema and the expected values.|	Возвращать данные по схеме с ожидаемыми значениями.
Follow your response requirements. Review meaning as well as measurable rules.|	Следовать требованиям к ответу. Проверяйте смысл наряду с формальными правилами.
Every held-out scenario must pass. Both versions use identical requests and decoding settings. A small suite only supports claims about that suite.|	Каждый независимый тест должен быть пройден. Обе версии получают одинаковые запросы и настройки генерации. Малый набор подтверждает качество только на своих сценариях.
Train LoRA or QLoRA adapter matrices across the transformer layers. Base weights stay frozen.|	Обучение матриц LoRA или QLoRA в слоях трансформера. Веса базовой модели остаются замороженными.
48 train/validation examples · 128 answer tokens per example. RL and DPO are not implemented. Oversized datasets are rejected.|	До 48 примеров обучения и валидации · до 128 токенов ответа на пример. RL и DPO не реализованы. При превышении лимитов появится ошибка.
Training uses only train examples; validation measures loss. Save AML first to retain the current adapter version. On success the active adapter for this task is replaced; evaluation history is retained.|	Для обучения используется только выборка train; validation измеряет ошибку. Сохраните AML, чтобы сохранить текущий адаптер. При успешном обучении адаптер задачи будет заменён, история оценок сохранится.
Compare on validation while iterating. Use the held-out test split for acceptance. Training completion alone does not establish improved quality.|	При настройке сравнивайте версии на валидации. Для итоговой приёмки используйте независимый тест. Завершение обучения само по себе не подтверждает улучшение качества.
The contract or scenarios changed after training. Run evaluation again before accepting this adapter.|	Контракт или сценарии изменились после обучения. Повторите оценку перед приёмкой адаптера.
Save the project, contract or documents, scenarios, raw outputs and reports. Base weights are referenced by identity and are not copied.|	Сохранение проекта, контракта или документов, сценариев, исходных ответов и отчётов. Сохраняется ссылка на исходные веса, сами веса не копируются.
AdaptML workflow adapters use a custom format. Merged GGUF export requires a verified template for the base model.|	Адаптеры AML-workflow используют собственный формат AdaptML. Для экспорта модели в GGUF нужен проверенный шаблон исходной модели.
Use the same base weights, chat template, contract, instructions and decoding settings. Exported raw runs include the exact prompt. AdaptML adapters are not standard PEFT files. Tool execution and external integration remain outside this workflow.|	Используйте те же веса, шаблон чата, контракт, инструкции и настройки декодирования. Экспорт содержит точный промпт. Адаптеры AdaptML не являются файлами стандартного PEFT. Выполнение инструментов и внешняя интеграция остаются за вашим приложением.
Import a PDF or supported text document. Scanned PDFs require OCR before import.|	Добавьте PDF или поддерживаемый текстовый документ. Для сканов сначала нужно распознавание текста.
Check the extracted text, then continue to Search.|	Проверьте извлечённый текст, затем перейдите к поиску.
BM25 lexical retrieval. Check whether the relevant passage is found before changing the model.|	Лексический поиск BM25. Перед изменением модели убедитесь, что поиск находит нужный фрагмент.
No citation in this response. Retrieved context is shown below for manual verification.|	В ответе нет ссылки. Найденный контекст показан ниже для ручной проверки.
Recent turns are included within the 512-token input budget. Retrieval uses the current question. Name the object explicitly if a follow-up retrieves the wrong passage.|	Последние реплики включаются в лимит 512 входных токенов. Поиск использует текущий вопрос. Если уточнение находит неверный фрагмент, явно укажите предмет вопроса.
Exact match and token overlap are automatic proxies. Review factual support in the cited pages.|	Точное совпадение и пересечение токенов — косвенные автоматические метрики. Проверьте подтверждение фактов на страницах источников.
Generate a response in this session to inspect its activations.|	Сначала получите ответ в этом сеансе, чтобы исследовать его активации.
Add scenarios in this split first.|	Сначала добавьте сценарии в эту выборку.
`);
uiWords(`
Required field is missing|	Отсутствует обязательное поле
Field is not allowed|	Поле не разрешено контрактом
Wrong value type|	Неверный тип значения
Value must equal|	Значение должно быть равно
Allowed values|	Допустимые значения
More than one schema alternative matches|	Подходит больше одного варианта схемы
Value violates a schema constraint|	Значение нарушает ограничение схемы
Schema constraint failed|	Ограничение схемы не соблюдено
Selected model|	Выбранная модель
No model selected|	Модель не выбрана
Open a saved workflow, documents and tool definitions. Model weights are loaded separately.|	Откройте сохранённый проект с документами и контрактами инструментов. Веса модели загружаются отдельно.
Safetensors weights, config.json and tokenizer files. Downloaded repository folders are also supported.|	Веса Safetensors, config.json и файлы токенизатора. Поддерживаются и папки скачанных репозиториев.
The model opens automatically when the download finishes.|	После скачивания модель откроется автоматически.
Export Python script…|	Экспортировать Python-скрипт…
Scanning the application models folder…|	Поиск моделей в папке приложения…
Instruction-tuned · small CPU model|	Обучена инструкциям · небольшая модель для CPU
Instruction-tuned · multilingual|	Обучена инструкциям · многоязычная
Base model · text completion|	Базовая модель · продолжение текста
Architecture|	Архитектура
Layers / hidden size|	Слои / размер скрытого состояния
Capabilities|	Возможности
Execution|	Выполнение
Pause|	Приостановить
Restart|	Повторить запуск
Step Layer|	Шаг по слоям
Step Into|	Шаг внутрь
Step Token|	Шаг по токенам
Debug steps|	Шаги отладки
Comparison mode|	Режим сравнения
A · Base model|	A · Исходная модель
B · Edited run|	B · Изменённый запуск
New tokens|	Новые токены
Temperature|	Температура
Repetition penalty|	Штраф за повторение
Chat markers|	Служебные токены
Boost|	Усилить
EXPLORER|	МОДЕЛЬ
EXPERIMENTS|	ЭКСПЕРИМЕНТЫ
Activations|	Активации
Tensor|	Тензор
Diff|	Различия
Activation space|	Пространство активаций
Tokenize|	Токенизировать
Inspect|	Инспектировать
Input tokens|	Токены входа
Results A/B|	Результаты A/B
Different input tokens|	Разные входные токены
First differing token|	Первое расхождение на токене
Identical output tokens|	Выходные токены совпали
First divergence|	Первое расхождение
Output A/B|	Ответы A/B
Debugger|	Отладчик
Profiler|	Профилировщик
Problems|	Проблемы
Calls|	Вызовы
Tensors|	Тензоры
Open Safetensors…|	Открыть Safetensors…
Filter by name or layer|	Фильтр по имени или слою
Tensor filter|	Фильтр тензоров
Type|	Тип
Shape|	Размерность
Comparison A/B|	Сравнение A/B
Find first divergence|	Найти первое расхождение
Step|	Шаг
Base token (A)|	Токен Base (A)
Edited token (B)|	Токен Edited (B)
Margin A|	Отрыв A
Margin B|	Отрыв B
Capture attention|	Получить веса внимания
Select a token from a run before capturing attention.|	Выберите токен запуска перед просмотром внимания.
TOKEN INSPECTOR|	ИНСПЕКТОР ТОКЕНА
Select a token|	Выберите токен
Next token|	Следующий токен
Calculate|	Рассчитать
Activation difference|	Разница активаций
Cosine similarity|	Косинусное сходство
L2 shift|	L2-сдвиг
Intervention|	Вмешательство
Layer|	Слой
Run with Interventions|	Запустить с вмешательствами
Layer coordinates|	Координаты слоя
PCA · baseline fit|	PCA · по исходной модели
PCA · scaled axes|	PCA · нормированные оси
Generation Settings|	Настройки генерации
Intervention Settings|	Настройки вмешательства
New Workspace|	Новая рабочая область
Open Workspace|	Открыть рабочую область
Save Workspace As|	Сохранить рабочую область как
Recent Workspaces|	Последние рабочие области
Recover Last Session|	Восстановить последний сеанс
Restore Last Draft|	Восстановить последний черновик
Open Model|	Открыть модель
Open Prompt|	Открыть промпт
Save Prompt|	Сохранить промпт
Toggle Explorer|	Показать / скрыть исследование
Toggle Inspector|	Показать / скрыть инспектор
Open Workflow|	Открыть адаптацию
Swap Explorer and Inspector|	Поменять панели местами
Show Output A/B|	Показать ответы A/B
Show Debugger|	Показать отладчик
Reset Layout|	Сбросить расположение панелей
Open Model Folder|	Открыть папку модели
Open SmolLM2 135M|	Открыть SmolLM2 135M
Open Safetensors|	Открыть Safetensors
Run Example A/B|	Запустить пример A/B
Reproduce Recorded Run|	Повторить записанный запуск
Fork Selected Run|	Создать ветку выбранного запуска
Run with Breakpoints|	Запустить с точками останова
Toggle Layer Breakpoint|	Переключить точку останова слоя
Inspect Paused State|	Исследовать состояние паузы
Conditional Breakpoint|	Условная точка останова
Application log|	Журнал приложения
Find First Divergence|	Найти первое расхождение
Compare on A’s Tokens|	Сравнить на токенах A
Patch B from A|	Подставить активации A в B
Export Steering Vector|	Экспортировать вектор направления
Workflow settings width|	Ширина панели настроек Workflow
Experiment Script|	Скрипт эксперимента
Open Experiment Script|	Открыть скрипт эксперимента
Keyboard Shortcuts|	Горячие клавиши
Keyboard shortcuts|	Горячие клавиши
Review run in Workflow|	Проверить запуск в адаптации
No run selected|	Запуск не выбран
Generate or select an Explorer run first.|	Сначала выполните или выберите запуск в исследовании.
Chunk size · words|	Размер фрагмента · слова
Overlap · words|	Перекрытие · слова
Context budget · tokens|	Лимит контекста · токены
Split sentence lines|	Разбивать на предложения
Project requirements|	Требования проекта
Name|	Название
Desired outcome|	Ожидаемый результат
Evaluation language|	Язык оценки
Switch to Workflow|	Переключиться в адаптацию
Show or hide Explorer (Ctrl+B)|	Показать или скрыть Explorer (Ctrl+B)
Show or hide the token inspector|	Показать или скрыть инспектор токена
Maximum number of new tokens|	Максимальное количество новых токенов
Zero uses greedy decoding|	При 0 используется Greedy
Seed for reproducible sampling|	Seed для воспроизводимой выборки
Zero samples from all tokens|	При 0 выбор из всех токенов
Cumulative probability threshold|	Порог суммарной вероятности кандидатов
Penalty for repeated tokens|	Штраф за повторение токенов
Show chat control tokens|	Показать служебные токены чата
Select text in the editor to boost it in the edited run|	Выделите фрагмент в редакторе, чтобы усилить его в Edited run
Boost selected text|	Усилить выделенный фрагмент
Clear boost|	Снять усиление
Open prompt from file|	Открыть промпт из файла
Go to generation settings|	Перейти к настройкам генерации
Expand or restore editor height|	Увеличить или вернуть высоту редактора
Expand editor|	Увеличить редактор
Zoom out|	Уменьшить масштаб графика
Zoom in (Ctrl+wheel)|	Увеличить масштаб графика (Ctrl+колесо)
Zoom in|	Увеличить масштаб графика
Reset chart view|	Сбросить вид графика
Jump to the first divergence|	Перейти к первому расхождению
Collapse inspector|	Свернуть инспектор
Expand or collapse the bottom panel|	Развернуть или свернуть нижнюю панель
Run B with the configured activation interventions|	Запустить B с настроенными вмешательствами в активации
Pause (F6)|	Приостановить (F6)
Stop (Shift+F5)|	Остановить (Shift+F5)
Re-run current experiment|	Повторить текущий эксперимент
Step Layer (F10)|	Шаг по слоям (F10)
Step Into (F11)|	Шаг внутрь (F11)
`);
let uiLanguage = "en";
try {
  uiLanguage = localStorage.getItem("adaptml-language") === "ru" ? "ru" : "en";
} catch {}
const uiBindings = new Set();
function uiCountPages(n) {
  if (uiLanguage !== "ru") return `${n} ${n === 1 ? "page" : "pages"}`;
  const d = n % 10,
    h = n % 100;
  return `${n} ${h >= 11 && h <= 14 ? "страниц" : d === 1 ? "страница" : d >= 2 && d <= 4 ? "страницы" : "страниц"}`;
}
function uiT(source) {
  const s = String(source ?? ""),
    pair = uiDictionary.get(s);
  if (pair) return pair[uiLanguage === "ru" ? 1 : 0];
  const generation = s.match(/^Генерация ([AB])(.*)$/);
  if (generation)
    return uiLanguage === "ru"
      ? s
      : `Generation ${generation[1]}${generation[2]}`;
  const margin = s.match(/^отрыв top-1(.*)$/);
  if (margin) return uiLanguage === "ru" ? s : `top-1 margin${margin[1]}`;
  const exported = s.match(/^Exported: (.*)$/);
  if (exported)
    return uiLanguage === "ru" ? `Экспортировано: ${exported[1]}` : s;
  if (s.endsWith(" →")) return uiT(s.slice(0, -2)) + " →";
  const layer = s.match(/^(?:Layer|Слой) (\d+)(.*)$/);
  if (layer)
    return `${uiLanguage === "ru" ? "Слой" : "Layer"} ${layer[1]}${layer[2]}`;
  const dimensions = s.match(/^(.*) · (\d+) слоя · (\d+) координат$/);
  if (dimensions)
    return uiLanguage === "ru"
      ? s
      : `${dimensions[1]} · ${dimensions[2]} layers · ${dimensions[3]} dimensions`;
  const position = s.match(/^(Позиция|Шаг) (\d+) · (Вход|Ответ)$/);
  if (position)
    return uiLanguage === "ru"
      ? s
      : `${position[1] === "Шаг" ? "Step" : "Position"} ${position[2]} · ${position[3] === "Вход" ? "Input" : "Output"}`;
  if (uiLanguage === "ru") {
    const counts = s.match(/^(\d+) train · (\d+) validation · (\d+) test$/);
    if (counts)
      return `${counts[1]} обучение · ${counts[2]} валидация · ${counts[3]} тест`;
    const report = s.match(
      /^Evaluation (\d+) · (test|validation) · (.*?)( · previous configuration)?$/,
    );
    if (report)
      return `Оценка ${report[1]} · ${uiT(report[2])} · ${uiT(report[3])}${report[4] ? " · прежняя конфигурация" : ""}`;
    if (s.startsWith("Scenarios · ")) return s.replace("Scenarios", "Сценарии");
  }
  return s;
}
function uiLabel(el, source) {
  let node = [...el.childNodes].find((n) => n.nodeType === 3);
  if (!node) {
    node = document.createTextNode("");
    el.prepend(node);
  }
  for (const b of uiBindings) if (b.node === node) uiBindings.delete(b);
  const binding = { node, source: String(source ?? "") };
  uiBindings.add(binding);
  node.nodeValue = uiT(binding.source);
  return el;
}
function uiEl(tag, text, cls) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) uiLabel(el, text);
  return el;
}
function uiAttr(el, attr, source) {
  for (const b of uiBindings)
    if (b.node === el && b.attr === attr) uiBindings.delete(b);
  uiBindings.add({ node: el, attr, source });
  el.setAttribute(attr, uiT(source));
}
function uiSetLanguage(lang) {
  uiLanguage = lang === "ru" ? "ru" : "en";
  try {
    localStorage.setItem("adaptml-language", uiLanguage);
  } catch {}
  document.documentElement.lang = uiLanguage;
  for (const b of uiBindings) {
    if (!b.node.isConnected) {
      uiBindings.delete(b);
      continue;
    }
    if (b.attr) b.node.setAttribute(b.attr, uiT(b.source));
    else b.node.nodeValue = uiT(b.source);
  }
  document
    .querySelectorAll("[data-language]")
    .forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.language === uiLanguage)),
    );
  uiCloseHelp();
  document.dispatchEvent(new CustomEvent("languagechange"));
}
const uiHelp = new Map();
function uiHelpEntry(keys, en, ru) {
  uiWords(en + "|\t" + ru);
  for (const key of keys.split("|")) uiHelp.set(key, en);
}
uiHelpEntry(
  "Contract|Output schema|Model instructions|Save requirements",
  "Set the response contract, then save it. A tools contract describes allowed requests; AdaptML does not execute them.",
  "Задайте контракт ответа и сохраните его. Контракт инструментов описывает допустимые вызовы; AdaptML их не выполняет.",
);
uiHelpEntry(
  "Instructions|Automatic checks",
  "Describe the desired response and add measurable rules. Examples teach style and decisions; manual review checks meaning beyond phrase matches. Save requirements before generating.",
  "Опишите желаемый ответ и добавьте проверяемые правила. Примеры учат стилю и решениям; ручная проверка оценивает смысл, а не только совпадение фраз. Сохраните требования перед генерацией.",
);
uiHelpEntry(
  "Scenarios|Examples|Add scenario|Save scenario|Save as scenario",
  "Each scenario pairs a request with a reviewed answer. Train teaches; validation guides tuning; test checks unseen requests. Keep related requests in the same split.",
  "В каждом сценарии есть запрос и проверенный ответ. Train обучает, validation помогает настройке, test проверяет новые запросы. Связанные запросы должны быть в одной выборке.",
);
uiHelpEntry(
  "Playground|Generate|Model output",
  "Generate one response without changing weights. Read the raw output, check the reported mismatch, then review a corrected example. Training is a separate step.",
  "Получите один ответ без изменения весов. Посмотрите исходный ответ, разберите ошибку и проверьте исправленный пример. Обучение запускается на отдельном шаге.",
);
uiHelpEntry(
  "Evaluate|Run baseline|Run evaluation|Compare base / adapter",
  "Run the same scenarios on both model versions. A schema pass verifies structure; expected values and manual review verify meaning. Changed requirements make older reports stale.",
  "Запустите одинаковые сценарии для обеих версий. Схема проверяет структуру; ожидаемые значения и ручная проверка — смысл. После изменения требований старые отчёты нужно обновить.",
);
uiHelpEntry(
  "Improve|Train new adapter|Start training|Supervised fine-tuning",
  "Add reviewed train examples first. Choose LoRA for a full-precision base or QLoRA for 4-bit NF4 base storage. Both train adapter matrices in the transformer layers. Target modules are a separate setting. Then evaluate against the base model; lower loss alone is not acceptance.",
  "Сначала добавьте проверенные учебные примеры. Выберите LoRA для полновесной базы или QLoRA для хранения базы в 4-bit NF4. Оба метода обучают матрицы адаптера в слоях трансформера. Обучаемые модули выбираются отдельно. Затем сравните модель с исходной: снижение ошибки обучения ещё не означает готовность.",
);
uiHelpEntry(
  "Export|Workflow package|Model artifact",
  "AML saves project state. A package includes scenarios and reports, without base weights. GGUF export is available only with an adapter and a verified model template.",
  "AML сохраняет состояние проекта. Пакет содержит сценарии и отчёты без исходных весов. Экспорт GGUF доступен только при наличии адаптера и проверенного шаблона модели.",
);
uiHelpEntry(
  "Documents|Document library|Import document…",
  "Import a document and inspect its extracted text. Empty text from a scanned PDF needs OCR outside AdaptML. Next, check retrieval on the Search step.",
  "Добавьте документ и проверьте извлечённый текст. Для пустого текста сканированного PDF нужно распознавание вне AdaptML. Затем проверьте поиск на следующем шаге.",
);
uiHelpEntry(
  "Search|Search before generation|Retrieval settings",
  "Search retrieves passages by words using BM25. Verify that the answer is present in the retrieved text before adjusting the model or training.",
  "Поиск BM25 находит фрагменты по словам. Убедитесь, что в найденном тексте есть ответ, прежде чем менять или обучать модель.",
);
uiHelpEntry(
  "Chat|Ask|Ask the documents",
  "The model answers using retrieved passages. Open citations and verify facts. Missing information should be acknowledged; a plausible answer is not proof.",
  "Модель отвечает по найденным фрагментам. Откройте ссылки и проверьте факты. При нехватке информации модель должна сообщить об этом; правдоподобный ответ не доказывает правильность.",
);
uiHelpEntry(
  "Model version",
  "Base uses the loaded weights. Adapted adds the adapter for this task. The adapted option appears only after training or importing an adapter.",
  "Исходная версия использует загруженные веса. Версия с адаптером применяет адаптер текущей задачи. Она появляется после обучения или импорта адаптера.",
);
uiHelpEntry(
  "Correct / add to training|Review corrected example",
  "Review the proposed answer before saving. For a held-out request, create a separate training example so the test stays independent. Then train and evaluate.",
  "Проверьте предложенный ответ перед сохранением. Для тестового запроса создайте отдельный учебный пример, чтобы тест оставался независимым. Затем запустите обучение и оценку.",
);
uiHelpEntry(
  "Output JSON Schema|Format JSON",
  "JSON Schema defines allowed fields, types and required values. Format JSON only indents your text; it does not repair the schema or train the model.",
  "JSON Schema задаёт допустимые поля, типы и обязательные значения. Форматирование JSON меняет только отступы; оно не исправляет схему и не обучает модель.",
);
uiHelpEntry(
  "Epochs",
  "Number of passes over training examples. More passes may overfit; compare validation and held-out results.",
  "Число проходов по учебным примерам. Избыток эпох может вызвать переобучение; сравнивайте результаты валидации и независимого теста.",
);
uiHelpEntry(
  "Rank",
  "LoRA adapter size. A larger rank adds trainable parameters and memory use; it does not guarantee better answers.",
  "Размер LoRA-адаптера. Больший ранг добавляет обучаемые параметры и расход памяти, но не гарантирует лучшие ответы.",
);
uiHelpEntry(
  "Learning rate",
  "Optimizer step size. Excessive values can destabilize training. Compare loss and task metrics after each run.",
  "Размер шага оптимизатора. Слишком высокое значение может нарушить обучение. После запуска сравните ошибку и метрики задачи.",
);
uiHelpEntry(
  "Seed",
  "Controls training randomness for repeatable comparisons with the same model, examples and settings.",
  "Управляет случайностью обучения для повторяемых сравнений при одинаковой модели, примерах и настройках.",
);
uiHelpEntry(
  "Open a model|Local models|Browse…",
  "Choose a model folder with config.json, tokenizer files and Safetensors weights. An AML project contains task data; model weights must be loaded separately.",
  "Выберите папку с config.json, токенизатором и весами Safetensors. AML содержит данные задачи; веса модели загружаются отдельно.",
);
uiHelpEntry(
  "Hugging Face|Download",
  "Enter organization/model-name. The model opens automatically once its files are downloaded. Architecture and available memory determine compatibility.",
  "Введите organization/model-name. После скачивания модель откроется автоматически. Совместимость зависит от архитектуры и доступной памяти.",
);
uiHelpEntry(
  "AML projects|Open project…",
  "Open a saved workflow, its documents, scenarios and adapters. Select compatible model weights separately, then load the project and model together.",
  "Откройте сохранённую задачу, документы, сценарии и адаптеры. Отдельно выберите совместимые веса и загрузите модель вместе с проектом.",
);
uiHelpEntry(
  "Explorer|Inspector",
  "Inspect the prompt, tokens and model activations. Select a token to inspect its layers. Workflow and Explorer share the loaded model; switching screens preserves the task.",
  "Исследуйте промпт, токены и активации модели. Выберите токен для просмотра слоёв. Исследование и адаптация используют общую модель; переключение экранов сохраняет задачу.",
);
uiHelpEntry(
  "Run Base|Prompt",
  "Enter a prompt and run the base model. Select output tokens to inspect activations. Compare with an edited run to measure the effect of interventions.",
  "Введите промпт и запустите исходную модель. Выберите токены ответа для исследования активаций. Сравните с изменённым запуском, чтобы увидеть эффект вмешательств.",
);
uiWords(`
Running…|	Выполняется…
Run the model and select a token|	Запустите прогон и выберите токен
Select a token and layer|	Выберите токен и слой
B − A · click a coordinate to toggle Knockout|	B − A · клик по координате переключает Knockout
Activation · click to toggle Knockout|	Активация · клик переключает Knockout
Embeddings|	Эмбеддинги
Decoder layers|	Слои декодера
Input norm|	Нормализация входа
Self attention|	Самовнимание
Residual output|	Остаточный выход
Final norm|	Финальная нормализация
Output head|	Выходной слой
base · passed|	Исходная модель · пройдено
adapter · passed|	Адаптер · пройдено
Detecting compute devices…|	Определение устройств вычисления…
Reading model configuration…|	Чтение конфигурации модели…
Loading and verifying Safetensors weights…|	Загрузка и проверка весов Safetensors…
Running adaptation workflow…|	Выполнение задачи адаптации…
Workflow operation complete|	Операция адаптации завершена
Document answer ready|	Ответ по документам готов
Retrieving sources and generating answer…|	Поиск источников и генерация ответа…
Workspace opened|	Рабочее пространство открыто
Click Tokenize to inspect your changes.|	Нажмите «Токенизировать», чтобы разобрать изменения.
Enter a prompt and select Tokenize.|	Введите промпт и нажмите «Токенизировать».
No run|	Нет прогона
Run Base and Edited to compare them.|	Запустите Base и Edited для сравнения.
Per-layer projection for the selected position|	Проекция по слоям для выбранной позиции
Select a token after running the model|	Выберите токен после прогона
A and B have different input contexts.|	У A и B различаются входные контексты.
Open a weights file.|	Откройте файл весов.
No finite values in this sample|	В выборке нет конечных значений
Main concept|	Основной концепт
Attention boost|	Усиление внимания
Concept mixture|	Смесь концептов
+ Create concept|	+ Создать концепт
Scan concepts|	Скан концептов
Reset interventions|	Сбросить вмешательства
Apply and rerun B|	Применить и повторить B
Create|	Создать
Original answer|	Исходный ответ
Corrected answer|	Исправленный ответ
New concept|	Новый концепт
`);
uiWords(`
Compute device|	Устройство вычисления
Select a model. Device changes take effect when loading.|	Выберите модель. Устройство вычисления применяется при загрузке.
Document Chat · Vacuum manual|	Чат по документам · Инструкция пылесоса
Tool Calling · Smart home|	Вызов инструментов · Умный дом
Structured Output · Contacts|	Структурированный ответ · Контакты
Response Behavior · Support|	Поведение модели · Поддержка
Embedded PDF, source pages and held-out questions.|	Встроенный PDF, страницы источника и независимые проверочные вопросы.
Output contract, tool selection and argument checks. No execution.|	Контракт ответа, выбор инструмента и проверка аргументов. Без выполнения вызовов.
Extract name and age into a typed JSON object.|	Извлечение имени и возраста в JSON с заданными типами полей.
Response requirements, examples and human review.|	Требования к ответам, примеры и ручная проверка.
type (including nullable unions), properties, required, additionalProperties, items, enum, const, oneOf, anyOf, allOf, minimum, maximum, minLength, maxLength, minItems, maxItems. title, description and $schema are annotations. Other keywords, including $ref and pattern, are rejected.|	Поддерживаются type (включая типы с null), properties, required, additionalProperties, items, enum, const, oneOf, anyOf, allOf, minimum, maximum, minLength, maxLength, minItems, maxItems. title, description и $schema — аннотации. Остальные ключевые слова, включая $ref и pattern, не поддерживаются.
Error|	Ошибка
No model|	Нет модели
AML project saved|	Проект .aml сохранён
Loading model weights and tokenizer…|	Загрузка весов модели и токенизатора…
Enter a model ID in the form organization/model-name.|	Введите ID модели в формате organization/model-name.
Connecting to Hugging Face…|	Подключение к Hugging Face…
No models found in the application models folder. Use Browse to open another folder.|	В папке приложения моделей нет. Нажмите «Обзор», чтобы выбрать другую папку.
Generation + research tools|	Генерация и инструменты исследования
Text generation · research tools unavailable|	Генерация текста · исследование недоступно
Transformers · text generation only. Layer traces, interventions and debugger are unavailable for this architecture.|	Transformers · только генерация текста. Трассы слоёв, вмешательства и отладчик недоступны для этой архитектуры.
`);
uiWords(`
Explained variance|	Объяснённая дисперсия
Non-negative coordinate|	Неотрицательная координата
Negative coordinate|	Отрицательная координата
Save original document…|	Сохранить исходный документ…
Adaptation tasks|	Задачи адаптации
Workflow steps|	Шаги задачи
Main menu|	Главное меню
Scenario JSON|	JSON сценария
Operation stopped. Previous completed runs are retained.|	Операция остановлена. Предыдущие завершённые прогоны сохранены.
Prompt saved|	Промпт сохранён
Restored the last completed experiment|	Восстановлен последний завершённый эксперимент
Evaluation|	Оценка
train|	обучение
validation|	валидация
test|	тест
`);
uiWords(`
Page|	Страница
Score|	Оценка
End of response|	Конец ответа
Logit Lens calculated|	Logit Lens рассчитан
Input tokens match|	Входные токены совпадают
Output tokens match|	Выходные токены совпадают
Exporting merged GGUF…|	Экспорт объединённого GGUF…
Export folder|	Папка экспорта
Choose export folder|	Выберите папку экспорта
Knowledge project|	Новый проект
`);
uiWords(`
JSON array: {input, expected, split, group}. Splits: train, validation, test. Keep related requests in the same group and split.|	Массив JSON: {input, expected, split, group}. Выборки: train — обучение, validation — валидация, test — тест. Связанные запросы оставляйте в одной группе и выборке.
`);
uiWords(`
Document extracted and added|	Документ извлечён и добавлен
Original document saved|	Исходный документ сохранён
Extracting document text…|	Извлекаю текст документа…
Model is running. Pause at the next safe point.|	Модель выполняется. Можно остановиться на ближайшем безопасном шаге.
Run with a breakpoint to inspect a live decoder layer.|	Запустите модель с точкой останова для просмотра состояния слоя.
`);
uiWords(`
Save response requirements|	Сохранить требования к ответу
`);
uiHelpEntry(
  "Save response requirements",
  "Save the response instructions and automatic text checks. Human review remains separate.",
  "Сохранить инструкции и автоматические проверки текста. Ручная оценка смысла остаётся отдельной.",
);
uiWords(`
Target token|	Целевой токен
Revision|	Ревизия
Enter a prompt.|	Введите промпт.
Target token ID is outside the model vocabulary.|	ID целевого токена выходит за словарь модели.
Selected layer is outside the model.|	Выбранного слоя нет в модели.
Load a research model first.|	Сначала загрузите модель с поддержкой исследования.
`);
let uiHelpPopup = null;
function uiCloseHelp() {
  if (uiHelpPopup) {
    uiHelpPopup.anchor?.removeAttribute("aria-describedby");
    uiHelpPopup.remove();
    uiHelpPopup = null;
  }
}
function uiShowHelp(anchor, source) {
  uiCloseHelp();
  const box = uiEl("div", source, "ui-help-popup");
  box.id = "ui-help-popup";
  box.setAttribute("role", "tooltip");
  box.anchor = anchor;
  document.body.append(box);
  anchor.setAttribute("aria-describedby", box.id);
  const r = anchor.getBoundingClientRect();
  box.style.left =
    Math.max(10, Math.min(r.left, innerWidth - box.offsetWidth - 12)) + "px";
  box.style.top =
    Math.max(10, Math.min(r.bottom + 8, innerHeight - box.offsetHeight - 12)) +
    "px";
  uiHelpPopup = box;
}
function uiTip(el, key, visible = false) {
  const text = uiHelp.get(key);
  if (!text) return el;
  uiAttr(el, "title", text);
  if (visible) {
    const help = document.createElement("button");
    help.type = "button";
    help.className = "ui-help-button";
    help.textContent = "?";
    uiAttr(help, "aria-label", key);
    help.onmouseenter = () => uiShowHelp(help, text);
    help.onfocus = () => uiShowHelp(help, text);
    help.onmouseleave = () => {
      if (document.activeElement !== help) uiCloseHelp();
    };
    help.onblur = uiCloseHelp;
    help.onclick = (e) => {
      e.preventDefault();
      e.stopPropagation();
      uiShowHelp(help, text);
    };
    el.append(help);
  }
  return el;
}
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") uiCloseHelp();
});
document.addEventListener("pointerdown", (e) => {
  if (!e.target.closest(".ui-help-button,.ui-help-popup")) uiCloseHelp();
});
uiHelpEntry(
  "Activation space|Activations",
  "Each point represents a token's activation at a model layer. PCA projects many dimensions onto a few axes; visual distance alone does not establish semantic similarity.",
  "Каждая точка — активация токена на слое модели. PCA проецирует множество координат на несколько осей; расстояние на графике само по себе не доказывает смысловое сходство.",
);
uiHelpEntry(
  "Input tokens|Tokenize",
  "Tokenize shows how the model divides your prompt. Inspect captures the prompt activations. Selecting a token opens its layer details.",
  "Токенизация показывает разбиение промпта. Инспектирование вычисляет активации входа. Выберите токен для просмотра данных по слоям.",
);
uiHelpEntry(
  "Attention|Capture attention",
  "Select a run token and a layer, then capture attention. The table shows attention weights for that query; weights alone are not a complete explanation of the answer.",
  "Выберите токен запуска и слой, затем получите внимание. Таблица показывает веса внимания для этого запроса; они не являются полным объяснением ответа.",
);
uiHelpEntry(
  "Tensors|Open Safetensors",
  "Open a Safetensors file to inspect tensor names, shapes and values. This viewer does not edit model weights.",
  "Откройте Safetensors для просмотра имён тензоров, размеров и значений. Просмотр не изменяет веса модели.",
);
uiHelpEntry(
  "Comparison A/B|Results A/B|Diff",
  "Run the base and edited versions with the same prompt. Compare tokens and activations; different generated prefixes can also cause later differences.",
  "Запустите исходную и изменённую версии с одним промптом. Сравните токены и активации: разные начала ответов тоже вызывают дальнейшие различия.",
);
uiHelpEntry(
  "Intervention|Run with Interventions",
  "Configure a layer and steering strength, then run B. Interventions affect activations for that run; they are not saved model fine-tuning.",
  "Задайте слой и силу воздействия, затем запустите B. Вмешательства меняют активации этого запуска; это не дообучение весов модели.",
);
// Bind only initial, static chrome; dynamic user/model content is registered nowhere.
const uiWalker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
let uiNode;
while ((uiNode = uiWalker.nextNode())) {
  if (uiNode.parentElement?.closest("script,style,svg,pre,textarea,code"))
    continue;
  const text = uiNode.nodeValue.trim();
  if (uiDictionary.has(text)) {
    const before = uiNode.nodeValue.indexOf(text);
    uiBindings.add({ node: uiNode, source: text });
    uiNode.nodeValue = uiT(text);
  }
}
for (const el of document.querySelectorAll(
  "[title],[placeholder],[aria-label]",
))
  for (const attr of ["title", "placeholder", "aria-label"]) {
    const text = el.getAttribute(attr);
    if (text && uiDictionary.has(text)) uiAttr(el, attr, text);
  }
const uiLanguages = document.createElement("div");
uiLanguages.className = "ui-languages";
uiLanguages.setAttribute("role", "group");
uiLanguages.setAttribute("aria-label", "Interface language / Язык интерфейса");
for (const lang of ["ru", "en"]) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = lang.toUpperCase();
  b.dataset.language = lang;
  b.onclick = () => {
    uiSetLanguage(lang);
    window.ipc?.postMessage(
      JSON.stringify({ type: "ui_language", language: lang }),
    );
  };
  uiLanguages.append(b);
}
document.querySelector(".window-buttons").before(uiLanguages);
uiSetLanguage(uiLanguage);
for (const [id, key] of [
  ["local-heading", "Local models"],
  ["hub-heading", "Hugging Face"],
])
  uiTip(document.getElementById(id), key, true);
for (const [id, key] of [
  ["startup-browse", "Browse…"],
  ["startup-download", "Download"],
  ["toggle-explorer", "Explorer"],
  ["run-a", "Run Base"],
  ["run-b", "Run with Interventions"],
  ["tokenize", "Tokenize"],
  ["attention-load", "Capture attention"],
])
  uiTip(document.getElementById(id), key);
for (const [selector, key] of [
  ['[data-fold="prompt-content"]', "Prompt"],
  ['[data-fold="activation-content"]', "Activation space"],
  ['[data-fold="tokens-content"]', "Input tokens"],
  ["#tensors h1", "Tensors"],
  ["#compare h1", "Comparison A/B"],
  ["#attention h1", "Attention"],
]) {
  const el = document.querySelector(selector);
  if (el) {
    if (el.tagName === "BUTTON") {
      const host = document.createElement("span");
      el.after(host);
      uiTip(host, key, true);
    } else uiTip(el, key, true);
  }
}

uiWords(`
Task|	Задача
Data|	Данные
Fine-tuning|	Дообучение
Exam and export|	Экзамен и выгрузка
Define the result you expect from the model.|	Опишите результат, который ожидаете от модели.
Prepare reviewed training examples and separate exam cases.|	Подготовьте проверенные примеры и отдельный набор для экзамена.
Train on examples, then check whether the answers improved.|	Обучите модель на примерах, затем проверьте качество ответов.
Check held-out cases, review failures and export the result.|	Проведите экзамен, разберите ошибки и выгрузите результат.
Try a request|	Попробовать запрос
Save and export|	Сохранение и выгрузка
Training parameters|	Параметры обучения
Document task|	Задача по документам
Sources and examples|	Источники и примеры
Answers use document sources. Missing information must be acknowledged.|	Ответы опираются на документы. Если информации нет, модель должна сообщить об этом.
Documents supply retrieval context. Fine-tuning requires separate reviewed question-answer examples.|	Документы служат источниками для поиска. Для дообучения нужны отдельные проверенные вопросы и ответы.
Prepare data →|	Подготовить данные →
Keep exam questions separate from training examples.|	Храните экзаменационные вопросы отдельно от обучающих примеров.
Check source retrieval|	Проверить поиск по источникам
Retrieval can be evaluated without fine-tuning.|	Ответы с поиском по документам можно проверить без дообучения.
Continue without fine-tuning →|	Продолжить без дообучения →
Check extracted text and prepare question-answer examples below.|	Проверьте извлечённый текст и подготовьте вопросы с ответами ниже.
Edit data|	Изменить данные
Experiment tools…|	Инструменты исследования…
Research tools affect the current experiment. Interventions do not fine-tune model weights.|	Инструменты действуют на текущий эксперимент. Вмешательства не дообучают веса модели.
Workflow: choose a task, prepare data, fine-tune, then examine and export.|	Workflow: выберите задачу, подготовьте данные, выполните дообучение, затем экзамен и выгрузку.
After saving: open Fine-tuning, then Exam and export. Saving an example alone does not train the model.|	После сохранения откройте «Дообучение», затем «Экзамен и выгрузка». Сохранение примера само по себе не обучает модель.
`);

uiHelpEntry(
  "Task",
  "Define the task and save its requirements before preparing examples.",
  "Опишите задачу и сохраните требования перед подготовкой примеров.",
);
uiHelpEntry(
  "Data",
  "Review sources and examples. Keep related requests in one split and reserve separate exam cases.",
  "Проверьте источники и примеры. Связанные запросы храните в одном наборе, а для экзамена выделите отдельные случаи.",
);
uiHelpEntry(
  "Fine-tuning",
  "Train an adapter on reviewed examples. Training loss does not establish task quality.",
  "Обучите адаптер на проверенных примерах. Снижение ошибки обучения не доказывает качество ответов.",
);
uiHelpEntry(
  "Exam and export",
  "Compare held-out answers, review meaning and export. You can try requests without changing model weights.",
  "Сравните ответы на экзаменационные вопросы, проверьте смысл и выгрузите результат. Здесь можно пробовать запросы без изменения весов модели.",
);

uiWords(`
Validation before and after training|	Валидация до и после обучения
Run validation before training to record the baseline, then repeat after training.|	Запустите валидацию до обучения, чтобы зафиксировать исходный результат, затем повторите после обучения.
Run validation|	Проверить на валидации
`);

uiWords(`
Review cases|	Разобрать ответы
Preview source text|	Просмотреть текст источника
`);

uiWords(`
Starting training…|	Запускаем обучение…
Training in progress|	Идёт обучение
Current training stage|	Текущий этап обучения
Checking training data|	Проверяем обучающие данные
frozen features|	Подготавливаем признаки модели
Measuring initial loss|	Измеряем исходную ошибку
Measuring final validation loss|	Измеряем итоговую ошибку валидации
Training log|	Журнал обучения
Save training log…|	Сохранить журнал обучения…
Training failed|	Ошибка обучения
Training stopped|	Обучение остановлено
Adapter trained|	Адаптер обучен — качество нужно проверить
Training session interrupted|	Сеанс обучения прерван
`);

uiWords(`
Loading adapter matrix…|	Загружаем матрицу адаптера…
Adapter matrices are a correction to base weights: ΔW = (alpha / rank) × B × A.|	Матрицы адаптера задают поправку к базовым весам: ΔW = (alpha / rank) × B × A.
Matrix offset|	Индекс элемента матрицы
Go to value|	Перейти к элементу
Row|	Строка
Column|	Столбец
Value|	Значение
`);

uiWords(`
Prompt and activations|	Промпт и активации
`);

uiWords(`
Run Edited|	Изменённая
Recorded run|	Записанный запуск
Captured token|	Записанный токен
`);

uiWords(`
Choose a concept to steer the selected layer. Strength 0 disables steering; token boost is configured separately.|	Концепт задаёт направление изменения активаций выбранного слоя. Сила 0 отключает это воздействие; усиление токенов настраивается отдельно.
`);

uiWords(`
Filter shortcuts|	Фильтр по действию или клавише
Run B with breakpoints / Continue|	Запустить B с точками останова / Продолжить
Navigation|	Навигация
Select menu item|	Выбрать пункт меню
Open / close submenu|	Открыть / закрыть подменю
Activate selected item|	Выполнить выбранное действие
Close menu or dialog|	Закрыть меню или диалог
No matching shortcuts.|	Ничего не найдено.
Research shortcuts work in Explorer. Stepping requires a paused run.|	Клавиши исследования работают в разделе «Исследование». Для пошагового выполнения сначала приостановите запуск.
Project name|	Название проекта
Base model|	Базовая модель
Move panel|	Переместить панель
Drag to dock · click for positions|	Потяните для закрепления · нажмите для выбора позиции
Dock left|	Закрепить слева
Dock right|	Закрепить справа
Dock above|	Закрепить сверху
Dock below|	Закрепить снизу
1. Open a model and project|	1. Откройте модель и проект
Open Model → Open model folder and select a directory with config.json, tokenizer files and Safetensors weights. Wait for Ready.|	В меню «Модель → Открыть папку модели» выберите папку с config.json, токенизатором и весами Safetensors. Дождитесь статуса «Готово».
For a quick test, use File → Open project to open manual-examples/01-tools-start.aml from the preview folder with Qwen2.5-0.5B-Instruct.|	Для быстрого теста загрузите Qwen2.5-0.5B-Instruct. Через «Файл → Открыть проект» откройте manual-examples/01-tools-start.aml из папки тестовой сборки.
Save with File → Save project as. AML stores project data, adapters and experiments; base model files stay separate.|	Сохраните работу через «Файл → Сохранить проект как». AML хранит данные проекта, адаптеры и эксперименты; файлы базовой модели хранятся отдельно.
2. Inspect a prompt and compare runs|	2. Исследуйте промпт и сравните запуски
In Explorer → Research workspace, type a request. Tokenize splits it into tokens; Inspect runs the base model and records activations.|	В вкладке «Исследование» введите запрос. «Токенизировать» разбивает текст на токены; «Инспектировать» запускает исходную модель и записывает активации.
Run Base and Run Edited use the same prompt and generation settings. Edited applies configured interventions. Open Experiment tools to adjust them; activation steering is not LoRA training.|	«Запустить исходную» и «Запустить изменённую» используют один промпт и параметры генерации. Изменённый запуск применяет настроенные вмешательства. Откройте «Инструменты исследования», чтобы их задать. Вмешательство в активации не является обучением LoRA.
Select a recorded token and a model layer to inspect its vector. Output A/B shows both answers. Attention has run, token and layer selectors; click Capture attention after selecting them.|	Выберите токен записанного запуска и слой модели, чтобы исследовать вектор. В нижней панели результатов A/B видны оба ответа. Во «Внимании» выберите запуск, токен и слой, затем нажмите «Получить веса внимания».
Drag a panel grip to a docking area, or click it to choose a position. View → Reset Layout restores the default layout.|	Потяните за значок ⋮⋮ в заголовке панели к подсвеченной области или нажмите на него и выберите позицию. «Вид → Сбросить расположение» возвращает исходную раскладку.
3. Train and examine an adapter|	3. Дообучите модель и проверьте адаптер
Switch to Workflow. Task defines tools, a JSON schema, document answers or response style. For phone commands, choose Tool Calling and define each tool and its arguments.|	Перейдите в Workflow. На шаге «Задача» задайте вызовы функций, JSON-схему, ответы по документам или стиль. Для команд телефона выберите вызов функций и опишите каждую функцию и её аргументы.
On Data, import or edit reviewed input/output examples. Include paraphrases, typos, refusals and ambiguous requests. Keep related paraphrases in one split; reserve unseen requests for the exam.|	На шаге «Данные» загрузите или отредактируйте проверенные пары запрос–ответ. Добавьте перефразировки, опечатки, отказы и неоднозначные запросы. Близкие перефразировки держите в одной выборке; для экзамена оставьте новые запросы.
On Fine-tuning, start training. The status panel immediately shows the stage and elapsed time. Expand Training log for progress and loss; save the log after completion.|	На шаге «Дообучение» запустите обучение. Панель состояния сразу покажет этап и прошедшее время. Раскройте «Журнал обучения», чтобы увидеть ход работы и ошибку loss. После завершения журнал можно сохранить.
Exam and export compares the base model and adapter on held-out examples. Valid JSON only checks format: verify the tool, arguments and meaning too. Successful training does not mean acceptance passed.|	На шаге «Экзамен и выгрузка» сравните исходную модель и адаптер на отложенных примерах. Корректный JSON означает лишь правильный формат: проверьте имя функции, аргументы и смысл ответа. Завершение обучения не означает прохождение приёмки.
In Explorer, expand LoRA for the selected task. Open a trained lora_A or lora_B matrix to inspect dimensions and paged values.|	В дереве исследования раскройте LoRA выбранной задачи. Откройте обученную матрицу lora_A или lora_B: появятся размерности и значения с постраничным просмотром.
4. Save, export and try the result|	4. Сохраните, выгрузите и проверьте результат
Save AML to retain the adapter. On Exam and export, choose an available export option. Merged GGUF is intended for compatible local runtimes such as LM Studio.|	Сохраните AML, чтобы сохранить адаптер. На шаге «Экзамен и выгрузка» выберите доступный способ экспорта. Объединённый GGUF предназначен для совместимых локальных сред, например LM Studio.
Test the exported model with the same contract and prompt formatting. A phone harness parses and validates tool calls, checks permissions and executes actions. AdaptML itself does not switch on a flashlight.|	Проверьте выгруженную модель с тем же контрактом и оформлением промпта. Харнесс телефона разбирает вызовы функций, проверяет аргументы и разрешения и выполняет действия. Сам AdaptML фонарик не включает.
If different wording breaks the answer, add reviewed variations to training data and rerun the held-out exam. Do not copy exam answers into training.|	Если другая формулировка ломает ответ, добавьте проверенные вариации в обучающие данные и снова запустите отложенный экзамен. Не переносите экзаменационные ответы в обучение.
`);

uiWords(`
Training method|	Метод обучения
Target modules|	Обучаемые модули
Attention|	Внимание
Attention + MLP|	Внимание + MLP
Train adapter matrices with the full-precision base model.|	Обучение матриц адаптера с полновесной базовой моделью.
Train the same adapter matrices with frozen transformer weights stored in 4-bit NF4.|	Обучение тех же матриц адаптера с замороженными весами трансформера в 4-bit NF4.
Adapt attention across all model blocks. Recommended for most tasks.|	Адаптеры внимания во всех блоках модели. Рекомендуется для большинства задач.
Adapt attention and MLP across all blocks. Requires more memory and careful evaluation.|	Адаптеры внимания и MLP во всех блоках. Требуется больше памяти и тщательная проверка.
Up to 48 train/validation examples, 512 total tokens and 128 answer tokens per example. GPU memory is checked before loading; training never silently falls back to another configuration.|	До 48 примеров train/validation, до 512 токенов на пример и 128 токенов ответа. Свободная память GPU проверяется перед загрузкой; конфигурация не подменяется автоматически.
AdaptML adapters use a custom format. Merged GGUF includes every trained module and requires a verified base-model template.|	AdaptML сохраняет адаптеры в собственном формате. Объединённый GGUF включает все обученные модули; нужен проверенный шаблон базовой модели.
Loading training model|	Загружаем модель для обучения
Adapter saved|	Адаптер сохранён
`);

uiWords(`
Checking adapter compatibility|	Сверяем адаптер с движком приложения
`);

uiWords(`
Research workspace|	Исследование
Experiment settings|	Параметры исследования
Next run|	Следующий запуск
Settings apply when you run the model again.|	Настройки применятся при следующем запуске модели.
Selected token|	Выбранный токен
Advanced generation|	Дополнительные параметры
Parameters|	Параметры
`);

uiWords(`
Model analysis|	Анализ модели
Step controls|	Пошаговое выполнение
`);

uiWords(`
Select a recorded run and token, then capture attention for the selected layer.|	Выберите записанный запуск и токен, затем получите веса внимания выбранного слоя.
`);

uiWords(`
Run a model first|	Сначала запустите модель
Select a recorded token|	Выберите записанный токен
`);

uiWords(`
Attention shows how the selected token weights earlier tokens. It is not a full explanation of the answer.|	Внимание показывает веса связей с токенами контекста, а не полное объяснение ответа.
Activations show the selected token’s internal representation across model layers.|	Активации показывают внутреннее представление выбранного токена по слоям модели.
`);

uiWords(`
Steering|	Сила воздействия
Logit Lens|	Прогноз по слоям
`);
// Late dictionary entries must also bind initial HTML labels and tooltips.
const uiBoundText = new Set(
  [...uiBindings].filter((b) => !b.attr).map((b) => b.node),
);
const uiLateWalker = document.createTreeWalker(
  document.body,
  NodeFilter.SHOW_TEXT,
);
while ((uiNode = uiLateWalker.nextNode())) {
  if (
    uiBoundText.has(uiNode) ||
    uiNode.parentElement?.closest("script,style,svg,pre,textarea,code")
  )
    continue;
  const text = uiNode.nodeValue.trim();
  if (uiDictionary.has(text)) {
    uiBindings.add({ node: uiNode, source: text });
    uiNode.nodeValue = uiT(text);
  }
}
for (const el of document.querySelectorAll(
  "[title],[placeholder],[aria-label]",
))
  for (const attr of ["title", "placeholder", "aria-label"]) {
    const text = el.getAttribute(attr);
    if (
      text &&
      uiDictionary.has(text) &&
      ![...uiBindings].some((b) => b.node === el && b.attr === attr)
    )
      uiAttr(el, attr, text);
  }
