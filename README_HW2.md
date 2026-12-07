# ДЗ 2. Сжатие MobileNetV2 для CIFAR-10

Продолжение ДЗ 1: классификация десяти классов CIFAR-10, MobileNetV2 1.0,
вход RGB 96×96. Реализованы постепенное структурное удаление каналов и
статическая INT8-квантизация. Отдельная модель-учитель не используется.

Полный контрольный эксперимент выполнен на Linux CPU. Его среда, реальные
числа, история обучения и сырые замеры находятся в `results/hw2_linux_control/`.
Эти результаты нельзя подписывать как замеры M1 или ESP32-S3.

Целевая платформа из ДЗ 1 сохраняется: ESP32-S3, 4 МиБ Flash, 512 КиБ SRAM,
8 МиБ PSRAM, один поток inference. Для запуска используется ESP-EMU 1.4.0:
в Wokwi контрольный тест не прошёл, а в ESP-EMU та же прошивка прошла проверку.
Браузерный запуск на Mac M1/16 ГБ завершён пользователем. CPU-эксперимент
на Linux и время эмулятора описываются отдельно.

## Запуск на Mac M1, 16 ГБ

Запускайте команды из корня проекта в Терминале. Нужен **native ARM64 Python
3.11**, без Rosetta. Если уже установлен Miniconda/Anaconda, можно создать
отдельное окружение:

```bash
conda create -n mobilenet-hw2 python=3.11 -y
conda activate mobilenet-hw2
python -m pip install -r requirements-hw2.txt
python -c "import platform, torch; print(platform.machine()); print(torch.backends.mps.is_available())"
```

Ожидаются `arm64` и `True`. Альтернатива при установленном ARM64 Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-hw2.txt
```

Сначала проверка реализации, затем полный запуск:

```bash
python -m pytest -q tests
python -u -m hw2.run --device mps
```

Первый запуск скачивает CIFAR-10 и ImageNet-веса. Обучение идёт через MPS;
экспорт, калибровка и все сравниваемые CPU-измерения используют CPU. В конце
появятся `results/hw2_m1/comparison.csv` и `artifacts/hw2_m1/`.
Время полного запуска на M1 заранее не измерялось.

Чтобы продолжить с завершённых стадий:

```bash
python -u -m hw2.run --device mps --resume
```

`--resume` пропускает сохранённые стадии целиком. Это не точное восстановление
середины эпохи: состояние AdamW, scheduler и генераторов не сохраняется.
Для полного нового эксперимента задайте другие `--results` и `--artifacts`.
Если DataLoader в конкретной среде не запускает процессы, сделайте копию JSON
с `workers: 0` и используйте её в новом каталоге результатов.

### Быстро повторить CPU-замеры готовых моделей на M1

В архив включены финальные веса и ONNX-модели контрольного эксперимента.
Обучать их повторно для CPU-бенчмарка не нужно:

```bash
python -m hw2.benchmark --source-results results/hw2_linux_control --results results/hw2_m1_cpu
```

Команда проверяет SHA-256 моделей, сохраняет новые CPU latency и RSS в
отдельный каталог. Значения accuracy берёт из уже выполненной оценки тех же
файлов на 10 000 test-изображений; это явно отмечается в метаданных.
Закройте ресурсоёмкие программы и не запускайте обучение одновременно с
бенчмарком. Скорость этих файлов на M1 тоже не является скоростью ESP32.

## Что делает алгоритм

1. Загружает `torchvision.models.mobilenet_v2` с весами
   `MobileNet_V2_Weights.IMAGENET1K_V2`; заменяет Linear 1280×1000 на 1280×10.
2. Фиксирует стратифицированное разбиение 45 000 train / 5 000 validation и
   отдельные 10 000 test. Сохраняет индексы и SHA-256 в `split.json`.
3. Обучает новую голову одну эпоху, затем всю модель три эпохи. Лучший checkpoint
   выбирается только по validation accuracy. В warm-up backbone и его BatchNorm
   заморожены. AdamW, batch 64, weight decay 0.0001, CosineAnnealingLR.
4. Последовательно удаляет примерно 10%, 20%, 25% **исходной внутренней ширины**
   блоков с expansion factor 6. Целевая ширина округляется до ближайшего числа,
   кратного 8. Значимость канала — L1-норма его весов в project-свёртке.
5. Одновременно сокращает выход expansion Conv/BN, depthwise Conv/BN и вход
   project Conv. Внешние каналы блоков и skip-связи сохраняются. Создаются
   меньшие плотные слои; обнуление весов маской не используется.
6. После каждого шага выполняет одну эпоху восстановления качества. Learning
   rate: warm-up 0.001, baseline 0.0001, recovery 0.00005. Точные значения в JSON.
7. Экспортирует baseline и итоговую pruned-модель в FP32 ONNX, складывает BN в
   свёртки и проверяет совпадение logits/классов PyTorch и ONNX Runtime.
8. Применяет статическую симметричную S8S8 QDQ-квантизацию. Активации per-tensor.
   Схему весов выбирает на baseline validation: MinMax per-tensor, затем MinMax
   per-channel; резервный вариант Percentile 99.99 per-channel. Останавливается
   при выполнении порога относительной потери 5%. Одни выбранные настройки
   применяются и к baseline, и к pruned, чтобы сравнение оставалось сопоставимым.
   Калибровка: 1000 изображений только из train, по 100 каждого класса. Диапазоны
   и histogram обновляются по одному batch, без хранения всех активаций сразу.
9. После фиксации вариантов оценивает четыре модели на полном test. Test не
   используется для обучения, ранжирования каналов или выбора калибровки.

Все модели основного CPU-сравнения сохраняют ReLU6. Это pruning и post-training quantization (PTQ),
а не knowledge distillation и не QAT. Полученная сеть сохраняет семейство
MobileNetV2, но внутренние ширины блоков меняются.

## Метрики и условия сравнения

| Что измеряем | Для чего |
| --- | --- |
| Accuracy на 10 000 test-изображений | Основная метрика классификации |
| Macro-F1, confusion matrix, recall классов | Проверка, не пострадал ли отдельный класс |
| Относительная потеря accuracy | Проверка порога из ДЗ 1: не более 5% |
| p50 и p95 latency | Типичная задержка и медленные вызовы |
| Средняя пропускная способность | Число изображений в секунду при batch 1 |
| Реальный размер ONNX в байтах | Фактическое хранение графа, весов и калибровки |
| Peak RSS и прирост относительно процесса до загрузки | Память процесса на компьютере |
| Параметры и MAC | Изменение архитектуры, независимо от CPU-бэкенда |

MAC — одно умножение с накоплением. Счётчик учитывает Conv2d и Linear при входе
1×3×96×96. BN, bias, активации, residual add, pooling и предобработка в него
не входят. MAC не являются измеренной задержкой.

Все четыре варианта запускаются через **один ONNX Runtime CPUExecutionProvider**:
batch 1, один intra-op поток, один inter-op поток, sequential execution, одинаковые
оптимизации графа. На каждый вариант: 3 отдельных процесса, в каждом 50 прогревов
и 300 измерений; порядок вариантов перемешивается между раундами. Входы — один
фиксированный набор из 16 calibration-изображений. p50/p95 рассчитаны по всем
900 вызовам, RSS — медиана пиков трёх процессов. В latency не входят чтение файлов,
resize, нормализация и печать. RSS относится ко всему процессу ORT с библиотеками,
аллокациями и рабочими буферами, а не только к тензорам модели.

CPU-квантизация действительно охватывает все 52 Conv. Проверка QDQ-весов
не доказывает, что каждый оператор выполняется INT8-ядром: выбор ядер зависит от
ORT и CPU. Выигрыш по latency устанавливается измерением.
Качество контролируется одним seed=42. Разброс качества между seed не исследован;
повторение на MPS не обязано дать побитно одинаковые веса.
Лёгкий промежуточный процесс перед каждым worker исключает завышение peak RSS,
которое в Linux может наследоваться от большого процесса PyTorch до `exec`.

Для воспроизведения контрольного запуска на Linux сначала установите CPU-wheels:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-hw2.txt
python -u -m hw2.run --config configs/hw2_linux_control.json --device cpu --results results/reproduction --artifacts artifacts/reproduction
```

## ESP32-S3 и ESP-EMU

`ONNX Runtime INT8` и `ESP-DL INT8` — разные артефакты и правила квантования.
Нельзя просто переименовать ONNX в `.espdl` или перенести его accuracy в ESP-DL.
Для S3 используется отдельная последовательность: замена ReLU6 на ReLU,
одна эпоха восстановления качества, выравнивание диапазонов весов соседних
слоёв (equalization), затем W8A8 с TQT — 100 шагов на каждый блок. TQT использует
те же 1000 calibration-изображений; метки test для настройки не используются.
Изменение активаций без дообучения сильно портит качество, поэтому этот этап
нельзя пропускать. CPU-модели из основной таблицы сохраняют ReLU6.

В архиве уже есть готовые `.espdl` и прошивка. Для повторения на собственных
MPS-checkpoints после полного запуска на Mac:

```bash
python -m pip install -r requirements-espdl.txt
python -u -m hw2.adapt_espdl --checkpoint artifacts/hw2_m1/pruned_25.pt --output artifacts/espdl_m1/pruned_relu.pt --log results/hw2_m1/espdl_adaptation_pruned.json --config configs/hw2_full.json --data-dir data --results results/hw2_m1 --device mps --threads 4
python -u -m hw2.export_espdl --checkpoint artifacts/espdl_m1/pruned_relu.pt --output artifacts/espdl_m1/pruned_s3_int8.espdl --config configs/hw2_full.json --data-dir data --results results/hw2_m1 --equalization --tqt-steps 100
```

Для baseline используйте `baseline_fp32.pt` вместо `pruned_25.pt` и отдельные
имена выходов. В контрольном Linux-запуске у адаптации baseline было 1 CPU thread,
у pruned — 4; это обучение, а не сопоставляемые latency-замеры. TQT: CPU, 4 потока,
learning rate 0.00001, block size 4, обучаемые масштабы. Equalization: 4 итерации,
value threshold 0.1, opt level 2. Итоговое качество ESP-PPQ измерено отдельно.

CIFAR-10 должен уже быть скачан в `data/`. Встроенный контрольный образец позволяет
вызвать `dl::Model::test()` в прошивке. Это проверяет совпадение бэкендов на одном
входе, а не качество на всём test.

Сборка прошивки проверена на ESP-IDF 5.5.2 и ESP-DL 3.3.15. Полный образ Flash
лежит в `firmware/prebuilt/merged-binary.bin`. Его можно заново собрать из готовых
бинарных файлов, без ESP-IDF, командой:

```bash
python scripts/merge_firmware.py
```

Для запуска откройте https://espressif.github.io/esp-emulator/, выберите Chip
ESP32-S3, загрузите этот merged-binary.bin в Firmware и нажмите Run. Дополнительные
программы для браузерного запуска не нужны. В образе Flash 4 МиБ, PSRAM 8 МиБ,
CPU 240 МГц, один поток inference. До переобучения можно проверить готовую прошивку.

Полный журнал пользователя завершился `HW2_DONE`: контрольный тест пройден,
получен класс horse, выполнено 30 замеров после 5 прогревов. p50 33,362 мс,
p95 33,368 мс — по виртуальному esp_timer. Профиль памяти модели: внутренняя
RAM 26,46 КБ, PSRAM 310,48 КБ, Flash 1864,61 КБ по отчёту ESP-DL. Это профиль
модели, а не всего приложения. После серии свободно 309191 байт внутренней
RAM и 8067880 байт PSRAM.

Сохранённый фрагмент UART-журнала, CSV всех 30 измерений и JSON с условиями
находятся в `results/hw2_espemu_m1/`. Проверка журнала и пересчёт nearest-rank
процентилей:

```bash
python scripts/parse_device_log.py
```

Это один calibration-вход CIFAR-10, повторённый 30 раз. Accuracy 88,86% измерена
отдельно через ESP-PPQ на 10000 test-изображений. Физическая плата не проверялась;
33,362 мс нельзя выдавать за её задержку или сравнивать напрямую с CPU-таблицей.
Предел 2 секунды выполняется по часам этого эмулятора; аппаратный результат
остаётся непроверенным.

Изначально выбранный Wokwi загрузил модель и выделил память, но контрольный
тест дал -128 вместо ожидаемого -37. Причина расхождения не локализована.
Для воспроизведения этого наблюдения сохранены `diagram.json`, `wokwi.toml`
и исходные бинарные файлы. Успешный запуск выполнен в ESP-EMU без изменения
кода модели или приложения.

FP32-параметры исходной модели занимают 8946728 байт и превышают Flash 4 МиБ.
Сжатое приложение с моделью занимает 3241712 байт и помещается в раздел
4128768 байт; свободно 887056 байт. Загрузчик и таблица разделов также помещаются
в общую Flash 4194304 байта. merged-binary.bin имеет размер 4 МиБ, потому что
включает заполнение свободных адресов FF; это не размер самой модели.
INT8 без pruning тоже может удовлетворять Flash-ограничению. Это отдельный
результат сравнения, а не доказательство обязательности pruning для любого INT8.

## Файлы для сдачи

- `report_hw2.pdf`, `report_hw2.docx`, `report_hw2.md`: отчёт с фактическими числами.
- `hw2/`: реализация, CLI и подробные комментарии алгоритма.
- `configs/`: параметры полного Mac-запуска и контрольного Linux-запуска.
- `tests/test_pruning.py`: эквивалентность физического удаления каналов маскированному
  эталону, проверка подсчётов и сохранения/загрузки модели с ReLU6/ReLU.
- `results/hw2_linux_control/`: сравнение CSV/JSON, per-class метрики, сырые задержки,
  среда, история обучения, индексы данных и гиперпараметры.
- `artifacts/hw2_linux_control/`: baseline/final checkpoints и финальные ONNX.
- `firmware/`: исходники и готовая прошивка; успешный запуск в ESP-EMU.
- `results/hw2_espemu_m1/`: журнал пользователя и измерения в браузерном эмуляторе.

`.gitignore` исключает датасет, окружение и крупные артефакты. Сохраните локально
веса из архива, а в репозиторий добавьте исходники, отчёт и `results/`:

```bash
git add README_HW2.md requirements-hw2.txt requirements-espdl.txt requirements-report.txt .gitignore hw2 configs tests scripts firmware licenses report_hw2.md report_hw2.pdf results
git commit -m "Implement HW2 pruning and INT8 experiments"
git push origin main
git rev-parse HEAD
```

Ссылка на коммит имеет вид `https://github.com/avkhoroshilov/mobilenetv2-cifar10-esp32s3/commit/<полный_SHA>`.
ДЗ 1 и его `report.pdf` сохраняются. Форму сдачи нужно заполнить отдельно.

## Источники

- [MobileNetV2, исходная статья](https://arxiv.org/abs/1801.04381).
- [Torchvision MobileNetV2](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.mobilenet_v2.html).
- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).
- [Структурный pruning фильтров](https://arxiv.org/abs/1608.08710).
- [Выравнивание весов, Nagel et al.](https://arxiv.org/abs/1906.04721).
- [Квантизация ONNX Runtime](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
- [MPS в PyTorch](https://docs.pytorch.org/docs/stable/notes/mps.html).
- [Формат и устройство ESP-DL](https://docs.espressif.com/projects/esp-dl/en/latest/introduction/readme.html).
- [Загрузка, тестирование и память ESP-DL](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_load_test_profile_model.html).
- [Симуляция ESP32 в Wokwi](https://docs.wokwi.com/guides/esp32).
- [ESP-IDF в Wokwi](https://docs.wokwi.com/vscode/esp-idf).

- [Espressif ESP-EMU 1.4.0](https://github.com/espressif/esp-emulator/releases/tag/v1.4.0).
