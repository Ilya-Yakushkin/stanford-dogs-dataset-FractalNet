# FractalNet для классификации пород собак

Лабораторная работа № 1, вариант 5. Модель классифицирует цветное изображение по одной из 120 пород Stanford Dogs. Сравниваются дообучение после CIFAR-10 с Adam и AdaSmoothDelta и обучение той же сети с нуля с Adam.

## Данные и обработка

Stanford Dogs берётся из `../archive/images/Images` или из каталога, указанного через `--archive`. Папка изображения задаёт породу. Кадр декодируется целиком. SHA-256 RGB-пикселей с учётом EXIF выявляет одинаковые изображения. Из группы дублей с одной меткой остаётся один кадр. Если метки различаются, группа исключается. Разбиение 70/15/15 стратифицировано по породам и сохранено в `runs/dogs_splits.json`. [Stanford Dogs на Kaggle](https://www.kaggle.com/datasets/jessicali9530/stanford-dogs-dataset/data).

Для Stanford Dogs кадр масштабируется с сохранением пропорций и дополняется серым цветом до 64×64. Обучающие кадры случайно отражаются по горизонтали и меняют яркость в диапазоне от 0,9 до 1,1. Для val и test используется детерминированная обработка. Все три запуска используют одинаковые поканальные средние и стандартные отклонения, рассчитанные на обучающей части CIFAR-10. Предобучение использует RGB 32×32, случайные отражения и сдвиги до четырёх пикселей с отражающим дополнением. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).

## FractalNet и оптимизаторы

В сети пять фрактальных блоков шириной 32, 48, 64, 96 и 128 каналов. В каждом три колонки с путями длиной 1, 2 и 4 свёртки. Блок рекурсивно соединяет короткое и глубокое преобразования усреднением. Локальный drop-path действует в отдельных местах соединения. Глобальный drop-path выбирает одну колонку во всех блоках батча. После каждого блока применяется max pooling, после последнего — глобальное среднее. Предобучение формирует 10 логитов, эксперименты с породами — 120. При переносе свёртки и BatchNorm загружаются из CIFAR-10, новая голова инициализируется по фиксированному seed. Все слои участвуют в дообучении. [Статья FractalNet](https://arxiv.org/abs/1605.07648).

- **Adam** из PyTorch использует оценки первого и второго моментов градиента. Параметры `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0`. [Документация Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html).
- **AdaSmoothDelta** реализован в `optimizers.py` по разделу 5.7 работы Jun Lu. Отношение абсолютного смещения к сумме абсолютных шагов регулирует сглаживание квадратов градиента и обновлений. Используются `fast=0.5`, `slow=0.99`, `eps=1e-6`. Для вычислимого первого шага реализация берёт RMS предыдущих обновлений и добавляет `eps` под оба корня. [Источник алгоритма](https://arxiv.org/abs/2205.00832v2).

## Установка и запуск

Из этой папки в PowerShell. Пример установки для Python 3.12 и RTX 5060 Ti. Нужен драйвер NVIDIA с поддержкой CUDA 12.8 или новее. [Сборки PyTorch для Windows](https://pytorch.org/get-started/previous-versions/).

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r requirements.txt
& $python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name()); print(torch.ones(1, device="cuda"))'
```

Для повторения в отдельном каталоге результатов нужен бинарный архив CIFAR-10. Скрипт проверяет его официальный MD5. В поставленной папке архив уже есть.

```powershell
New-Item -ItemType Directory -Force data
curl.exe -fL -o data/cifar-10-binary.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
```

```powershell
& $python train.py prepare --archive ../archive --splits runs/local/dogs_splits.json
& $python train.py pretrain --output runs/local/cifar10
& $python train.py dogs --archive ../archive --splits runs/local/dogs_splits.json --pretrained runs/local/cifar10/best.pt --output runs/local/dogs
& $python report.py --cifar runs/local/cifar10 --dogs runs/local/dogs --splits runs/local/dogs_splits.json
```

Чекпоинты `best.pt` и данные исключены из Git через `.gitignore`. Локальные веса в `runs/cifar10` и `runs/dogs` открываются через `torch.load(..., weights_only=True)`. После клонирования репозитория их можно восстановить командами обучения.

Коллаж из тестовых фотографий строится по сохранённому чекпоинту. В верхнем ряду показываются до пяти верных предсказаний, в нижнем — до пяти ошибок. Над каждым снимком указаны истинная и предсказанная породы. Этот запуск использует исходные фотографии и разбиение из эксперимента.

```powershell
& $python train.py examples --archive ../archive --splits runs/local/dogs_splits.json --checkpoint runs/local/dogs/transfer_adam/best.pt
```

Файл `examples.png` сохраняется рядом с чекпоинтом. Чтобы изменить путь, передайте `--output`, а для запуска на GPU добавьте `--device cuda`. Параметр `--count` задаёт число снимков в каждом ряду.

## Оценка

Лучшая эпоха определяется по accuracy на валидации. При равенстве берётся более ранняя эпоха. На тесте оцениваются только выбранные таким образом чекпоинты после окончания обучения всех трёх моделей. Для класса \(c\) Precision = TP / (TP + FP), Recall = TP / (TP + FN). Нулевой знаменатель даёт ноль. Macro Precision и Macro Recall — среднее этих величин по всем 120 породам с равным весом. Accuracy — доля верных предсказаний среди всех тестовых изображений.

<!-- results:start -->

## Параметры выполненных запусков

- Среда — Windows-11-10.0.26300-SP0, Python 3.15.2, PyTorch 2.15.0+cu132, NVIDIA GeForce RTX 5060 Ti, BF16 AMP.
- Stanford Dogs — 20580 исходных файлов, 0 нечитаемых, 89 групп дублей. После проверки train — 14318, val — 3068, test — 3068.
- CIFAR-10 — вход 32×32, батч 128, 48 эпох, Adam с начальным LR 0.001, CosineAnnealingLR. Лучшая эпоха 45, accuracy на официальном тесте 79.31%.
- Stanford Dogs — вход 64×64, батч 128, 48 эпох, CrossEntropyLoss, CosineAnnealingLR, seed 42, 1,834,168 параметров.
- Подбор LR — 2 эпох на кандидата. Пилотные запуски используют постоянный LR. Кандидат выбран по максимальной accuracy на val. Оба запуска Adam используют одинаковый начальный LR.

## Итог на отложенной выборке Stanford Dogs

| Запуск | Начальный LR | Лучшая эпоха | Val accuracy | Test accuracy | Precision macro | Recall macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Дообучение + Adam | 0.001 | 45 | 26.08% | 25.59% | 24.93% | 24.99% |
| Дообучение + AdaSmoothDelta | 0.5 | 39 | 14.18% | 14.77% | 14.78% | 14.23% |
| С нуля + Adam | 0.001 | 46 | 8.28% | 9.45% | 15.42% | 9.07% |

![Обучение на CIFAR-10](runs/cifar10/learning_curves.svg)

![Сравнение кривых на Stanford Dogs](runs/dogs/learning_curves.svg)

Для каждого запуска доступны попородные метрики и матрица ошибок. В CSV приведены абсолютные количества, на рисунке — проценты внутри истинного класса.

- Дообучение + Adam. [Метрики по породам](runs/dogs/transfer_adam/per_class.csv), [матрица](runs/dogs/transfer_adam/confusion.png), [матрица CSV](runs/dogs/transfer_adam/confusion.csv).
- Дообучение + AdaSmoothDelta. [Метрики по породам](runs/dogs/transfer_adasmoothdelta/per_class.csv), [матрица](runs/dogs/transfer_adasmoothdelta/confusion.png), [матрица CSV](runs/dogs/transfer_adasmoothdelta/confusion.csv).
- С нуля + Adam. [Метрики по породам](runs/dogs/scratch_adam/per_class.csv), [матрица](runs/dogs/scratch_adam/confusion.png), [матрица CSV](runs/dogs/scratch_adam/confusion.csv).

## Выводы

- При переходе от случайной инициализации к предобучению с Adam macro Recall изменился на **+15.92 п.п.**, а macro Precision — на **+9.51 п.п.**
- При одинаковых начальных весах разница AdaSmoothDelta относительно Adam составила **-10.76 п.п.** по macro Recall и **-10.15 п.п.** по macro Precision.
- Максимальный macro Recall в этой серии у запуска «Дообучение + Adam», максимальный macro Precision у запуска «Дообучение + Adam».
- Модель с нуля предсказала только 104 из 120 пород хотя бы один раз. Нулевая полнота по остальным породам снизила среднее по классам.
- Сравнение относится к одному разбиению, одному seed, выбранной сетке LR и фиксированному числу эпох. Вход 64×64 ограничивает детализацию мелких признаков пород. CIFAR-10 передаёт общие визуальные признаки, а классы пород изучаются отдельно на Stanford Dogs.

<!-- results:end -->
