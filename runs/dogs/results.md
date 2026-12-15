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

![Обучение на CIFAR-10](../cifar10/learning_curves.svg)

![Сравнение кривых на Stanford Dogs](learning_curves.svg)

Для каждого запуска доступны попородные метрики и матрица ошибок. В CSV приведены абсолютные количества, на рисунке — проценты внутри истинного класса.

- Дообучение + Adam. [Метрики по породам](transfer_adam/per_class.csv), [матрица](transfer_adam/confusion.png), [матрица CSV](transfer_adam/confusion.csv).
- Дообучение + AdaSmoothDelta. [Метрики по породам](transfer_adasmoothdelta/per_class.csv), [матрица](transfer_adasmoothdelta/confusion.png), [матрица CSV](transfer_adasmoothdelta/confusion.csv).
- С нуля + Adam. [Метрики по породам](scratch_adam/per_class.csv), [матрица](scratch_adam/confusion.png), [матрица CSV](scratch_adam/confusion.csv).

## Выводы

- При переходе от случайной инициализации к предобучению с Adam macro Recall изменился на **+15.92 п.п.**, а macro Precision — на **+9.51 п.п.**
- При одинаковых начальных весах разница AdaSmoothDelta относительно Adam составила **-10.76 п.п.** по macro Recall и **-10.15 п.п.** по macro Precision.
- Максимальный macro Recall в этой серии у запуска «Дообучение + Adam», максимальный macro Precision у запуска «Дообучение + Adam».
- Модель с нуля предсказала только 104 из 120 пород хотя бы один раз. Нулевая полнота по остальным породам снизила среднее по классам.
- Сравнение относится к одному разбиению, одному seed, выбранной сетке LR и фиксированному числу эпох. Вход 64×64 ограничивает детализацию мелких признаков пород. CIFAR-10 передаёт общие визуальные признаки, а классы пород изучаются отдельно на Stanford Dogs.
