# Лабораторная работа №2 — классификация HowTo100M Pets по видео и аудио

## Вариант №7

Задача: классификация категорий HowTo100M по кросс-модальности **видео + аудио**. В работе использована категория `Pets and Animals` и 6 подкатегорий: `Dogs`, `Cats`, `Small and Furry`, `Fish`, `Horses`, `Birds`.

## Ход работы

1. Из метаданных HowTo100M отобраны ролики категории `Pets and Animals`.
2. Через `yt-dlp` выполнена проверка доступности YouTube-видео; приватные и удаленные ролики пропущены.
3. Для каждого доступного видео скачаны первые 30 секунд в качестве до 360p.
4. Из видео извлечены 12 кадров и преобразованы в CLIP-эмбеддинги `openai/clip-vit-base-patch32`.
5. Из аудио извлечены log-mel статистики: mean и std по 64 mel-фильтрам, всего 128 признаков.
6. Обучены три модели: `video_only`, `audio_only`, `video_audio`; итоговый результат берется по fusion-модели.

## Теория

HowTo100M — крупный датасет обучающих видео с YouTube. В исходной работе датасет содержит около 1.2 млн видео и 136 млн клипов с ASR-субтитрами. Для варианта 7 текстовая модальность не используется: видеоряд описывается эмбеддингами кадров, а звуковая дорожка — спектральными log-mel признаками.

CLIP используется как замороженный визуальный энкодер: каждый кадр превращается в 512-мерный вектор. Последовательность кадров обрабатывается TransformerEncoder, чтобы учесть временной контекст. Аудио ветка — MLP по агрегированным log-mel признакам. Для fusion-классификатора видео- и аудио-представления объединяются конкатенацией.

## Структура проекта

```text
ai2/
├── configs/config.yaml
├── data/manifest.csv
├── data/features.npz
├── scripts/prepare_dataset.py
├── scripts/extract_features.py
├── scripts/train_and_evaluate.py
├── src/
├── tests/
└── outputs/
```

## Разбиение данных

Всего использовано видео: **1002**.

| Split | Количество |
|---|---:|
| Train | 702 |
| Val | 150 |
| Test | 150 |

| Класс | Количество |
|---|---:|
| Dogs | 167 |
| Cats | 167 |
| Small and Furry | 167 |
| Fish | 167 |
| Horses | 167 |
| Birds | 167 |

## Результаты

### Тестовые метрики fusion-модели

| Метрика | Значение |
|---|---:|
| Accuracy | 74.67% |
| Macro F1 | 74.19% |
| Weighted F1 | 74.19% |
| Precision Macro | 74.45% |
| Recall Macro | 74.67% |
| Top-3 Accuracy | 94.00% |

Лучшая эпоха для fusion-модели: **9**, лучший validation Macro F1: **79.15%**.

### Сравнение модальностей

| Модель | Accuracy | Macro F1 | Top-3 Accuracy |
|---|---:|---:|---:|
| Только видео | 74.00% | 73.22% | 92.67% |
| Только аудио | 30.00% | 29.05% | 65.33% |
| Видео + аудио | 74.67% | 74.19% | 94.00% |

### Графики

![Training History](outputs/training_history.png)

![Confusion Matrix](outputs/confusion_matrix.png)

![Per-class Accuracy](outputs/per_class_accuracy.png)

![Modality Comparison](outputs/modality_comparison.png)

## Воспроизведение

```bash
pip install -r requirements.txt
python scripts/prepare_dataset.py --target-per-class 167
python scripts/extract_features.py
python scripts/train_and_evaluate.py --mode all
```

Для быстрой проверки пайплайна можно использовать `--target-per-class 3` и уменьшить число эпох в `configs/config.yaml`.

## Выводы

Fusion-подход `video + audio` показал Accuracy **74.67%** и Macro F1 **74.19%**. Сравнение ablation-моделей показывает, какая модальность дала больший вклад на выбранном подмножестве: это видно на графике `modality_comparison.png`. Основное ограничение эксперимента — доступность старых YouTube-видео: часть роликов HowTo100M стала приватной или удаленной, поэтому датасет собирался через автоматический availability-scan.

## Использованные источники

1. HowTo100M official page — https://www.di.ens.fr/willow/research/howto100m/
2. Miech A. et al. HowTo100M: Learning a Text-Video Embedding by Watching Hundred Million Narrated Video Clips — https://arxiv.org/abs/1906.03327
3. Radford A. et al. Learning Transferable Visual Models From Natural Language Supervision, 2021.
4. Vaswani A. et al. Attention Is All You Need, 2017.
5. Образец оформления README — https://github.com/Boomrock/TransformVisionTorch/tree/Lab2
