from __future__ import annotations

import json
from pathlib import Path


EXPECTED_ARTIFACTS = [
    "results.json",
    "classification_report.txt",
    "training_history.png",
    "confusion_matrix.png",
    "per_class_accuracy.png",
    "modality_comparison.png",
]


def validate_expected_artifacts(output_dir: Path) -> list[str]:
    output_dir = Path(output_dir)
    return [name for name in EXPECTED_ARTIFACTS if not (output_dir / name).exists()]


def load_results(output_dir: Path) -> dict:
    return json.loads((Path(output_dir) / "results.json").read_text(encoding="utf-8"))


def write_readme(project_root: Path, source_url: str, paper_url: str, sample_url: str) -> None:
    project_root = Path(project_root)
    results = load_results(project_root / "outputs")
    metrics = results["modes"]["video_audio"]["test_metrics"]
    counts = results["dataset"]["class_counts"]
    split_counts = results["dataset"]["split_counts"]
    num_samples = int(results["dataset"].get("num_samples", sum(counts.values())))
    best = results["modes"]["video_audio"]
    target_per_class = int(results.get("config", {}).get("data", {}).get("target_per_class", 40))
    mode_rows = []
    for mode, title in [
        ("video_only", "Только видео"),
        ("audio_only", "Только аудио"),
        ("video_audio", "Видео + аудио"),
    ]:
        mode_metrics = results["modes"][mode]["test_metrics"]
        mode_rows.append(
            f"| {title} | {mode_metrics['accuracy']:.2%} | "
            f"{mode_metrics['f1_macro']:.2%} | {mode_metrics['top_3_accuracy']:.2%} |"
        )

    lines = [
        "# Лабораторная работа №2 — классификация HowTo100M Pets по видео и аудио",
        "",
        "## Вариант №7",
        "",
        "Задача: классификация категорий HowTo100M по кросс-модальности **видео + аудио**. "
        "В работе использована категория `Pets and Animals` и 6 подкатегорий: "
        "`Dogs`, `Cats`, `Small and Furry`, `Fish`, `Horses`, `Birds`.",
        "",
        "## Ход работы",
        "",
        "1. Из метаданных HowTo100M отобраны ролики категории `Pets and Animals`.",
        "2. Через `yt-dlp` выполнена проверка доступности YouTube-видео; приватные и удаленные ролики пропущены.",
        "3. Для каждого доступного видео скачаны первые 30 секунд в качестве до 360p.",
        "4. Из видео извлечены 12 кадров и преобразованы в CLIP-эмбеддинги `openai/clip-vit-base-patch32`.",
        "5. Из аудио извлечены log-mel статистики: mean и std по 64 mel-фильтрам, всего 128 признаков.",
        "6. Обучены три модели: `video_only`, `audio_only`, `video_audio`; итоговый результат берется по fusion-модели.",
        "",
        "## Теория",
        "",
        "HowTo100M — крупный датасет обучающих видео с YouTube. В исходной работе датасет содержит "
        "около 1.2 млн видео и 136 млн клипов с ASR-субтитрами. Для варианта 7 текстовая модальность "
        "не используется: видеоряд описывается эмбеддингами кадров, а звуковая дорожка — спектральными "
        "log-mel признаками.",
        "",
        "CLIP используется как замороженный визуальный энкодер: каждый кадр превращается в 512-мерный "
        "вектор. Последовательность кадров обрабатывается TransformerEncoder, чтобы учесть временной "
        "контекст. Аудио ветка — MLP по агрегированным log-mel признакам. Для fusion-классификатора "
        "видео- и аудио-представления объединяются конкатенацией.",
        "",
        "## Структура проекта",
        "",
        "```text",
        "ai2/",
        "├── configs/config.yaml",
        "├── data/manifest.csv",
        "├── data/features.npz",
        "├── scripts/prepare_dataset.py",
        "├── scripts/extract_features.py",
        "├── scripts/train_and_evaluate.py",
        "├── src/",
        "├── tests/",
        "└── outputs/",
        "```",
        "",
        "## Разбиение данных",
        "",
        f"Всего использовано видео: **{num_samples}**.",
        "",
        "| Split | Количество |",
        "|---|---:|",
        f"| Train | {split_counts.get('train', 0)} |",
        f"| Val | {split_counts.get('val', 0)} |",
        f"| Test | {split_counts.get('test', 0)} |",
        "",
        "| Класс | Количество |",
        "|---|---:|",
    ]
    lines.extend([f"| {name} | {count} |" for name, count in counts.items()])
    lines.extend(
        [
            "",
            "## Результаты",
            "",
            "### Тестовые метрики fusion-модели",
            "",
            "| Метрика | Значение |",
            "|---|---:|",
            f"| Accuracy | {metrics['accuracy']:.2%} |",
            f"| Macro F1 | {metrics['f1_macro']:.2%} |",
            f"| Weighted F1 | {metrics['f1_weighted']:.2%} |",
            f"| Precision Macro | {metrics['precision_macro']:.2%} |",
            f"| Recall Macro | {metrics['recall_macro']:.2%} |",
            f"| Top-3 Accuracy | {metrics['top_3_accuracy']:.2%} |",
            "",
            f"Лучшая эпоха для fusion-модели: **{best['best_epoch']}**, "
            f"лучший validation Macro F1: **{best['best_val_f1_macro']:.2%}**.",
            "",
            "### Сравнение модальностей",
            "",
            "| Модель | Accuracy | Macro F1 | Top-3 Accuracy |",
            "|---|---:|---:|---:|",
            *mode_rows,
            "",
            "### Графики",
            "",
            "![Training History](outputs/training_history.png)",
            "",
            "![Confusion Matrix](outputs/confusion_matrix.png)",
            "",
            "![Per-class Accuracy](outputs/per_class_accuracy.png)",
            "",
            "![Modality Comparison](outputs/modality_comparison.png)",
            "",
            "## Воспроизведение",
            "",
            "```bash",
            "pip install -r requirements.txt",
            f"python scripts/prepare_dataset.py --target-per-class {target_per_class}",
            "python scripts/extract_features.py",
            "python scripts/train_and_evaluate.py --mode all",
            "```",
            "",
            "Для быстрой проверки пайплайна можно использовать `--target-per-class 3` и уменьшить число эпох в `configs/config.yaml`.",
            "",
            "## Выводы",
            "",
            f"Fusion-подход `video + audio` показал Accuracy **{metrics['accuracy']:.2%}** и "
            f"Macro F1 **{metrics['f1_macro']:.2%}**. Сравнение ablation-моделей показывает, "
            "какая модальность дала больший вклад на выбранном подмножестве: это видно на графике "
            "`modality_comparison.png`. Основное ограничение эксперимента — доступность старых YouTube-видео: "
            "часть роликов HowTo100M стала приватной или удаленной, поэтому датасет собирался через автоматический "
            "availability-scan.",
            "",
            "## Использованные источники",
            "",
            f"1. HowTo100M official page — {source_url}",
            f"2. Miech A. et al. HowTo100M: Learning a Text-Video Embedding by Watching Hundred Million Narrated Video Clips — {paper_url}",
            "3. Radford A. et al. Learning Transferable Visual Models From Natural Language Supervision, 2021.",
            "4. Vaswani A. et al. Attention Is All You Need, 2017.",
            f"5. Образец оформления README — {sample_url}",
        ]
    )
    (project_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
