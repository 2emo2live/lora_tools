# ДЗ 3. LoRA: tool calling

Семенов Иван Алексеевич, группа М05-512д

Адаптер: https://huggingface.co/2Emo2Live/hw3_adapter/tree/main

## Воспроизведение

Модель: `Qwen/Qwen3.5-0.8B` (`2fc06364715b967f1860aea9cf38778875588b17`). Требуется CUDA GPU, например T4 16 GiB;
PyTorch берётся из Colab. Установите зависимости:

```bash
pip install -r requirements.txt
```

Откройте `train.ipynb` в Colab с T4 и выполните ячейки последовательно. Ноутбук загружает исходные
материалы курса, создаёт обе тестовые выдачи, таблицу экспериментов и адаптер.
В Colab результаты лежат по умолчанию в `/content/hw03_solution`.

Вне Colab можно выполнить `jupyter nbconvert --to notebook --execute train.ipynb --ExecutePreprocessor.timeout=-1 --output executed_train.ipynb`.

## Предсказания

Скачайте только адаптер, включая `adapter_metadata.json`, в `adapter/` либо используйте его HF Hub ID.
Файлы данных возьмите из исходного задания.

```bash
python predict.py --adapter none --base-revision 2fc06364715b967f1860aea9cf38778875588b17 --batch-size 8 --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl
python predict.py --adapter adapter --input data/dev.jsonl --output dev_answers.jsonl
python score.py --pred dev_answers.jsonl --ref data/dev.jsonl
```

Генерация greedy, одинаковый промпт для всех запусков. Финальная конфигурация: lora_r16_attention,
391 шагов. Подробности и измеренные метрики — в `report.md` и `experiments.csv`.
