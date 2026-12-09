# bigdata_task — прогноз оттока на Spark ML

Сдача задания: FE, GBT + CrossValidator, inference, отчёт.

| Файл | Что внутри |
|---|---|
| `report.md` | отчёт по шаблону: EDA, FE, утечки, модель, результаты, Spark UI, оптимизация |
| `fe.py` | `apply_fe` — общая обработка признаков для train и predict |
| `train.py` | EDA → Pipeline → CrossValidator → `model/` + `metrics.json` |
| `predict.py` | загрузка `PipelineModel` и предсказания (id, prediction, probability) |
| `metrics.json` | метрики последнего прогона train.py |
| `img/` | скриншоты Spark UI (History Server по event log прогона) и графики `fig_*.png` |
| `tools/make_report_charts.py` | построение графиков для отчёта |
| `tools/holdout_proxy_labels.py` | восстановление меток holdout из утечки, только для самопроверки |
| `experiments/leak_check.py` | эксперимент «что будет с утечками» и проверка сохранения `cv_model` |

## Запуск

Spark 4.0 (проверено на PySpark 4.0.5, Java 21, Python 3.13), плюс `pandas`, `pyarrow`, `scikit-learn`.

```
data/
  train.parquet
  holdout.parquet
  holdout_shifted.parquet
  holdout_labels.parquet            # необязательно: id, Churn
  holdout_shifted_labels.parquet    # необязательно: id, Churn
```

```bash
python train.py --train data/train.parquet --out model/
python predict.py --model model/ --input data/holdout.parquet --out preds_holdout.parquet
python predict.py --model model/ --input data/holdout_shifted.parquet --out preds_shifted.parquet
```

Если рядом с `holdout.parquet` / `holdout_shifted.parquet` лежат файлы
`*_labels.parquet`, train.py сам посчитает PR-AUC / ROC-AUC и запишет их в
`metrics.json`. Иначе в этих полях остаётся 0.0.

Данные и обученная модель в репозиторий не входят.
