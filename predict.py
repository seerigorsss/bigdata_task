#!/usr/bin/env python3
"""predict.py — inference. Загружает PipelineModel, НЕ переобучает.

CLI:
    python predict.py --model model/ --input data/holdout.parquet --out preds.parquet

Формат вывода: parquet с колонками id (int), prediction (int 0/1),
probability (double). probability — вероятность класса Churn=1:
probability-вектор GBT = [P(Churn=0), P(Churn=1)], берём индекс 1.
Проверено: у всех строк с prediction=1 probability > 0.5, у строк с
prediction=0 — probability <= 0.5.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# --- Если PySpark падает с JAVA_GATEWAY_EXITED: раскомментируйте ---
# import os
# os.environ["JAVA_HOME"] = r"C:\Program Files\Eclipse Adoptium\jdk-17.0.13-hotspot"
# os.environ["PATH"] = os.environ["JAVA_HOME"] + r"\bin;" + os.environ.get("PATH", "")
# os.environ["HADOOP_HOME"] = r"C:\Hadoop"
# os.environ["PATH"] = os.environ["HADOOP_HOME"] + r"\bin;" + os.environ.get("PATH", "")

import argparse

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

# Общая FE — fe.py должен лежать рядом
from fe import apply_fe


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="папка с PipelineModel")
    p.add_argument("--input", required=True, help="путь к parquet")
    p.add_argument("--out", required=True, help="куда сохранить predictions.parquet")
    args = p.parse_args()

    spark = (
        SparkSession.builder.appName("churn-predict")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    # Данные маленькие (<= 20k строк): 200 shuffle-партиций по умолчанию
    # дали бы 200 пустых файлов в выходном parquet и лишние задачи.
    spark.conf.set("spark.sql.shuffle.partitions",
                   str(max(2, spark.sparkContext.defaultParallelism)))

    model = PipelineModel.load(args.model)

    raw = spark.read.parquet(args.input)
    df = apply_fe(raw)  # та же FE, что в train.py

    # probability — DenseVector [P(класс 0), P(класс 1)]. Для PR-AUC по
    # «ушёл» нужен индекс 1. vector_to_array работает в JVM, без Python UDF.
    preds = (
        model.transform(df)
        .select(
            F.col("id").cast("int").alias("id"),
            F.col("prediction").cast("int").alias("prediction"),
            vector_to_array(F.col("probability"))[1].cast("double").alias("probability"),
        )
        .cache()
    )
    n_rows = preds.count()  # один проход: и для лога, и для записи
    preds.coalesce(1).write.mode("overwrite").parquet(args.out)

    print(f"[predict] model={args.model}", flush=True)
    print(f"[predict] input={args.input}", flush=True)
    print(f"[predict] out={args.out}", flush=True)
    print(f"[predict] rows={n_rows}", flush=True)

    spark.stop()


if __name__ == "__main__":
    main()
