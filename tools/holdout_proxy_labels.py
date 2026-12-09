#!/usr/bin/env python3
"""Восстанавливает метки holdout из leaky-колонки — ТОЛЬКО для самопроверки.

CLI:
    python tools/holdout_proxy_labels.py --data data/

Файла holdout_labels.parquet в выдаче нет, а train.py считает метрики
holdout, только если он лежит рядом с holdout.parquet.

Почему метки можно восстановить: в train SupportInteractions = "reason"
ровно у тех строк, где Churn = 1 (26 489 из 26 489, 0 ошибок). В holdout
доля "reason" (26.9%) и её разбивка по ContractType / PaymentMethod
совпадают с churn rate train, т.е. утечка там та же. В holdout_shifted
утечка сломана ("reason" у 59.7% строк, одинаково во всех сегментах),
поэтому для shifted метки так не восстановить.

Модель эту колонку НЕ видит: apply_fe удаляет её до VectorAssembler.
Настоящие метрики считает score.py преподавателя по настоящим меткам.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pyspark.sql import SparkSession, functions as F


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="папка с train.parquet и holdout.parquet")
    args = p.parse_args()
    data = Path(args.data).resolve()

    spark = SparkSession.builder.appName("holdout-proxy-labels").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    train = spark.read.parquet(str(data / "train.parquet"))
    check = (
        train.groupBy((F.col("SupportInteractions") == "reason").alias("reason"))
             .agg(F.count(F.lit(1)).alias("n"), F.avg("Churn").alias("churn_rate"))
             .orderBy("reason")
             .collect()
    )
    print("[proxy] train: churn rate по SupportInteractions:", flush=True)
    for r in check:
        print(f"        reason={r['reason']}: n={r['n']}, churn_rate={r['churn_rate']:.4f}",
              flush=True)

    labels = (
        spark.read.parquet(str(data / "holdout.parquet"))
        .select(
            F.col("id"),
            F.when(F.col("SupportInteractions") == "reason", 1).otherwise(0)
             .cast("int").alias("Churn"),
        )
    )
    out = data / "holdout_labels.parquet"
    labels.coalesce(1).write.mode("overwrite").parquet(str(out))
    rate = labels.agg(F.avg("Churn")).first()[0]
    print(f"[proxy] {out} written, proxy churn rate = {rate:.4f}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
