#!/usr/bin/env python3
"""Эксперимент для отчёта (раздел 2): что будет, если оставить leaky-колонки.

CLI:
    python experiments/leak_check.py --data data/

Обучает тот же Pipeline, что train.py (GBT maxDepth=3, maxIter=60, веса
классов), на трёх наборах признаков и сравнивает:
  * PR-AUC на отложенных 20% train (метки настоящие);
  * PR-AUC на holdout (метки из tools/holdout_proxy_labels.py);
  * поведение на holdout_shifted (меток нет): доля prediction=1 и
    корреляция скоринга с «чистой» моделью.
Также проверяет, что сохранённый CrossValidatorModel не читается
через PipelineModel.load (раздел 3 отчёта).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # fe.py, train.py

import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession, functions as F
from sklearn.metrics import average_precision_score, roc_auc_score

from fe import apply_fe
from train import CATEGORICAL, LABEL, NUMERIC, WEIGHT


def build(num: list[str], cat: list[str]) -> Pipeline:
    idx = [f"{c}_idx" for c in cat]
    ohe = [f"{c}_ohe" for c in cat]
    return Pipeline(stages=[
        StringIndexer(inputCols=cat, outputCols=idx, handleInvalid="keep"),
        OneHotEncoder(inputCols=idx, outputCols=ohe),
        VectorAssembler(inputCols=num + ohe, outputCol="features"),
        GBTClassifier(labelCol=LABEL, weightCol=WEIGHT, maxDepth=3, maxIter=60, seed=42),
    ])


def prep(df, keep_leaky: bool):
    out = apply_fe(df, drop_leaky=not keep_leaky)
    if keep_leaky:
        out = out.withColumn("SupportInteractions",
                             F.coalesce(F.col("SupportInteractions"), F.lit("none")))
    return out


def scores(model, df) -> pd.DataFrame:
    return (model.transform(df)
            .select("id", "prediction", vector_to_array("probability")[1].alias("p"))
            .toPandas())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    data = Path(args.data).resolve()

    spark = (SparkSession.builder.appName("leak-check")
             .config("spark.sql.shuffle.partitions", "2")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    raw_train = spark.read.parquet(str(data / "train.parquet"))
    raw_hold = spark.read.parquet(str(data / "holdout.parquet"))
    raw_shift = spark.read.parquet(str(data / "holdout_shifted.parquet"))
    hold_labels = pd.read_parquet(data / "holdout_labels.parquet")

    rate = raw_train.agg(F.avg(LABEL)).first()[0]
    w = F.when(F.col(LABEL) == 1, 0.5 / rate).otherwise(0.5 / (1 - rate))

    variants = {
        "clean (как в train.py)": (NUMERIC, CATEGORICAL, False),
        "+ AvgMonthlyCharge": (NUMERIC + ["AvgMonthlyCharge"], CATEGORICAL, True),
        "+ AvgMonthlyCharge + SupportInteractions":
            (NUMERIC + ["AvgMonthlyCharge"], CATEGORICAL + ["SupportInteractions"], True),
    }
    ev = BinaryClassificationEvaluator(labelCol=LABEL, metricName="areaUnderPR")
    rows, shift_scores = [], {}
    for name, (num, cat, keep) in variants.items():
        tr = prep(raw_train, keep).withColumn(WEIGHT, w).repartition(2).cache()
        a, b = tr.randomSplit([0.8, 0.2], seed=42)
        m_val = build(num, cat).fit(a)
        val_pr = ev.evaluate(m_val.transform(b))
        model = build(num, cat).fit(tr)
        h = scores(model, prep(raw_hold, keep)).merge(hold_labels, on="id")
        s = scores(model, prep(raw_shift, keep))
        shift_scores[name] = s.set_index("id")["p"]
        rows.append({
            "variant": name,
            "val_pr_auc(train 20%)": round(val_pr, 4),
            "holdout_pr_auc(proxy)": round(average_precision_score(h[LABEL], h["p"]), 4),
            "holdout_roc_auc(proxy)": round(roc_auc_score(h[LABEL], h["p"]), 4),
            "holdout_pred1_share": round(h["prediction"].mean(), 3),
            "shifted_pred1_share": round(s["prediction"].mean(), 3),
        })
        tr.unpersist()
    res = pd.DataFrame(rows)
    clean = shift_scores["clean (как в train.py)"]
    res["shifted_spearman_vs_clean"] = [
        round(shift_scores[n].corr(clean, method="spearman"), 3) for n in variants
    ]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(res.to_string(index=False), flush=True)

    # SupportInteractions в shifted: связан ли он хоть как-то с риском ухода?
    si = (raw_shift.select("id", F.col("SupportInteractions").isNotNull().cast("int").alias("si"))
          .toPandas().set_index("id")["si"])
    print(f"shifted: доля 'reason' = {si.mean():.3f}; "
          f"ROC-AUC('reason' vs скоринг чистой модели >= медианы) = "
          f"{roc_auc_score((clean >= clean.median()).astype(int), si.loc[clean.index]):.3f}",
          flush=True)

    # Что будет, если сохранить CrossValidatorModel вместо bestModel
    tr = prep(raw_train, False).withColumn(WEIGHT, w).limit(5000).cache()
    gbt_pipe = build(NUMERIC, CATEGORICAL)
    gbt = gbt_pipe.getStages()[-1]
    cv = CrossValidator(estimator=gbt_pipe, evaluator=ev, numFolds=2,
                        estimatorParamMaps=ParamGridBuilder().addGrid(gbt.maxIter, [5]).build())
    cvm = cv.fit(tr)
    with tempfile.TemporaryDirectory() as d:
        cvm.write().overwrite().save(d)
        try:
            PipelineModel.load(d)
            print("PipelineModel.load(cv_model): OK (неожиданно)")
        except Exception as e:
            msg = str(e).strip().splitlines()
            print("PipelineModel.load(cv_model) ->", type(e).__name__, ":", " ".join(msg[:3])[:400])
    spark.stop()


if __name__ == "__main__":
    main()
