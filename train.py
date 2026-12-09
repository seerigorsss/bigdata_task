#!/usr/bin/env python3
"""train.py — обучение модели и сохранение PipelineModel.

CLI:
    python train.py --train data/train.parquet --out model/

Что делает:
  * FE — apply_fe из fe.py (та же функция вызывается в predict.py);
  * EDA: считает metrics.json -> data.* одним проходом по данным;
  * Pipeline: StringIndexer -> OneHotEncoder -> VectorAssembler -> GBT
    с весами классов («balanced»);
  * CrossValidator (3 фолда, сетка 2x2, метрика areaUnderPR);
  * сохраняет cv_model.bestModel (это PipelineModel) в --out;
  * оценивает на holdout и holdout_shifted, если рядом лежат
    {name}_labels.parquet (id, Churn), и пишет metrics.json;
  * shuffle_write_bytes берёт из REST API Spark UI (те же числа,
    что на вкладке Stages).

Таймаут score.py — 1200 сек. Бюджет задания — 900 сек (15 мин).
"""
from __future__ import annotations

# --- UTF-8 stdout/stderr (Windows cp1251 ломается на любом не-ASCII) ---
import sys
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# --- Если PySpark падает с JAVA_GATEWAY_EXITED: раскомментируйте и
#     подставьте свой путь к JDK и (если нужно) к Hadoop winutils ---
# import os
# os.environ["JAVA_HOME"] = r"C:\Program Files\Eclipse Adoptium\jdk-17.0.13-hotspot"
# os.environ["PATH"] = os.environ["JAVA_HOME"] + r"\bin;" + os.environ.get("PATH", "")
# os.environ["HADOOP_HOME"] = r"C:\Hadoop"
# os.environ["PATH"] = os.environ["HADOOP_HOME"] + r"\bin;" + os.environ.get("PATH", "")

import argparse
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd  # noqa: F401  (нужен для toPandas)
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession, functions as F
from sklearn.metrics import average_precision_score, roc_auc_score

# Общая FE — файл fe.py должен лежать рядом с этим train.py
from fe import LEAKY_COLUMNS, TENURE_COL, TOTAL_CHARGES_COL, apply_fe


LABEL = "Churn"
WEIGHT = "class_weight"
SEED = 42

# Категориальные колонки -> StringIndexer + OneHotEncoder.
CATEGORICAL = ["ContractType", "PaymentMethod", "Gender"]
# Числовые колонки. id не признак, Churn — таргет, leaky-колонок
# (SupportInteractions, AvgMonthlyCharge) здесь нет — их удалил apply_fe.
NUMERIC = [
    "MonthlyFee", TENURE_COL, TOTAL_CHARGES_COL, "Age",
    "HasInternetService", "HasPhoneService", "HasOnlineSecurity",
    "HasTechSupport", "StreamingTV", "StreamingMovies", "PaperlessBilling",
    "SeniorCitizen", "Partner", "Dependents", "MultipleLines",
    "OnlineBackup", "DeviceProtection",
]

# Сетка: 2 x 2 = 4 комбинации; x 3 фолда = 12 обучений + 1 финальное.
GRID_MAX_DEPTH = [3, 5]
GRID_MAX_ITER = [30, 60]
NUM_FOLDS = 3
CV_PARALLELISM = 2  # 2 модели CV обучаются одновременно


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Метрики на holdout / shifted
# ---------------------------------------------------------------------------

def p_churn(col: str = "probability"):
    """probability = DenseVector [P(Churn=0), P(Churn=1)] -> берём индекс 1.

    vector_to_array вместо Python UDF: считается в JVM, без сериализации
    каждой строки в Python-воркер.
    """
    return vector_to_array(F.col(col))[1]


def eval_on(spark, model, data_dir: Path, name: str) -> dict | None:
    """PR-AUC / ROC-AUC на {name}.parquet, если есть {name}_labels.parquet.

    Перед model.transform применяем apply_fe — иначе VectorAssembler
    упадёт, потому что в сыром parquet нет total_charges / tenure_months.
    """
    data_p = data_dir / f"{name}.parquet"
    labels_p = data_dir / f"{name}_labels.parquet"
    if not data_p.exists() or not labels_p.exists():
        log(f"[eval] {name}: нет {labels_p.name} — метрики не считаем")
        return None

    df = apply_fe(spark.read.parquet(str(data_p)))
    labels = spark.read.parquet(str(labels_p))

    merged = (
        model.transform(df)
             .select(F.col("id"), p_churn().alias("score"))
             .join(labels.select("id", LABEL), on="id", how="inner")
    )
    pdf = merged.select(LABEL, "score").toPandas()
    if len(pdf) == 0 or pdf[LABEL].nunique() < 2:
        return None

    return {
        "pr_auc": float(average_precision_score(pdf[LABEL], pdf["score"])),
        "roc_auc": float(roc_auc_score(pdf[LABEL], pdf["score"])),
        "n": int(len(pdf)),
    }


# ---------------------------------------------------------------------------
# Spark UI: shuffle write
# ---------------------------------------------------------------------------

def spark_ui_shuffle_write(spark) -> dict:
    """Читает Stages из REST API Spark UI (/api/v1/.../stages).

    Возвращает Shuffle Write последнего stage, который что-то писал в
    shuffle (как на вкладке Stages), и сумму по всем stage.
    """
    sc = spark.sparkContext
    url = sc.uiWebUrl
    if not url:
        return {"last_stage_bytes": 0, "last_stage_id": None, "total_bytes": 0}
    time.sleep(2)  # даём listener bus дописать события последних stage
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    api = f"{url}/api/v1/applications/{sc.applicationId}/stages?status=complete"
    try:
        with opener.open(api, timeout=10) as r:
            stages = json.load(r)
    except Exception as e:  # UI выключен / недоступен
        log(f"[spark-ui] не удалось прочитать {api}: {e}")
        return {"last_stage_bytes": 0, "last_stage_id": None, "total_bytes": 0}
    with_shuffle = [s for s in stages if s.get("shuffleWriteBytes", 0) > 0]
    last = max(with_shuffle, key=lambda s: (s["stageId"], s["attemptId"]), default=None)
    return {
        "last_stage_bytes": int(last["shuffleWriteBytes"]) if last else 0,
        "last_stage_id": last["stageId"] if last else None,
        "last_stage_name": last.get("name") if last else None,
        "total_bytes": int(sum(s.get("shuffleWriteBytes", 0) for s in stages)),
        "n_stages": len(stages),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--partitions", type=int, default=0,
        help="spark.sql.shuffle.partitions и число партиций train "
             "(0 = по числу ядер, sc.defaultParallelism)",
    )
    args = p.parse_args()

    train_path = Path(args.train).resolve()
    data_dir = train_path.parent
    out_dir = Path(args.out).resolve()
    metrics_path = Path(__file__).resolve().parent / "metrics.json"

    t0 = time.time()
    spark = (
        SparkSession.builder
        .appName("churn-train")
        .config("spark.ui.showConsoleProgress", "false")
        # CV + GBT дают ~6-7 тыс. stage; по умолчанию UI хранит только
        # последние 1000, и сумма Shuffle Write в REST API была бы неполной.
        .config("spark.ui.retainedStages", "20000")
        .config("spark.ui.retainedJobs", "20000")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    # По умолчанию spark.sql.shuffle.partitions = 200: на 100k строк (~2 МБ)
    # это 200 крошечных задач на каждый shuffle. Берём 1 партицию на ядро.
    n_parts = args.partitions or max(2, spark.sparkContext.defaultParallelism)
    spark.conf.set("spark.sql.shuffle.partitions", str(n_parts))
    log(f"[conf] shuffle.partitions={n_parts}, "
        f"defaultParallelism={spark.sparkContext.defaultParallelism}")
    timings: dict[str, float] = {}

    # ---------- [1/5] загрузка + FE ----------
    log("[1/5] loading + FE ...")
    t = time.time()
    raw = spark.read.parquet(str(train_path))
    # parquet ~2 МБ читается в 1 партицию -> GBT шёл бы в 1 поток.
    # repartition раскладывает данные по всем ядрам (1 shuffle, один раз).
    df = apply_fe(raw).repartition(n_parts).cache()

    # ---------- [2/5] EDA ----------
    # Всё по train — одним проходом (один job) вместо пяти count().
    # Пустые TotalCharges — это ПУСТЫЕ СТРОКИ "", не null.
    eda = raw.agg(
        F.count(F.lit(1)).alias("n"),
        F.sum((F.trim("TotalCharges") == "").cast("int")).alias("tc_empty"),
        F.sum((F.col("TenureLabel").isNull() | (F.trim("TenureLabel") == ""))
              .cast("int")).alias("tenure_empty"),
        F.avg(LABEL).alias("churn_rate"),
    ).first()
    top = raw.groupBy("ContractType").count().orderBy(F.desc("count")).first()
    n_holdout = spark.read.parquet(str(data_dir / "holdout.parquet")).count()

    n_train = df.count()  # материализует cache()
    assert n_train == eda["n"]
    churn_rate = float(eda["churn_rate"])
    timings["load_fe_eda"] = time.time() - t
    log(f"[2/5] EDA: n_train={n_train} n_holdout={n_holdout} "
        f"tc_empty={eda['tc_empty']} tenure_empty={eda['tenure_empty']} "
        f"churn_rate={churn_rate:.4f} top_contract={top['ContractType']} "
        f"({top['count'] / n_train:.4f})")

    # ---------- [3/5] Pipeline ----------
    # Веса «balanced» как в sklearn: w_c = n / (n_classes * n_c).
    n_pos = int(round(churn_rate * n_train))
    n_neg = n_train - n_pos
    w_pos = n_train / (2.0 * n_pos)
    w_neg = n_train / (2.0 * n_neg)
    log(f"[3/5] class weights: Churn=1 -> {w_pos:.4f}, Churn=0 -> {w_neg:.4f}")
    df_w = df.withColumn(
        WEIGHT, F.when(F.col(LABEL) == 1, F.lit(w_pos)).otherwise(F.lit(w_neg))
    )

    idx_cols = [f"{c}_idx" for c in CATEGORICAL]
    ohe_cols = [f"{c}_ohe" for c in CATEGORICAL]
    # handleInvalid="keep": новые категории shifted (PaymentMethod = Crypto,
    # Mobile wallet, Prepaid card) получают отдельный индекс «unknown»,
    # а не роняют transform. OneHotEncoder(dropLast=True) кодирует его
    # нулевым вектором.
    indexer = StringIndexer(inputCols=CATEGORICAL, outputCols=idx_cols,
                            handleInvalid="keep")
    encoder = OneHotEncoder(inputCols=idx_cols, outputCols=ohe_cols)
    assembler = VectorAssembler(inputCols=NUMERIC + ohe_cols, outputCol="features")
    gbt = GBTClassifier(
        labelCol=LABEL, featuresCol="features", weightCol=WEIGHT,
        stepSize=0.1, maxBins=32, seed=SEED,
    )
    pipeline = Pipeline(stages=[indexer, encoder, assembler, gbt])

    grid = (
        ParamGridBuilder()
        .addGrid(gbt.maxDepth, GRID_MAX_DEPTH)
        .addGrid(gbt.maxIter, GRID_MAX_ITER)
        .build()
    )
    # areaUnderPR: при 26/74 модель «всегда 0» даёт PR-AUC ≈ 0.26 (доля
    # класса), а ROC-AUC = 0.5 у любого константного скоринга и мало
    # реагирует на ошибки в редком классе. weightCol у evaluator не
    # задаём: качество меряем на реальном распределении классов.
    evaluator = BinaryClassificationEvaluator(
        labelCol=LABEL, rawPredictionCol="rawPrediction", metricName="areaUnderPR",
    )
    cv = CrossValidator(
        estimator=pipeline, estimatorParamMaps=grid, evaluator=evaluator,
        numFolds=NUM_FOLDS, parallelism=CV_PARALLELISM, seed=SEED,
    )
    log(f"[3/5] grid={len(grid)} x folds={NUM_FOLDS} = "
        f"{len(grid) * NUM_FOLDS} fits (+1 refit), parallelism={CV_PARALLELISM}")

    # ---------- [4/5] обучение ----------
    log("[4/5] CrossValidator.fit ...")
    t = time.time()
    cv_model = cv.fit(df_w)
    timings["cv_fit"] = time.time() - t

    for pm, m in zip(grid, cv_model.avgMetrics):
        params = {k.name: v for k, v in pm.items()}
        log(f"      {params} -> CV PR-AUC={m:.4f}")

    # Сохраняем bestModel: это PipelineModel, его и загружает predict.py.
    # CrossValidatorModel PipelineModel.load() не прочитает.
    best_model = cv_model.bestModel
    best_gbt = best_model.stages[-1]
    t = time.time()
    best_model.write().overwrite().save(str(out_dir))
    timings["save"] = time.time() - t
    log(f"[4/5] best: maxDepth={best_gbt.getMaxDepth()} "
        f"maxIter={best_gbt.getMaxIter()} -> saved to {out_dir}")

    # ---------- [5/5] holdout / shifted + metrics ----------
    log("[5/5] evaluating ...")
    t = time.time()
    m_hold = eval_on(spark, best_model, data_dir, "holdout")
    m_shift = eval_on(spark, best_model, data_dir, "holdout_shifted")
    timings["eval"] = time.time() - t
    log(f"      holdout={m_hold}")
    log(f"      shifted={m_shift}")

    elapsed = time.time() - t0
    df.unpersist()

    shuffle = spark_ui_shuffle_write(spark)
    log(f"[spark-ui] shuffle write: last stage {shuffle.get('last_stage_id')} "
        f"({shuffle.get('last_stage_name')}) = {shuffle['last_stage_bytes']} B, "
        f"total = {shuffle['total_bytes']} B over {shuffle.get('n_stages')} stages")
    log(f"[timing] {json.dumps({k: round(v, 1) for k, v in timings.items()})}")

    def _m(res: dict | None, key: str) -> float:
        return round(res[key], 4) if res else 0.0

    metrics = {
        "data": {
            "n_train": int(n_train),
            "n_holdout": int(n_holdout),
            "n_missing_total_charges": int(eda["tc_empty"]),
            "n_tenure_label_empty": int(eda["tenure_empty"]),
            "churn_rate": round(churn_rate, 4),
            "top_contract_category": top["ContractType"],
            "top_contract_share": round(top["count"] / n_train, 4),
            "leaky_columns_dropped": list(LEAKY_COLUMNS),
        },
        "holdout": {
            "pr_auc": _m(m_hold, "pr_auc"),
            "roc_auc": _m(m_hold, "roc_auc"),
        },
        "shifted": {
            "pr_auc": _m(m_shift, "pr_auc"),
            "roc_auc": _m(m_shift, "roc_auc"),
        },
        "pipeline": {
            "n_partitions_used": int(spark.conf.get("spark.sql.shuffle.partitions")),
            "runtime_seconds": round(elapsed, 1),
            "shuffle_write_bytes": int(shuffle["last_stage_bytes"]),
            "cv_pr_auc_mean": round(float(max(cv_model.avgMetrics)), 4),
            "cv_num_folds": NUM_FOLDS,
            "final_maxDepth": int(best_gbt.getMaxDepth()),
            "final_maxIter": int(best_gbt.getMaxIter()),
        },
    }
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )

    log(f"[train] metrics.json -> {metrics_path}")
    log(f"[train] elapsed={elapsed:.0f}s")

    spark.stop()


if __name__ == "__main__":
    main()
