#!/usr/bin/env python3
"""Feature engineering — общая для train.py и predict.py.

ВАЖНО: этот файл должен лежать рядом с train.py и predict.py.


Любая правка apply_fe автоматически применяется и в train, и в predict.
Если train и predict делают FE по-разному — model.transform(holdout)
упадёт с FIELD_NOT_FOUND: total_charges, tenure_months, ...

Что делает apply_fe (подробности — в report.md, раздел 2):

  1. TenureLabel (string) -> tenure_months (double).
     Форматы в train/holdout: "2y 10m", "10m", "4y".
     Новые форматы в holdout_shifted: "5 years 7 months", "11 months",
     "18" (голое число = месяцы), "" (пусто, 5% строк).
     Годы и месяцы достаём двумя независимыми regexp_extract, поэтому
     "y" / "year" / "years" и "m" / "month" / "months" разбираются одной
     и той же логикой. Пустой TenureLabel восстанавливаем из
     TotalCharges / MonthlyFee: в train TotalCharges = MonthlyFee * tenure
     с точностью ±0.03% на 100% строк.

  2. TotalCharges (string) -> total_charges (double).
     Пустые строки "" -> try_cast даёт null -> заполняем
     MonthlyFee * tenure_months (то же тождество в обратную сторону).
     Среднее/медиана/0 физического смысла не имеют: клиенту с tenure 60
     нельзя приписать «средние» 1800, а 0 означает «новый клиент».

  3. Leaky-колонки удаляются (см. LEAKY_COLUMNS):
       * SupportInteractions = "reason" <=> Churn = 1 на 100% строк train
         (это причина ухода, известная только после ухода);
       * AvgMonthlyCharge / MonthlyFee ≈ 1.5 у ушедших и ≈ 1.0 у оставшихся
         (ROC-AUC отношения = 0.9997): сумма доначислена после ухода.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

# Колонки с утечкой целевой переменной. Этот же список train.py пишет
# в metrics.json -> data.leaky_columns_dropped.
LEAKY_COLUMNS: list[str] = ["SupportInteractions", "AvgMonthlyCharge"]

# Если пусты и TenureLabel, и TotalCharges (46 строк из 15000 в shifted,
# в train таких нет), восстановить tenure не из чего. Берём медиану tenure
# по train (31 мес., посчитана в EDA). Это фиксированная константа, а не
# статистика по текущему датасету, поэтому train и predict ведут себя
# одинаково и в predict нет зависимости от распределения holdout.
TENURE_FALLBACK_MONTHS: int = 31

# Итоговые числовые колонки, которые создаёт apply_fe.
TENURE_COL = "tenure_months"
TOTAL_CHARGES_COL = "total_charges"


def _parse_tenure_months(col: Column) -> Column:
    """'2y 10m' / '5 years 7 months' / '10m' / '4y' / '18' -> месяцы (int) или null."""
    s = F.lower(F.trim(col))
    # regexp_extract при несовпадении возвращает "" (НЕ null).
    # В Spark 4.0 включён ANSI-режим: cast("int") на "" падает с
    # [CAST_INVALID_INPUT], а try_cast возвращает null.
    years = F.regexp_extract(s, r"(\d+)\s*y", 1).try_cast("int")
    months = F.regexp_extract(s, r"(\d+)\s*m", 1).try_cast("int")
    bare = F.regexp_extract(s, r"^(\d+)$", 1).try_cast("int")  # "18" -> 18 месяцев
    has_unit = years.isNotNull() | months.isNotNull()
    return (
        F.when(has_unit, F.coalesce(years, F.lit(0)) * 12 + F.coalesce(months, F.lit(0)))
        .when(bare.isNotNull(), bare)
        # пусто или неизвестный формат -> null, восстановим ниже
    )


def apply_fe(df: DataFrame, drop_leaky: bool = True) -> DataFrame:
    """Одинаковая обработка признаков для train и predict.

    drop_leaky=False нужен только для эксперимента «что будет, если
    оставить утечки» (раздел 2 отчёта); train.py и predict.py его не
    передают.
    """
    tc_raw = F.trim(F.col("TotalCharges")).try_cast("double")
    fee = F.col("MonthlyFee").cast("double")

    tenure_from_charges = F.when(
        tc_raw.isNotNull() & (fee > 0), F.round(tc_raw / fee)
    )
    tenure = F.coalesce(
        _parse_tenure_months(F.col("TenureLabel")).cast("double"),
        tenure_from_charges,
        F.lit(float(TENURE_FALLBACK_MONTHS)),
    )

    out = (
        df.withColumn(TENURE_COL, tenure)
          .withColumn(TOTAL_CHARGES_COL, F.coalesce(tc_raw, fee * F.col(TENURE_COL)))
          .drop("TenureLabel", "TotalCharges")
    )
    if drop_leaky:
        out = out.drop(*LEAKY_COLUMNS)  # drop молча игнорирует отсутствующие колонки
    return out
