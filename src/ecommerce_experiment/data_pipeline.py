"""Memory-conscious PySpark ETL for the REES46 event dataset."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from ecommerce_experiment.config import load_config, project_path

SOURCE_SCHEMA = T.StructType(
    [
        T.StructField("event_time", T.StringType()),
        T.StructField("event_type", T.StringType()),
        T.StructField("product_id", T.LongType()),
        T.StructField("category_id", T.LongType()),
        T.StructField("category_code", T.StringType()),
        T.StructField("brand", T.StringType()),
        T.StructField("price", T.DoubleType()),
        T.StructField("user_id", T.LongType()),
        T.StructField("user_session", T.StringType()),
    ]
)


def build_spark(config: dict[str, Any]) -> SparkSession:
    """Build a local Spark session sized for an 8 GB Apple silicon machine."""
    java_home = Path("/opt/homebrew/opt/openjdk@17")
    if java_home.exists():
        os.environ.setdefault("JAVA_HOME", str(java_home))
        os.environ["PATH"] = f"{java_home / 'bin'}:{os.environ.get('PATH', '')}"

    spark_config = config["spark"]
    spark = (
        SparkSession.builder.appName("ecommerce-experimentation-etl")
        .master(spark_config["master"])
        .config("spark.driver.memory", spark_config["driver_memory"])
        .config("spark.executor.memory", spark_config["executor_memory"])
        .config("spark.sql.shuffle.partitions", spark_config["shuffle_partitions"])
        .config("spark.sql.session.timeZone", config["data"]["timezone"])
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.driver.maxResultSize", "1g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_and_clean_events(
    spark: SparkSession, input_path: str | Path, config: dict[str, Any]
) -> DataFrame:
    """Read, deterministically sample, validate, and deduplicate source events."""
    data_config = config["data"]
    raw = spark.read.option("header", True).schema(SOURCE_SCHEMA).csv(str(input_path))

    raw = raw.withColumnRenamed("event_time", "event_time_raw").withColumnRenamed(
        "user_session", "source_session_id"
    )
    timestamp_text = F.regexp_replace(F.col("event_time_raw"), r" UTC$", "")
    sampled = raw.where(
        F.pmod(F.xxhash64("user_id"), F.lit(data_config["sample_hash_modulus"]))
        < F.lit(data_config["sample_hash_threshold"])
    )

    clean = (
        sampled.withColumn("event_time", F.to_timestamp(timestamp_text, "yyyy-MM-dd HH:mm:ss"))
        .drop("event_time_raw")
        .where(F.col("event_time").isNotNull())
        .where(F.col("user_id").isNotNull() & F.col("product_id").isNotNull())
        .where(F.col("event_type").isin("view", "cart", "purchase"))
        .where(F.col("price").isNotNull() & (F.col("price") > 0))
        .dropDuplicates(
            [
                "event_time",
                "event_type",
                "product_id",
                "user_id",
                "source_session_id",
            ]
        )
        .withColumn("event_date", F.to_date("event_time"))
    )
    return clean


def add_sessions(events: DataFrame, gap_minutes: int) -> DataFrame:
    """Sessionize events using a 30-minute inactivity rule at user level."""
    event_window = Window.partitionBy("user_id").orderBy("event_time", "product_id", "event_type")
    cumulative_window = event_window.rowsBetween(Window.unboundedPreceding, Window.currentRow)

    previous_time = F.lag("event_time").over(event_window)
    gap_seconds = F.unix_timestamp("event_time") - F.unix_timestamp(previous_time)
    new_session = F.when(previous_time.isNull() | (gap_seconds > gap_minutes * 60), 1).otherwise(0)

    return (
        events.withColumn("session_number", F.sum(new_session).over(cumulative_window))
        .withColumn(
            "session_id",
            F.sha2(F.concat_ws(":", F.col("user_id"), F.col("session_number")), 256),
        )
        .drop("session_number")
    )


def build_session_metrics(events: DataFrame) -> DataFrame:
    """Aggregate one row per reconstructed user session."""
    return (
        events.groupBy("user_id", "session_id")
        .agg(
            F.min("event_time").alias("session_start"),
            F.max("event_time").alias("session_end"),
            F.count("*").alias("event_count"),
            F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0)).alias("views"),
            F.sum(F.when(F.col("event_type") == "cart", 1).otherwise(0)).alias("carts"),
            F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias(
                "purchase_events"
            ),
            F.sum(F.when(F.col("event_type") == "purchase", F.col("price")).otherwise(0.0)).alias(
                "gross_revenue"
            ),
        )
        .withColumn(
            "session_duration_seconds",
            F.unix_timestamp("session_end") - F.unix_timestamp("session_start"),
        )
        .withColumn("session_date", F.to_date("session_start"))
    )


def build_pre_experiment_features(events: DataFrame, config: dict[str, Any]) -> DataFrame:
    """Create leakage-safe covariates using only events before assignment."""
    periods = config["periods"]
    pre = events.where(
        (F.col("event_time") >= F.to_timestamp(F.lit(periods["pre_start"])))
        & (F.col("event_time") < F.to_timestamp(F.lit(periods["experiment_start"])))
    )

    features = pre.groupBy("user_id").agg(
        F.count("*").alias("pre_event_count"),
        F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0)).alias("pre_views"),
        F.sum(F.when(F.col("event_type") == "cart", 1).otherwise(0)).alias("pre_carts"),
        F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias(
            "pre_purchase_events"
        ),
        F.countDistinct(F.when(F.col("event_type") == "purchase", F.col("session_id"))).alias(
            "pre_order_proxies"
        ),
        F.sum(F.when(F.col("event_type") == "purchase", F.col("price")).otherwise(0.0)).alias(
            "pre_revenue"
        ),
        F.countDistinct("session_id").alias("pre_sessions"),
        F.max(F.when(F.col("event_type") == "purchase", F.col("event_time"))).alias(
            "last_pre_purchase_at"
        ),
    )
    return features.withColumn(
        "days_since_last_pre_purchase",
        F.datediff(
            F.to_date(F.lit(periods["experiment_start"])),
            F.to_date("last_pre_purchase_at"),
        ),
    )


def build_experiment_outcomes(
    events: DataFrame, sessions: DataFrame, config: dict[str, Any]
) -> DataFrame:
    """Build a user-level analysis table for experiment-period exposed users."""
    periods = config["periods"]
    in_period = (F.col("event_time") >= F.to_timestamp(F.lit(periods["experiment_start"]))) & (
        F.col("event_time") < F.to_timestamp(F.lit(periods["experiment_end"]))
    )
    experiment_events = events.where(in_period)

    outcomes = (
        experiment_events.groupBy("user_id")
        .agg(
            F.max(F.when(F.col("event_type") == "view", 1).otherwise(0)).alias("exposed"),
            F.max(F.when(F.col("event_type") == "cart", 1).otherwise(0)).alias("carted"),
            F.max(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("purchased"),
            F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0)).alias("views"),
            F.sum(F.when(F.col("event_type") == "cart", 1).otherwise(0)).alias("cart_events"),
            F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias(
                "purchase_events"
            ),
            F.countDistinct(F.when(F.col("event_type") == "purchase", F.col("session_id"))).alias(
                "order_proxies"
            ),
            F.sum(F.when(F.col("event_type") == "purchase", F.col("price")).otherwise(0.0)).alias(
                "gross_revenue"
            ),
        )
        .where(F.col("exposed") == 1)
    )

    session_in_period = sessions.where(
        (F.col("session_start") >= F.to_timestamp(F.lit(periods["experiment_start"])))
        & (F.col("session_start") < F.to_timestamp(F.lit(periods["experiment_end"])))
    )
    session_features = session_in_period.groupBy("user_id").agg(
        F.count("*").alias("experiment_sessions"),
        F.avg("session_duration_seconds").alias("avg_session_duration_seconds"),
    )

    return outcomes.join(session_features, "user_id", "left").fillna(
        {"experiment_sessions": 0, "avg_session_duration_seconds": 0.0}
    )


def build_daily_metrics(events: DataFrame, config: dict[str, Any]) -> DataFrame:
    """Create daily KPI aggregates for monitoring and dashboard use."""
    periods = config["periods"]
    experiment_events = events.where(
        (F.col("event_time") >= F.to_timestamp(F.lit(periods["experiment_start"])))
        & (F.col("event_time") < F.to_timestamp(F.lit(periods["experiment_end"])))
    )
    user_day = experiment_events.groupBy("event_date", "user_id").agg(
        F.max(F.when(F.col("event_type") == "view", 1).otherwise(0)).alias("exposed"),
        F.max(F.when(F.col("event_type") == "cart", 1).otherwise(0)).alias("carted"),
        F.max(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("purchased"),
        F.sum(F.when(F.col("event_type") == "purchase", F.col("price")).otherwise(0.0)).alias(
            "revenue"
        ),
    )
    user_day = user_day.where(F.col("exposed") == 1)
    return (
        user_day.groupBy("event_date")
        .agg(
            F.sum("exposed").alias("dau"),
            F.sum("purchased").alias("purchasing_users"),
            F.sum("carted").alias("cart_users"),
            F.sum("revenue").alias("revenue"),
        )
        .withColumn("cvr", F.col("purchasing_users") / F.col("dau"))
        .withColumn("cart_rate", F.col("cart_users") / F.col("dau"))
        .withColumn("rpu", F.col("revenue") / F.col("dau"))
        .orderBy("event_date")
    )


def data_quality_summary(events: DataFrame) -> dict[str, Any]:
    """Compute a compact post-cleaning quality summary in one Spark action."""
    row = events.agg(
        F.count("*").alias("event_count"),
        F.countDistinct("user_id").alias("user_count"),
        F.countDistinct("product_id").alias("product_count"),
        F.date_format(F.min("event_time"), "yyyy-MM-dd'T'HH:mm:ss").alias("min_event_time"),
        F.date_format(F.max("event_time"), "yyyy-MM-dd'T'HH:mm:ss").alias("max_event_time"),
        F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0)).alias("view_count"),
        F.sum(F.when(F.col("event_type") == "cart", 1).otherwise(0)).alias("cart_count"),
        F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("purchase_count"),
    ).first()
    return row.asDict()


def run_pipeline(input_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Run the complete Spark pipeline and return its quality summary."""
    config = load_config()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    spark = build_spark(config)

    try:
        clean = read_and_clean_events(spark, input_path, config)
        events = add_sessions(clean, config["data"]["session_gap_minutes"]).persist(
            StorageLevel.DISK_ONLY
        )
        quality = data_quality_summary(events)
        sessions = build_session_metrics(events).persist(StorageLevel.DISK_ONLY)
        pre_features = build_pre_experiment_features(events, config)
        outcomes = build_experiment_outcomes(events, sessions, config)
        cohort = outcomes.join(pre_features, "user_id", "left").fillna(
            {
                "pre_event_count": 0,
                "pre_views": 0,
                "pre_carts": 0,
                "pre_purchase_events": 0,
                "pre_order_proxies": 0,
                "pre_revenue": 0.0,
                "pre_sessions": 0,
            }
        )
        daily = build_daily_metrics(events, config)

        events.repartition("event_date").write.mode("overwrite").partitionBy("event_date").parquet(
            str(output_path / "events")
        )
        sessions.write.mode("overwrite").parquet(str(output_path / "sessions"))
        cohort.write.mode("overwrite").parquet(str(output_path / "experiment_cohort"))
        daily.coalesce(1).write.mode("overwrite").parquet(str(output_path / "daily_metrics"))

        with (output_path / "data_quality.json").open("w", encoding="utf-8") as file:
            json.dump(quality, file, indent=2)
        return quality
    finally:
        spark.stop()


def default_input_path() -> Path:
    """Return the configured raw source location."""
    config = load_config()
    return project_path("data", "raw", config["data"]["source_file"])
