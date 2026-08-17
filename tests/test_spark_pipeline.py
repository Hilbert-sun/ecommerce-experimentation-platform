from __future__ import annotations

from pathlib import Path

from ecommerce_experiment.data_pipeline import (
    add_sessions,
    build_experiment_outcomes,
    build_pre_experiment_features,
    build_session_metrics,
    build_spark,
    read_and_clean_events,
)


def test_spark_pipeline_smoke(tmp_path: Path) -> None:
    source = tmp_path / "events.csv"
    source.write_text(
        "event_time,event_type,product_id,category_id,category_code,brand,price,user_id,user_session\n"
        "2019-10-10 10:00:00 UTC,view,1,10,electronics,x,100.0,101,a\n"
        "2019-10-10 10:10:00 UTC,purchase,1,10,electronics,x,100.0,101,a\n"
        "2019-10-22 10:00:00 UTC,view,2,10,electronics,x,80.0,101,b\n"
        "2019-10-22 10:05:00 UTC,cart,2,10,electronics,x,80.0,101,b\n"
        "2019-10-22 10:15:00 UTC,purchase,2,10,electronics,x,80.0,101,b\n"
        "2019-10-22 11:00:00 UTC,view,3,11,apparel,y,20.0,102,c\n",
        encoding="utf-8",
    )
    config = {
        "data": {
            "sample_hash_modulus": 1000,
            "sample_hash_threshold": 1000,
            "timezone": "UTC",
        },
        "periods": {
            "pre_start": "2019-10-01 00:00:00",
            "experiment_start": "2019-10-22 00:00:00",
            "experiment_end": "2019-11-01 00:00:00",
        },
        "spark": {
            "master": "local[1]",
            "driver_memory": "1g",
            "executor_memory": "1g",
            "shuffle_partitions": 2,
        },
    }
    spark = build_spark(config)
    try:
        events = add_sessions(read_and_clean_events(spark, source, config), 30)
        sessions = build_session_metrics(events)
        pre = build_pre_experiment_features(events, config)
        outcomes = build_experiment_outcomes(events, sessions, config)
        assert events.count() == 6
        assert sessions.count() == 3
        assert pre.where("user_id = 101").first()["pre_revenue"] == 100.0
        assert outcomes.where("user_id = 101").first()["gross_revenue"] == 80.0
        assert outcomes.count() == 2
    finally:
        spark.stop()
