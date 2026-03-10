import os
import sys
import time
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType

from rdd import SparkKNN as SparkKNN_RDD
from dataframe import SparkKNN_DF

# CONFIG
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

from data import get_spark_session
from metrics import preprocess_poker_hand

def preprocess_row(r):
    """Top-level wrapper for Spark serialization safety."""
    return preprocess_poker_hand(list(r))

if __name__ == "__main__":
    import data
    spark = data.get_spark_session()
    
    # Paths (relative to script)
    base_path = os.path.dirname(os.path.abspath(__file__))
    path_train = os.path.join(base_path, "poker+hand", "poker-hand-training-true.data")
    path_test = os.path.join(base_path, "poker+hand", "poker-hand-testing.data")
    
    # SCHEMA (10 features + 1 label)
    schema = StructType([
        StructField("S1", IntegerType(), True), StructField("R1", IntegerType(), True),
        StructField("S2", IntegerType(), True), StructField("R2", IntegerType(), True),
        StructField("S3", IntegerType(), True), StructField("R3", IntegerType(), True),
        StructField("S4", IntegerType(), True), StructField("R4", IntegerType(), True),
        StructField("S5", IntegerType(), True), StructField("R5", IntegerType(), True),
        StructField("Label", IntegerType(), True)
    ])

    print(">>> Loading data...")
    df_train = spark.read.option("header", "false").schema(schema).csv(path_train)
    df_test_full = spark.read.option("header", "false").schema(schema).csv(path_test)

    # Test sample (reduced for quick verification)
    num_test_points = 20
    print(f">>> Sampling {num_test_points} test points...")
    test_sample_df = df_test_full.sample(False, 0.001, seed=42).limit(num_test_points)
    
    # --- PREPROCESSING (Axe 1: Card Sorting) ---
    print(">>> Preprocessing data...")
    test_list = [preprocess_row(row) for row in test_sample_df.collect()]

    # Implementations
    model_rdd = SparkKNN_RDD(spark)
    model_df = SparkKNN_DF(spark)

    # Helper functions for benchmark
    def run_rdd_knn(spark_session, train_rdd_data, test_data, k_val):
        start_map = time.time()
        # The map phase is implicitly part of the predict_benchmark call
        # as it involves transformations on the RDD
        preds, t_map, t_red = model_rdd.predict_benchmark(train_rdd_data, test_data, k_val)
        return t_map, t_red, preds

    def run_df_knn(spark_session, train_df_data, test_data, k_val):
        # For DataFrame, caching and count are handled within the predict_benchmark for consistency
        preds, t_map, t_red = model_df.predict_benchmark(train_df_data, test_data, k_val)
        return t_map, t_red, preds

    # Parameters
    k_values = [3, 7]
    partition_values = [2, 4]

    # --- TABLE HEADER (Detailed) ---
    print("\n" + "="*95)
    print(f"{'Algorithm':<12} | {'k':<4} | {'Partitions':<10} | {'Map(s)':<10} | {'Reduce(s)':<10} | {'Total(s)':<10} | {'Accuracy':<8}")
    print("-" * 95)

    results = []
    for k in k_values:
        for num_parts in partition_values:
            # --- RDD Version (Optimized) ---
            train_rdd = df_train.rdd.map(preprocess_row).repartition(num_parts)
            train_rdd.cache()
            train_rdd.count()
            
            t_rdd_map, t_rdd_red, preds_rdd = model_rdd.predict_benchmark(train_rdd, test_list, k)
            # accuracy calc
            correct_rdd = sum([1 for pid, label in preds_rdd if label == test_list[pid][-1]])
            acc_rdd = correct_rdd / len(test_list)
            
            print(f"{'RDD':<12} | {k:<4} | {num_parts:<10} | {t_rdd_map:<10.4f} | {t_rdd_red:<10.4f} | {t_rdd_map+t_rdd_red:<10.4f} | {acc_rdd:<8.4f}")
            results.append(['RDD', k, num_parts, t_rdd_map, t_rdd_red, t_rdd_map + t_rdd_red, acc_rdd])
            train_rdd.unpersist()

            # --- DataFrame Version (Optimized) ---
            train_df_opt = spark.createDataFrame(df_train.rdd.map(preprocess_row), schema).repartition(num_parts)
            t_df_map, t_df_red, preds_df = model_df.predict_benchmark(train_df_opt, test_list, k)
            
            correct_df = sum([1 for pid, label in preds_df if label == test_list[pid][-1]])
            acc_df = correct_df / len(test_list)
            
            print(f"{'DataFrame':<12} | {k:<4} | {num_parts:<10} | {t_df_map:<10.4f} | {t_df_red:<10.4f} | {t_df_map+t_df_red:<10.4f} | {acc_df:<8.4f}")
            results.append(['DataFrame', k, num_parts, t_df_map, t_df_red, t_df_map + t_df_red, acc_df])

    print("="*95)

    df_results = pd.DataFrame(results, columns=["Mode", "k", "Partitions", "MapTime", "ReduceTime", "TotalTime", "Accuracy"])
    df_results.to_csv(os.path.join(base_path, "benchmark_results.csv"), index=False)
    print(f"\n>>> Results saved to benchmark_results.csv")
    
    spark.stop()
