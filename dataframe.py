import os
import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, array, struct, col, explode, collect_list, sort_array, slice, element_at, broadcast
from pyspark.sql.types import StructType, StructField, IntegerType, DoubleType, ArrayType, FloatType
from metrics import squared_euclidean_distance, get_majority_vote

# --- CONFIG WINDOWS ---
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

# --- TOP-LEVEL FUNCTIONS FOR SERIALIZATION ---
def calc_distances_logic(row_features, test_points_val):
    results = []
    for idx, test_point in enumerate(test_points_val):
        d = squared_euclidean_distance(test_point, row_features)
        label = row_features[-1]
        results.append((idx, float(d), int(label)))
    return results

def get_distance_udf(test_points_bc):
    # Use a named function with default argument to avoid serialization capture issues
    test_val = test_points_bc.value
    def distance_mapper(row, tv=test_val):
        return calc_distances_logic(row, tv)
        
    return udf(distance_mapper, 
               ArrayType(StructType([
                   StructField("test_idx", IntegerType()),
                   StructField("distance", FloatType()),
                   StructField("label", IntegerType())
               ])))

def vote_func(neighbors):
    if not neighbors: return None
    return get_majority_vote([(n[0], n[1]) for n in neighbors])

vote_udf = udf(vote_func, IntegerType())

def predict_benchmark_df(spark, df_train, test_points, k):
    """
    Top-level function to avoid 'self' capture and Serialization recursion.
    """
    bc = spark.sparkContext.broadcast(test_points)
    d_udf = get_distance_udf(bc)

    feature_cols = [c for c in df_train.columns]
    df_with_features = df_train.withColumn("features", array(*feature_cols))
    
    t0 = time.time()
    df_distances = df_with_features.withColumn("dist_results", explode(d_udf(col("features")))) \
                                 .select("dist_results.*")
    
    df_distances.cache()
    df_distances.count()
    t1 = time.time()
    map_time = t1 - t0

    t2 = time.time()
    df_neighbors = df_distances.withColumn("dist_label", struct("distance", "label")) \
                              .groupBy("test_idx") \
                              .agg(collect_list("dist_label").alias("all_neighbors"))
    
    df_top_k = df_neighbors.withColumn("top_k", slice(sort_array(col("all_neighbors")), 1, k))
    
    df_predictions = df_top_k.withColumn("prediction", vote_udf(col("top_k"))) \
                            .select("test_idx", "prediction") \
                            .orderBy("test_idx")
    
    predictions = [(row.test_idx, row.prediction) for row in df_predictions.collect()]
    t3 = time.time()
    reduce_time = t3 - t2
    
    df_distances.unpersist()
    bc.unpersist()
    
    return predictions, map_time, reduce_time

class SparkKNN_DF:
    def __init__(self, spark_session):
        self.spark = spark_session

    def predict_benchmark(self, df_train, test_points, k):
        return predict_benchmark_df(self.spark, df_train, test_points, k)

if __name__ == "__main__":
    import data
    from metrics import preprocess_poker_hand
    from pyspark.sql.types import StructType, StructField, IntegerType
    
    spark = data.get_spark_session()
    base_path = os.path.dirname(os.path.abspath(__file__))
    path_train = os.path.join(base_path, "poker+hand", "poker-hand-training-true.data")
    path_test = os.path.join(base_path, "poker+hand", "poker-hand-testing.data")
    
    schema = StructType([
        StructField("S1", IntegerType(), True), StructField("R1", IntegerType(), True),
        StructField("S2", IntegerType(), True), StructField("R2", IntegerType(), True),
        StructField("S3", IntegerType(), True), StructField("R3", IntegerType(), True),
        StructField("S4", IntegerType(), True), StructField("R4", IntegerType(), True),
        StructField("S5", IntegerType(), True), StructField("R5", IntegerType(), True),
        StructField("Label", IntegerType(), True)
    ])

    df_train = spark.read.option("header", "false").schema(schema).csv(path_train)
    df_test = spark.read.option("header", "false").schema(schema).csv(path_test).limit(50)
    test_list = [list(row) for row in df_test.collect()]

    model = SparkKNN_DF(spark)
    k, n_parts = 5, 2
    
    print(f"\n--- Standalone DataFrame Test (k={k}, Partitions={n_parts}) ---")
    preds, t_map, t_red = model.predict_benchmark(df_train.repartition(n_parts), test_list, k)
    
    correct = sum([1 for pid, l in preds if l == test_list[pid][-1]])
    print(f"Result: Accuracy={correct/len(test_list):.4f}, Map={t_map:.2f}s, Red={t_red:.2f}s")
    spark.stop()
