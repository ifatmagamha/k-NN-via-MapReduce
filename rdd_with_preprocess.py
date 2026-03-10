import os
import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType
from metrics import squared_euclidean_distance, get_majority_vote, preprocess_poker_hand

# FIX WINDOWS
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

def preprocess_poker_hand_local(row_list):
    """Local copy of preprocessing for serialization safety."""
    label = row_list[-1]
    features = row_list[:-1]
    cards = []
    for i in range(0, 10, 2):
        suit = features[i]
        rank = features[i+1]
        cards.append((rank, suit))
    cards.sort(key=lambda x: x[0])
    sorted_ranks = [c[0] for c in cards]
    moved_suits = [c[1] for c in cards]
    return sorted_ranks + moved_suits + [label]

class SparkKNN:
    def __init__(self, spark_session):
        self.spark = spark_session
        self.sc = spark_session.sparkContext

    def predict_benchmark(self, train_rdd, test_list, k):
        broadcast_test = self.sc.broadcast(test_list)
        
        def map_phase(iterator):
            local_train = list(iterator)
            local_test = broadcast_test.value
            results = []
            if not local_train: return []
            for test_idx, test_point in enumerate(local_test):
                distances = []
                for train_point in local_train:
                    d = squared_euclidean_distance(test_point, train_point)
                    l = train_point[-1]
                    distances.append((d, l))
                distances.sort(key=lambda x: x[0])
                results.append((test_idx, distances[:k]))
            return results

        t0 = time.time()
        map_rdd = train_rdd.mapPartitions(map_phase)
        map_rdd.cache().count() 
        t1 = time.time()
        map_time = t1 - t0

        def reduce_phase(a, b):
            merged = a + b
            merged.sort(key=lambda x: x[0])
            return merged[:k]

        t2 = time.time()
        neighbors_rdd = map_rdd.reduceByKey(reduce_phase)
        predictions = neighbors_rdd.mapValues(get_majority_vote).sortByKey().collect()
        t3 = time.time()
        reduce_time = t3 - t2
        
        map_rdd.unpersist()
        broadcast_test.unpersist()
        return predictions, map_time, reduce_time

if __name__ == "__main__":
    spark = SparkSession.builder.appName("MR-kNN_Benchmark_Optimized").master("local[*]").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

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

    print(">>> Loading data...")
    df_train = spark.read.option("header", "false").schema(schema).csv(path_train)
    df_test_full = spark.read.option("header", "false").schema(schema).csv(path_test)
    test_sample_df = df_test_full.sample(False, 0.001, seed=42).limit(50)
    
    test_list = [preprocess_poker_hand_local(list(row)) for row in test_sample_df.collect()]
    model = SparkKNN(spark)

    k_values = [3, 7]
    maps_values = [2, 4] 

    print("\n" + "="*90)
    print(f"{'#Neighbors':<12} | {'#Maps':<8} | {'Map(s)':<12} | {'Red(s)':<12} | {'Acc':<10}")
    print("="*90)

    for k in k_values:
        for num_maps in maps_values:
            train_rdd = df_train.rdd.map(lambda r: preprocess_poker_hand_local(list(r))).repartition(num_maps)
            train_rdd.cache().count()
            preds, t_map, t_red = model.predict_benchmark(train_rdd, test_list, k)
            correct = sum([1 for pid, label in preds if label == test_list[pid][-1]])
            acc = correct / len(preds)
            print(f"{k:<12} | {num_maps:<8} | {t_map:<12.4f} | {t_red:<12.4f} | {acc:<10.4f}")
            train_rdd.unpersist()

    print("="*90)
    spark.stop()
