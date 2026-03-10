import os
import sys
import time
from pyspark.sql import SparkSession
from metrics import squared_euclidean_distance, get_majority_vote
from functools import partial

os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

def map_phase(iterator, broadcast_test, k):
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

def reduce_phase(a, b, k):
    merged = a + b
    merged.sort(key=lambda x: x[0])
    return merged[:k]

def predict_benchmark_rdd(sc, train_rdd, test_list, k):
    """
    Standard MapReduce k-NN implementation using RDDs.
    Top-level functions are used to ensure serialization compatibility.
    """
    broadcast_test = sc.broadcast(test_list)
    
    # Map Phase
    t0 = time.time()
    map_rdd = train_rdd.mapPartitions(partial(map_phase, broadcast_test=broadcast_test, k=k))
    map_rdd.cache()
    map_rdd.count() 
    t1 = time.time()
    map_time = t1 - t0

    # Reduce Phase
    t2 = time.time()
    neighbors_rdd = map_rdd.reduceByKey(partial(reduce_phase, k=k))
    predictions = neighbors_rdd.mapValues(get_majority_vote).sortByKey().collect()
    t3 = time.time()
    reduce_time = t3 - t2
    
    map_rdd.unpersist()
    broadcast_test.unpersist()
    
    return predictions, map_time, reduce_time

class SparkKNN:
    def __init__(self, spark_session):
        self.spark = spark_session
        self.sc = spark_session.sparkContext

    def predict_benchmark(self, train_rdd, test_list, k):
        return predict_benchmark_rdd(self.sc, train_rdd, test_list, k)

if __name__ == "__main__":
    import data
    spark = data.get_spark_session()
    base_path = os.path.dirname(os.path.abspath(__file__))
    path_train = os.path.join(base_path, "poker+hand", "poker-hand-training-true.data")
    path_test = os.path.join(base_path, "poker+hand", "poker-hand-testing.data")
    
    df_train = spark.read.option("header", "false").csv(path_train, inferSchema=True)
    df_test = spark.read.option("header", "false").csv(path_test, inferSchema=True).limit(50)
    test_list = [list(row) for row in df_test.collect()]

    model = SparkKNN(spark)
    k, n_maps = 5, 2
    
    print(f"\n--- Standalone RDD Test (Standard) (k={k}, Maps={n_maps}) ---")
    train_rdd = df_train.rdd.map(list).repartition(n_maps)
    train_rdd.cache()
    preds, t_map, t_red = model.predict_benchmark(train_rdd, test_list, k)
    
    correct = sum([1 for pid, l in preds if l == test_list[pid][-1]])
    print(f"Result: Accuracy={correct/len(test_list):.4f}, Map={t_map:.2f}s, Red={t_red:.2f}s")
    spark.stop()
