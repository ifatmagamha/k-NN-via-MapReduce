import os
import sys
import unittest
from pyspark.sql import SparkSession
from metrics import squared_euclidean_distance, get_majority_vote
from rdd import SparkKNN as SparkKNN_RDD
from dataframe import SparkKNN_DF

# --- CONFIG ---
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

class TestMRkNN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = SparkSession.builder \
            .appName("MR-kNN_Tests") \
            .master("local[*]") \
            .getOrCreate()
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_squared_euclidean_distance(self):
        pA = [0, 0, 0]
        pB = [3, 4, 1]
        self.assertEqual(squared_euclidean_distance(pA, pB), 25.0)

    def test_get_majority_vote(self):
        neighbors = [(1.0, "A"), (2.0, "B"), (3.0, "A")]
        self.assertEqual(get_majority_vote(neighbors), "A")

    def test_rdd_knn_simple(self):
        train_data = [[1, 1, 0], [2, 2, 0], [10, 10, 1]]
        test_point = [1.5, 1.5, None]
        k = 1
        
        rdd = self.spark.sparkContext.parallelize(train_data)
        model = SparkKNN_RDD(self.spark)
        preds, _, _ = model.predict_benchmark(rdd, [test_point], k)
        
        self.assertEqual(len(preds), 1)
        self.assertEqual(preds[0][1], 0)

    def test_dataframe_knn_simple(self):
        from pyspark.sql.types import StructType, StructField, IntegerType
        schema = StructType([
            StructField("f1", IntegerType(), True),
            StructField("f2", IntegerType(), True),
            StructField("label", IntegerType(), True)
        ])
        train_data = [(1, 1, 0), (2, 2, 0), (10, 10, 1)]
        df = self.spark.createDataFrame(train_data, schema)
        
        test_point = [1.5, 1.5, None]
        k = 1
        
        model = SparkKNN_DF(self.spark)
        preds, _, _ = model.predict_benchmark(df, [test_point], k)
        
        self.assertEqual(len(preds), 1)
        self.assertEqual(preds[0][1], 0)

if __name__ == "__main__":
    unittest.main()
