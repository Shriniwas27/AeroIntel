from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("IcebergTest") \
    .master("local[*]") \
    .config(
        "spark.jars.packages",
        "org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.10.1"
    ) \
    .config(
        "spark.sql.catalog.flight_catalog",
        "org.apache.iceberg.spark.SparkCatalog"
    ) \
    .config(
        "spark.sql.catalog.flight_catalog.type",
        "hadoop"
    ) \
    .config(
        "spark.sql.catalog.flight_catalog.warehouse",
        "file:///home/shriniwas/flight_project/flight_datalake/warehouse"
    ) \
    .getOrCreate()

spark.sql("CREATE NAMESPACE IF NOT EXISTS flight_catalog.silver")

spark.sql("""
CREATE TABLE IF NOT EXISTS flight_catalog.silver.test_table (
    id INT,
    name STRING
)
USING iceberg
""")

spark.sql("SHOW TABLES IN flight_catalog.silver").show()

spark.stop()
