from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, avg, max, min, current_timestamp

# ----------------------------
# Spark Session
# ----------------------------
spark = (
    SparkSession.builder
    .appName("Gold Layer Transformation")
    .config("spark.jars.packages",
            "org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.10.1")
    .config("spark.sql.catalog.flight_catalog",
            "org.apache.iceberg.spark.SparkCatalog")
    .config("spark.sql.catalog.flight_catalog.type", "hadoop")
    .config("spark.sql.catalog.flight_catalog.warehouse",
            "/home/shriniwas/flight_project/warehouse")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# ----------------------------
# Create Gold namespace
# ----------------------------
spark.sql("""
CREATE NAMESPACE IF NOT EXISTS flight_catalog.gold
""")

# ----------------------------
# Read Silver table
# ----------------------------
silver_df = spark.sql("""
SELECT *
FROM flight_catalog.silver.flights
""")

# ----------------------------
# Aggregation 1: Flights per country
# ----------------------------
flights_per_country = (
    silver_df
    .groupBy("origin_country")
    .agg(
        count("*").alias("total_flights"),
        avg("velocity_kmh").alias("avg_velocity_kmh"),
        avg("altitude_ft").alias("avg_altitude_ft"),
        max("altitude_ft").alias("max_altitude_ft"),
        min("altitude_ft").alias("min_altitude_ft")
    )
    .withColumn("processed_time", current_timestamp())
)

(
    flights_per_country.writeTo("flight_catalog.gold.flights_by_country")
    .using("iceberg")
    .createOrReplace()
)

# ----------------------------
# Aggregation 2: Active aircraft count
# ----------------------------
active_aircraft = (
    silver_df
    .select("icao24")
    .distinct()
    .agg(count("*").alias("active_aircraft_count"))
    .withColumn("processed_time", current_timestamp())
)

(
    active_aircraft.writeTo("flight_catalog.gold.active_aircraft")
    .using("iceberg")
    .createOrReplace()
)

print("Gold layer created")

# ----------------------------
# Verify
# ----------------------------
spark.sql("""
SELECT *
FROM flight_catalog.gold.flights_by_country
ORDER BY total_flights DESC
LIMIT 10
""").show(truncate=False)

spark.sql("""
SELECT *
FROM flight_catalog.gold.active_aircraft
""").show()

spark.stop()