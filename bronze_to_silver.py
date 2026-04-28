from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, current_timestamp
from pyspark.sql.types import DoubleType

# ----------------------------
# Spark Session with Iceberg
# ----------------------------
spark = (
    SparkSession.builder
    .appName("Silver Transformation")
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
# Create Silver Namespace
# ----------------------------
spark.sql("""
CREATE NAMESPACE IF NOT EXISTS flight_catalog.silver
""")


# ----------------------------
# Read Bronze Data
# ----------------------------
bronze_df = spark.sql("""
SELECT *
FROM flight_catalog.bronze.flights
""")


# ----------------------------
# Data Cleaning
# ----------------------------
silver_df = (
    bronze_df

    # Remove records without position
    .filter(col("longitude").isNotNull())
    .filter(col("latitude").isNotNull())

    # Remove records without ICAO
    .filter(col("icao24").isNotNull())

    # Add derived columns
    .withColumn("velocity_kmh",
        when(col("velocity").isNotNull(),
             col("velocity") * 3.6).otherwise(None)
    )

    .withColumn("altitude_ft",
        when(col("geo_altitude").isNotNull(),
             col("geo_altitude") * 3.28084).otherwise(None)
    )

    # Add processing timestamp
    .withColumn("processed_time", current_timestamp())

    # Remove duplicates
    .dropDuplicates(["icao24", "last_contact"])
)


# ----------------------------
# Write to Iceberg Silver
# ----------------------------
(
    silver_df.writeTo("flight_catalog.silver.flights")
    .using("iceberg")
    .createOrReplace()
)


print("Silver transformation complete")


# ----------------------------
# Verify
# ----------------------------
spark.sql("""
SELECT COUNT(*)
FROM flight_catalog.silver.flights
""").show()

spark.sql("""
SELECT icao24, velocity, velocity_kmh, geo_altitude, altitude_ft
FROM flight_catalog.silver.flights
LIMIT 10
""").show(truncate=False)


spark.stop()