from pyspark.sql import SparkSession
import matplotlib.pyplot as plt
import pandas as pd
import config


# ----------------------------
# Create Spark Session
# ----------------------------
spark = SparkSession.builder \
    .appName("Flight Data Analysis") \
    .master("local[*]") \
    .config(
        "spark.jars.packages",
        "org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.10.1"
    ) \
    .config(
        f"spark.sql.catalog.{config.CATALOG_NAME}",
        "org.apache.iceberg.spark.SparkCatalog"
    ) \
    .config(
        f"spark.sql.catalog.{config.CATALOG_NAME}.type",
        "hadoop"
    ) \
    .config(
        f"spark.sql.catalog.{config.CATALOG_NAME}.warehouse",
        config.WAREHOUSE_PATH
    ) \
    .getOrCreate()


print("\n=== Loading Gold Tables ===")

flights_country_df = spark.read.table(
    f"{config.CATALOG_NAME}.gold.flights_by_country"
)

active_aircraft_df = spark.read.table(
    f"{config.CATALOG_NAME}.gold.active_aircraft"
)


# ----------------------------
# Show schemas
# ----------------------------

print("\n=== Schema: Flights by Country ===")
flights_country_df.printSchema()

print("\n=== Schema: Active Aircraft ===")
active_aircraft_df.printSchema()


# ----------------------------
# Show sample data
# ----------------------------

print("\n=== Sample: Flights by Country ===")
flights_country_df.show(10, truncate=False)

print("\n=== Active Aircraft Count ===")
active_aircraft_df.show()


# ----------------------------
# Analysis 1: Top Countries by Flights
# ----------------------------

print("\n=== Top 10 Countries by Flights ===")

top_countries = flights_country_df.orderBy(
    "total_flights",
    ascending=False
).limit(10)

top_countries.show(truncate=False)


# ----------------------------
# Analysis 2: Fastest countries (avg velocity)
# ----------------------------

print("\n=== Top 10 Fastest Countries ===")

fastest_countries = flights_country_df.orderBy(
    "avg_velocity_kmh",
    ascending=False
).limit(10)

fastest_countries.show(truncate=False)


# ----------------------------
# Analysis 3: Highest altitude countries
# ----------------------------

print("\n=== Top 10 Highest Altitude Countries ===")

highest_altitude = flights_country_df.orderBy(
    "max_altitude_ft",
    ascending=False
).limit(10)

highest_altitude.show(truncate=False)


# ----------------------------
# Convert to Pandas for plotting
# ----------------------------

print("\n=== Converting to Pandas for visualization ===")

pdf = flights_country_df.toPandas()


# ----------------------------
# Plot 1: Flights per country
# ----------------------------

pdf_top = pdf.sort_values(
    "total_flights",
    ascending=False
).head(10)

plt.figure()
pdf_top.plot(
    x="origin_country",
    y="total_flights",
    kind="bar",
    legend=False,
    title="Top 10 Countries by Total Flights"
)

plt.xlabel("Country")
plt.ylabel("Total Flights")
plt.tight_layout()
plt.show()


# ----------------------------
# Plot 2: Average velocity
# ----------------------------

pdf_speed = pdf.sort_values(
    "avg_velocity_kmh",
    ascending=False
).head(10)

plt.figure()
pdf_speed.plot(
    x="origin_country",
    y="avg_velocity_kmh",
    kind="bar",
    legend=False,
    title="Top 10 Countries by Average Flight Speed"
)

plt.xlabel("Country")
plt.ylabel("Avg Speed (km/h)")
plt.tight_layout()
plt.show()


# ----------------------------
# Plot 3: Max altitude
# ----------------------------

pdf_alt = pdf.sort_values(
    "max_altitude_ft",
    ascending=False
).head(10)

plt.figure()
pdf_alt.plot(
    x="origin_country",
    y="max_altitude_ft",
    kind="bar",
    legend=False,
    title="Top 10 Countries by Maximum Altitude"
)

plt.xlabel("Country")
plt.ylabel("Max Altitude (ft)")
plt.tight_layout()
plt.show()


# ----------------------------
# Active aircraft analysis
# ----------------------------

active_pdf = active_aircraft_df.toPandas()

print("\n=== Active Aircraft Summary ===")
print(active_pdf)


# ----------------------------
# Stop Spark
# ----------------------------

spark.stop()

print("\n=== Analysis Complete ===")