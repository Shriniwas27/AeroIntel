# ingestion.py

import requests
from datetime import datetime, UTC

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    DoubleType,
    BooleanType,
    TimestampType,
)

# ----------------------------
# CONFIG
# ----------------------------

OPEN_SKY_URL = "https://opensky-network.org/api/states/all"

ICEBERG_CATALOG = "flight_catalog"
ICEBERG_NAMESPACE = "bronze"
ICEBERG_TABLE = "flights"

WAREHOUSE_PATH = "/home/shriniwas/flight_project/warehouse"


# ----------------------------
# Spark Session
# ----------------------------

def create_spark():

    spark = (
        SparkSession.builder
        .appName("FlightIngestion")

        .config(
            f"spark.sql.catalog.{ICEBERG_CATALOG}",
            "org.apache.iceberg.spark.SparkCatalog"
        )

        .config(
            f"spark.sql.catalog.{ICEBERG_CATALOG}.type",
            "hadoop"
        )

        .config(
            f"spark.sql.catalog.{ICEBERG_CATALOG}.warehouse",
            WAREHOUSE_PATH
        )

        .config(
            "spark.jars.packages",
            "org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.10.1"
        )

        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark


# ----------------------------
# Safe converters
# ----------------------------

def to_str(v):
    if v is None:
        return None
    return str(v).strip()


def to_int(v):
    if v is None:
        return None
    return int(v)


def to_float(v):
    if v is None:
        return None
    return float(v)


def to_bool(v):
    if v is None:
        return None
    return bool(v)


# ----------------------------
# Safe getter (CRITICAL)
# ----------------------------

def get_field(state, index, converter):

    try:

        if index >= len(state):
            return None

        value = state[index]

        if value is None:
            return None

        return converter(value)

    except:
        return None


# ----------------------------
# Fetch OpenSky Data
# ----------------------------

def fetch_opensky():

    print("Fetching OpenSky data...")

    response = requests.get(OPEN_SKY_URL, timeout=30)

    response.raise_for_status()

    data = response.json()

    states = data.get("states", [])

    print(f"Records fetched: {len(states)}")

    return states


# ----------------------------
# Convert states → rows
# ----------------------------

def convert_to_rows(states):

    ingestion_time = datetime.now(UTC)

    rows = []

    for state in states:

        row = (

            get_field(state, 0, to_str),     # icao24
            get_field(state, 1, to_str),     # callsign
            get_field(state, 2, to_str),     # origin_country

            get_field(state, 3, to_int),     # time_position
            get_field(state, 4, to_int),     # last_contact

            get_field(state, 5, to_float),   # longitude
            get_field(state, 6, to_float),   # latitude
            get_field(state, 7, to_float),   # baro_altitude

            get_field(state, 8, to_bool),    # on_ground

            get_field(state, 9, to_float),   # velocity
            get_field(state, 10, to_float),  # true_track
            get_field(state, 11, to_float),  # vertical_rate

            get_field(state, 13, to_float),  # geo_altitude

            get_field(state, 14, to_str),    # squawk
            get_field(state, 15, to_bool),   # spi

            get_field(state, 16, to_int),    # position_source
            get_field(state, 17, to_int),    # category

            ingestion_time
        )

        rows.append(row)

    return rows


# ----------------------------
# Schema
# ----------------------------

def create_schema():

    return StructType([

        StructField("icao24", StringType(), True),
        StructField("callsign", StringType(), True),
        StructField("origin_country", StringType(), True),

        StructField("time_position", IntegerType(), True),
        StructField("last_contact", IntegerType(), True),

        StructField("longitude", DoubleType(), True),
        StructField("latitude", DoubleType(), True),
        StructField("baro_altitude", DoubleType(), True),

        StructField("on_ground", BooleanType(), True),

        StructField("velocity", DoubleType(), True),
        StructField("true_track", DoubleType(), True),
        StructField("vertical_rate", DoubleType(), True),

        StructField("geo_altitude", DoubleType(), True),

        StructField("squawk", StringType(), True),
        StructField("spi", BooleanType(), True),

        StructField("position_source", IntegerType(), True),
        StructField("category", IntegerType(), True),

        StructField("ingestion_time", TimestampType(), True)

    ])


# ----------------------------
# Ensure namespace and table
# ----------------------------

def ensure_namespace_and_table(spark):

    spark.sql(
        f"CREATE NAMESPACE IF NOT EXISTS {ICEBERG_CATALOG}.{ICEBERG_NAMESPACE}"
    )

    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS
        {ICEBERG_CATALOG}.{ICEBERG_NAMESPACE}.{ICEBERG_TABLE}
        (
            icao24 STRING,
            callsign STRING,
            origin_country STRING,

            time_position INT,
            last_contact INT,

            longitude DOUBLE,
            latitude DOUBLE,
            baro_altitude DOUBLE,

            on_ground BOOLEAN,

            velocity DOUBLE,
            true_track DOUBLE,
            vertical_rate DOUBLE,

            geo_altitude DOUBLE,

            squawk STRING,
            spi BOOLEAN,

            position_source INT,
            category INT,

            ingestion_time TIMESTAMP
        )
        USING iceberg
    """)


# ----------------------------
# Write to Iceberg
# ----------------------------

def write_to_iceberg(spark, rows):

    schema = create_schema()

    df = spark.createDataFrame(rows, schema)

    print("Writing to Bronze Iceberg table...")

    df.writeTo(
        f"{ICEBERG_CATALOG}.{ICEBERG_NAMESPACE}.{ICEBERG_TABLE}"
    ).append()

    print("Ingestion complete")


# ----------------------------
# Main
# ----------------------------

def main():

    spark = create_spark()

    ensure_namespace_and_table(spark)

    states = fetch_opensky()

    rows = convert_to_rows(states)

    write_to_iceberg(spark, rows)


# ----------------------------

if __name__ == "__main__":
    main()