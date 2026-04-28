WAREHOUSE_PATH = "file:///home/shriniwas/flight_project/warehouse"

CATALOG_NAME = "flight_catalog"

# Bronze
BRONZE_TABLE = f"{CATALOG_NAME}.bronze.flights"

# Silver
SILVER_TABLE = f"{CATALOG_NAME}.silver.flights"

# Gold (ACTUAL tables created)
GOLD_TABLE_FLIGHTS_PER_COUNTRY = f"{CATALOG_NAME}.gold.flights_by_country"

GOLD_TABLE_ACTIVE_AIRCRAFT = f"{CATALOG_NAME}.gold.active_aircraft"

# OpenSky API
OPEN_SKY_URL = "https://opensky-network.org/api/states/all"

INGESTION_INTERVAL_SECONDS = 60