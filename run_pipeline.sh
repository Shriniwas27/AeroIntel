#!/bin/bash

# ----------------------------
# Flight Pipeline Runner
# Called by cron every minute
# ----------------------------
#!/bin/bash

# Activate virtualenv
source /home/shriniwas/flight_project/venv/bin/activate

export PATH="/home/shriniwas/flight_project/venv/bin:$PATH"
PROJECT_DIR="/home/shriniwas/flight_project"
LOG_FILE="$PROJECT_DIR/pipeline.log"
PACKAGES="org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.10.1"

cd "$PROJECT_DIR" || exit 1

echo "======================================" >> "$LOG_FILE"
echo "Run: $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG_FILE"
echo "======================================" >> "$LOG_FILE"

run_script() {
    local script=$1
    echo "  ▶  Starting $script" >> "$LOG_FILE"

    spark-submit --packages "$PACKAGES" "$script" >> "$LOG_FILE" 2>&1

    if [ $? -eq 0 ]; then
        echo "  ✓  $script completed" >> "$LOG_FILE"
    else
        echo "  ✗  $script FAILED — aborting pipeline" >> "$LOG_FILE"
        exit 1
    fi
}

run_script "ingestion.py"
run_script "bronze_to_silver.py"
run_script "silver_to_gold.py"

echo "Pipeline complete ✓" >> "$LOG_FILE"
