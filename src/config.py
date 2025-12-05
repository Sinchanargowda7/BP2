"""
Configuration file for Database and Model Parameters
"""

# Database Credentials
# config.py
import os
from dotenv import load_dotenv

# This loads the variables from the .env file into the environment
load_dotenv()

# Now, we read the values. If the .env file is missing, these will be None.
DATABASE_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "dbname": os.getenv("DB_NAME")
}

# Example: accessing other params
MODEL_PARAM = os.getenv("MODEL_PARAM", "default_value_if_missing")

# BP Validity Thresholds (mmHg)
MIN_SYS, MAX_SYS = 70, 250
MIN_DIA, MAX_DIA = 40, 150

# Anomaly Detection Settings
ANOMALY_STD_THRESHOLD = 3   # Standard Deviations for outliers