"""
Configuration file for Database and Model Parameters
"""

# Database Credentials
DB_CONFIG = {
    'host': 'revival365ai-db.chisukc6ague.ap-south-1.rds.amazonaws.com',
    'port': 3306,
    'database': 'revival',
    'user': 'admin',
    'password': 'MvqHf1QnpP1F1UqT57Pr'
}

# BP Validity Thresholds (mmHg)
MIN_SYS, MAX_SYS = 70, 250
MIN_DIA, MAX_DIA = 40, 150

# Anomaly Detection Settings
ANOMALY_STD_THRESHOLD = 3   # Standard Deviations for outliers