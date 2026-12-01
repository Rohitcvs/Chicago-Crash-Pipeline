FROM apache/airflow:3.3.2-python3.12

# Versions come from Airflow's constraints file for 3.3.2 / Python 3.12.
# Pinning apache-airflow too stops pip from silently upgrading or downgrading Airflow itself.
RUN pip install --no-cache-dir \
    "apache-airflow==3.3.2" \
    "apache-airflow-providers-docker==4.5.9" \
    "requests==2.34.2"
