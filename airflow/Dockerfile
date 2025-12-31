FROM apache/airflow:2.7.3-python3.11

USER root

RUN apt-get update && apt-get install -y \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

USER airflow

# Install packages - don't override sqlalchemy version, use the one bundled with Airflow
RUN pip install --no-cache-dir \
    catboost==1.2.2 \
    pandas==2.1.3 \
    numpy==1.26.2 \
    scikit-learn==1.3.2 \
    psycopg2-binary==2.9.9 \
    requests==2.31.0

COPY --chown=airflow:root dags/ /opt/airflow/dags/
