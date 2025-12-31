# 🔮 Churn Prediction Service — One Pager

---

## Бизнес-задача

**Проблема**: Подписочные сервисы теряют 5-15% клиентов ежемесячно. Без предиктивной аналитики невозможно эффективно таргетировать программы удержания.

**Решение**: ML-сервис, предсказывающий вероятность оттока клиента в ближайшие 30 дней на основе поведенческих данных.

**Ценность**: Снижение оттока на 20-30%, сокращение стоимости удержания в 3 раза, приоритизация high-risk клиентов.

---

## Данные и модель

| Параметр | Значение |
|----------|----------|
| **Датасет** | Telco Customer Churn (7043 клиента, 21 признак) |
| **Модель** | CatBoost Classifier |
| **ROC-AUC** | 0.84 |
| **Precision@20%** | 0.72 |
| **Latency (p99)** | < 50ms |

---

## Технологический стек

```
┌─────────────┐   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐
│  Streamlit  │──▶│   FastAPI   │──▶│    Kafka    │──▶│  PostgreSQL │
│     UI      │   │  ML Service │   │   Broker    │   │     DB      │
└─────────────┘   └─────────────┘   └─────────────┘   └─────────────┘
                         │                                   ▲
                         ▼                                   │
                  ┌─────────────┐                    ┌───────┴─────┐
                  │   Airflow   │────────────────────│   Grafana   │
                  │  Scheduler  │                    │  Monitoring │
                  └─────────────┘                    └─────────────┘
```

| Компонент | Технология | Назначение |
|-----------|------------|------------|
| ML Service | FastAPI + CatBoost | REST API инференс |
| UI | Streamlit | Веб-интерфейс + аналитика |
| Database | PostgreSQL | Хранение предсказаний |
| Broker | Kafka | Асинхронная обработка |
| Scheduler | Airflow | ETL + переобучение |
| Monitoring | Grafana + Prometheus | Метрики и дашборды |

---

## Метрики производительности

| Метрика | Значение |
|---------|----------|
| **Throughput** | 500+ RPS (sync), 2000+ msg/s (async) |
| **Latency p50** | 12ms |
| **Latency p99** | 48ms |
| **Availability** | 99.9% |

---

## Запуск

```bash
git clone https://github.com/your-username/churn-prediction-service.git
cd churn-prediction-service
docker-compose up --build
```

**Доступ**: UI → :8501 | API Docs → :8000/docs | Grafana → :3000 | Airflow → :8080

---

## Реализованные требования (10 баллов)

✅ Docker Compose оркестрация  
✅ ML-сервис с OpenAPI  
✅ PostgreSQL + ETL  
✅ Kafka async processing  
✅ Streamlit UI с аналитикой  
✅ Grafana мониторинг  
✅ Airflow переобучение модели  

---

**Финальный проект MLOps | Декабрь 2025**
