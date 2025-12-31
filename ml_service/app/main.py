"""
FastAPI application for Churn Prediction Service.
"""
import os
import uuid
import time
import json
import logging
from datetime import datetime
from typing import List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
from sqlalchemy.orm import Session

from app.schemas import (
    CustomerFeatures, PredictionResponse, BatchPredictionRequest,
    BatchPredictionResponse, AsyncPredictionRequest, AsyncPredictionResponse,
    HealthResponse, ModelInfoResponse, ReloadModelResponse
)
from app.model import model
from app.database import get_db, init_db, Prediction, ServiceLogs, check_db_connection
from app.kafka_utils import kafka_service

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "message": "%(message)s", "logger": "%(name)s"}'
)
logger = logging.getLogger(__name__)

# Prometheus metrics
PREDICTIONS_TOTAL = Counter(
    'predictions_total', 
    'Total number of predictions',
    ['risk_level', 'source']
)
PREDICTION_LATENCY = Histogram(
    'prediction_latency_seconds',
    'Prediction latency in seconds',
    buckets=[0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0]
)
REQUEST_COUNT = Counter(
    'http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint', 'status']
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup
    logger.info("Starting Churn Prediction Service...")
    try:
        init_db()
        logger.info("Database initialized")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Churn Prediction Service...")
    kafka_service.close()


# Create FastAPI app
app = FastAPI(
    title="Churn Prediction Service",
    description="""
    ## 🔮 ML-сервис для прогнозирования оттока пользователей
    
    Этот сервис использует машинное обучение для предсказания вероятности 
    оттока клиентов подписочного сервиса.
    
    ### Возможности:
    - **Синхронный инференс**: мгновенное предсказание для одного клиента
    - **Batch-инференс**: обработка множества клиентов одним запросом
    - **Асинхронный инференс**: обработка через Kafka для высоких нагрузок
    - **Hot-reload модели**: обновление модели без перезапуска сервиса
    
    ### Риск-уровни:
    - 🟢 **low** (< 30%): низкий риск оттока
    - 🟡 **medium** (30-70%): средний риск, требует внимания
    - 🔴 **high** (> 70%): высокий риск, требует срочных действий
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def log_prediction(
    db: Session,
    prediction_id: str,
    customer_id: str,
    probability: float,
    prediction: bool,
    risk_level: str,
    features: dict,
    source: str = "api"
):
    """Log prediction to database."""
    try:
        pred_record = Prediction(
            prediction_id=prediction_id,
            customer_id=customer_id,
            churn_probability=probability,
            churn_prediction=prediction,
            risk_level=risk_level,
            model_version=model.version,
            features_json=json.dumps(features),
            source=source
        )
        db.add(pred_record)
        db.commit()
    except Exception as e:
        logger.error(f"Failed to log prediction: {e}")
        db.rollback()


def log_request(db: Session, endpoint: str, latency_ms: float, status_code: int):
    """Log request to database."""
    try:
        log_record = ServiceLogs(
            level="INFO",
            message=f"Request to {endpoint}",
            endpoint=endpoint,
            latency_ms=latency_ms,
            status_code=status_code
        )
        db.add(log_record)
        db.commit()
    except Exception:
        db.rollback()


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with service info."""
    return {
        "service": "Churn Prediction Service",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check service health status."""
    return HealthResponse(
        status="healthy",
        model_loaded=model.is_loaded,
        database_connected=check_db_connection(),
        kafka_connected=kafka_service.is_connected(),
        version="1.0.0"
    )


@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info():
    """Get current model information."""
    info = model.info
    return ModelInfoResponse(
        model_name=info["model_name"],
        model_version=info["model_version"],
        trained_at=datetime.fromisoformat(info["trained_at"]) if info["trained_at"] else datetime.utcnow(),
        features_count=info["features_count"],
        roc_auc=info["roc_auc"],
        pr_auc=info["pr_auc"],
        threshold=info["threshold"]
    )


@app.post("/model/reload", response_model=ReloadModelResponse, tags=["Model"])
async def reload_model():
    """
    Reload model from disk (hot-reload).
    
    This allows updating the model without restarting the service.
    """
    try:
        old_version, new_version = model.reload()
        return ReloadModelResponse(
            status="success",
            old_version=old_version,
            new_version=new_version,
            message=f"Model reloaded successfully from {old_version} to {new_version}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reload model: {str(e)}")


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict(
    customer: CustomerFeatures,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """
    Make a churn prediction for a single customer.
    
    Returns the probability of churn and risk level.
    """
    start_time = time.time()
    prediction_id = f"pred_{uuid.uuid4().hex[:12]}"
    
    try:
        # Convert to dict and make prediction
        features = customer.model_dump()
        probability, churn_pred, risk_level = model.predict(features)
        
        # Calculate latency
        latency = time.time() - start_time
        PREDICTION_LATENCY.observe(latency)
        PREDICTIONS_TOTAL.labels(risk_level=risk_level, source="sync").inc()
        REQUEST_COUNT.labels(method="POST", endpoint="/predict", status="200").inc()
        
        # Log to database in background
        background_tasks.add_task(
            log_prediction, db, prediction_id, customer.customer_id,
            probability, churn_pred, risk_level, features, "api"
        )
        background_tasks.add_task(
            log_request, db, "/predict", latency * 1000, 200
        )
        
        return PredictionResponse(
            customer_id=customer.customer_id,
            churn_probability=round(probability, 4),
            churn_prediction=churn_pred,
            risk_level=risk_level,
            prediction_id=prediction_id,
            model_version=model.version,
            timestamp=datetime.utcnow()
        )
        
    except Exception as e:
        REQUEST_COUNT.labels(method="POST", endpoint="/predict", status="500").inc()
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
async def predict_batch(
    request: BatchPredictionRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """
    Make churn predictions for multiple customers.
    
    Useful for batch scoring operations.
    """
    start_time = time.time()
    predictions = []
    high_risk_count = 0
    
    try:
        for customer in request.customers:
            prediction_id = f"pred_{uuid.uuid4().hex[:12]}"
            features = customer.model_dump()
            probability, churn_pred, risk_level = model.predict(features)
            
            if risk_level == "high":
                high_risk_count += 1
            
            PREDICTIONS_TOTAL.labels(risk_level=risk_level, source="batch").inc()
            
            # Log prediction
            background_tasks.add_task(
                log_prediction, db, prediction_id, customer.customer_id,
                probability, churn_pred, risk_level, features, "batch"
            )
            
            predictions.append(PredictionResponse(
                customer_id=customer.customer_id,
                churn_probability=round(probability, 4),
                churn_prediction=churn_pred,
                risk_level=risk_level,
                prediction_id=prediction_id,
                model_version=model.version,
                timestamp=datetime.utcnow()
            ))
        
        processing_time = (time.time() - start_time) * 1000
        REQUEST_COUNT.labels(method="POST", endpoint="/predict/batch", status="200").inc()
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_count=len(predictions),
            high_risk_count=high_risk_count,
            processing_time_ms=round(processing_time, 2)
        )
        
    except Exception as e:
        REQUEST_COUNT.labels(method="POST", endpoint="/predict/batch", status="500").inc()
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/async", response_model=AsyncPredictionResponse, tags=["Predictions"])
async def predict_async(request: AsyncPredictionRequest):
    """
    Submit a prediction request for async processing via Kafka.
    
    The result will be available in the predictions database or via callback.
    """
    request_id = f"async_{uuid.uuid4().hex[:12]}"
    
    try:
        data = {
            "customer": request.customer.model_dump(),
            "callback_url": request.callback_url,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        success = kafka_service.send_prediction_request(request_id, data)
        
        if not success:
            raise HTTPException(
                status_code=503,
                detail="Kafka service unavailable. Use sync /predict endpoint instead."
            )
        
        REQUEST_COUNT.labels(method="POST", endpoint="/predict/async", status="202").inc()
        
        return AsyncPredictionResponse(
            request_id=request_id,
            status="queued",
            message="Prediction request queued for processing"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        REQUEST_COUNT.labels(method="POST", endpoint="/predict/async", status="500").inc()
        logger.error(f"Async prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/predictions/history", tags=["History"])
async def get_prediction_history(
    limit: int = 100,
    customer_id: str = None,
    risk_level: str = None,
    db: Session = Depends(get_db)
):
    """Get prediction history from database."""
    try:
        query = db.query(Prediction).order_by(Prediction.created_at.desc())
        
        if customer_id:
            query = query.filter(Prediction.customer_id == customer_id)
        if risk_level:
            query = query.filter(Prediction.risk_level == risk_level)
        
        predictions = query.limit(limit).all()
        
        return {
            "count": len(predictions),
            "predictions": [
                {
                    "prediction_id": p.prediction_id,
                    "customer_id": p.customer_id,
                    "churn_probability": p.churn_probability,
                    "churn_prediction": p.churn_prediction,
                    "risk_level": p.risk_level,
                    "model_version": p.model_version,
                    "source": p.source,
                    "created_at": p.created_at.isoformat()
                }
                for p in predictions
            ]
        }
    except Exception as e:
        logger.error(f"Error fetching history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/predictions/stats", tags=["Analytics"])
async def get_prediction_stats(db: Session = Depends(get_db)):
    """Get prediction statistics."""
    try:
        from sqlalchemy import func
        
        total = db.query(func.count(Prediction.id)).scalar() or 0
        
        risk_distribution = db.query(
            Prediction.risk_level,
            func.count(Prediction.id)
        ).group_by(Prediction.risk_level).all()
        
        avg_probability = db.query(
            func.avg(Prediction.churn_probability)
        ).scalar() or 0
        
        churn_rate = db.query(
            func.avg(func.cast(Prediction.churn_prediction, Float))
        ).scalar() or 0
        
        return {
            "total_predictions": total,
            "average_churn_probability": round(float(avg_probability), 4),
            "predicted_churn_rate": round(float(churn_rate), 4),
            "risk_distribution": {r[0]: r[1] for r in risk_distribution}
        }
    except Exception as e:
        logger.error(f"Error calculating stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Import Float for stats query
from sqlalchemy import Float
