#!/bin/bash

# =============================================================================
# Churn Prediction Service - Quick Start Script
# =============================================================================

set -e

echo "🔮 Churn Prediction Service - Starting..."
echo "============================================="

# Check Docker
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Please install Docker first."
    exit 1
fi

if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null; then
    echo "❌ Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

echo "✅ Docker and Docker Compose found"

# Check if docker daemon is running
if ! docker info &> /dev/null; then
    echo "❌ Docker daemon is not running. Please start Docker."
    exit 1
fi

echo "✅ Docker daemon is running"

# Build and start services
echo ""
echo "🚀 Building and starting services..."
echo "This may take a few minutes on first run..."
echo ""

docker-compose up --build -d

echo ""
echo "⏳ Waiting for services to be healthy..."
sleep 30

# Check service status
echo ""
echo "📊 Service Status:"
echo "==================="
docker-compose ps

echo ""
echo "============================================="
echo "🎉 Churn Prediction Service is running!"
echo "============================================="
echo ""
echo "📌 Access Points:"
echo "  • Streamlit UI:    http://localhost:8501"
echo "  • FastAPI Docs:    http://localhost:8000/docs"
echo "  • Airflow:         http://localhost:8080  (airflow/airflow)"
echo "  • Grafana:         http://localhost:3000  (admin/admin)"
echo "  • Kafka UI:        http://localhost:8082"
echo "  • Prometheus:      http://localhost:9090"
echo ""
echo "📝 Useful Commands:"
echo "  • View logs:       docker-compose logs -f"
echo "  • Stop services:   docker-compose down"
echo "  • Restart:         docker-compose restart"
echo ""
