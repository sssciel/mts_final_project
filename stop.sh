#!/bin/bash

# =============================================================================
# Churn Prediction Service - Stop Script
# =============================================================================

echo "🛑 Stopping Churn Prediction Service..."

docker-compose down

echo ""
echo "✅ All services stopped."
echo ""
echo "To remove volumes (data), run:"
echo "  docker-compose down -v"
echo ""
