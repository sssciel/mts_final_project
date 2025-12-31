#!/bin/bash

# =============================================================================
# Churn Prediction Service - Test Runner
# =============================================================================
# This script runs all tests for the Churn Prediction MLOps project.
# Usage: ./run_tests.sh [options]
# Options:
#   --quick     Run only quick tests (skip slow integration tests)
#   --verbose   Run with verbose output
#   --html      Generate HTML report
#   --coverage  Generate coverage report
# =============================================================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Project root directory
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TESTS_DIR="${PROJECT_DIR}/tests"

# Parse arguments
QUICK=false
VERBOSE=""
HTML=""
COVERAGE=""

for arg in "$@"; do
    case $arg in
        --quick)
            QUICK=true
            ;;
        --verbose|-v)
            VERBOSE="-v"
            ;;
        --html)
            HTML="--html=test_report.html --self-contained-html"
            ;;
        --coverage)
            COVERAGE="--cov=ml_service --cov-report=html --cov-report=term"
            ;;
    esac
done

echo -e "${BLUE}=============================================${NC}"
echo -e "${BLUE}   Churn Prediction Service - Test Suite    ${NC}"
echo -e "${BLUE}=============================================${NC}"
echo ""

# Check if services are running
echo -e "${YELLOW}Checking services availability...${NC}"

check_service() {
    local url=$1
    local name=$2
    if curl -s -o /dev/null -w "%{http_code}" "$url" | grep -q "200\|302"; then
        echo -e "  ${GREEN}✓${NC} $name is running"
        return 0
    else
        echo -e "  ${RED}✗${NC} $name is not running"
        return 1
    fi
}

SERVICES_OK=true
check_service "http://localhost:8000/health" "ML Service" || SERVICES_OK=false
check_service "http://localhost:8501" "Streamlit" || SERVICES_OK=false
check_service "http://localhost:3000" "Grafana" || SERVICES_OK=false
check_service "http://localhost:9090" "Prometheus" || SERVICES_OK=false
check_service "http://localhost:8080" "Airflow" || SERVICES_OK=false
check_service "http://localhost:8082" "Kafka UI" || SERVICES_OK=false

if [ "$SERVICES_OK" = false ]; then
    echo ""
    echo -e "${RED}Some services are not running!${NC}"
    echo -e "Please start services first with: ${YELLOW}docker-compose up -d${NC}"
    echo ""
    read -p "Do you want to continue anyway? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo ""
echo -e "${YELLOW}Installing test dependencies...${NC}"
pip install -q -r "${TESTS_DIR}/requirements.txt"

echo ""
echo -e "${YELLOW}Running tests...${NC}"
echo ""

# Build pytest command
PYTEST_CMD="pytest ${TESTS_DIR}"

if [ "$QUICK" = true ]; then
    PYTEST_CMD="${PYTEST_CMD} -m 'not slow'"
    echo -e "${BLUE}Running quick tests only...${NC}"
fi

PYTEST_CMD="${PYTEST_CMD} ${VERBOSE} ${HTML} ${COVERAGE}"

# Run tests
echo -e "${BLUE}Command: ${PYTEST_CMD}${NC}"
echo ""

eval $PYTEST_CMD

TEST_EXIT_CODE=$?

echo ""
echo -e "${BLUE}=============================================${NC}"
if [ $TEST_EXIT_CODE -eq 0 ]; then
    echo -e "${GREEN}   All tests passed! ✓${NC}"
else
    echo -e "${RED}   Some tests failed! ✗${NC}"
fi
echo -e "${BLUE}=============================================${NC}"

if [ -n "$HTML" ]; then
    echo -e "${YELLOW}HTML report generated: test_report.html${NC}"
fi

if [ -n "$COVERAGE" ]; then
    echo -e "${YELLOW}Coverage report generated in: htmlcov/${NC}"
fi

exit $TEST_EXIT_CODE
