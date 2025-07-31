#!/bin/bash
set -e

echo "[1/3] Building Docker image..."
docker-compose build

echo "[2/3] Starting container..."
docker-compose up
