#!/usr/bin/env bash
set -e

mkdir -p output

ENV_FLAG=""
if [ -f .env ]; then
  ENV_FLAG="--env-file .env"
fi

docker run --rm \
  -v "$(pwd):/workspace:ro" \
  -v "$(pwd)/output:/output" \
  $ENV_FLAG \
  nitaanth11/sentinelai:latest "$@"

