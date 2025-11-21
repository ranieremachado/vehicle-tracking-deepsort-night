#!/bin/bash
# Script helper para executar tracking via Docker

set -e

# Configurações padrão
VIDEO_DIR="${VIDEO_DIR:-/Users/rsm/dba}"
DETECTIONS_DIR="${DETECTIONS_DIR:-./detections}"
OUTPUT_DIR="${OUTPUT_DIR:-./output}"
CONFIGS_DIR="${CONFIGS_DIR:-./configs}"

# Ajuda
if [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    echo "Uso: $0 [opções]"
    echo ""
    echo "Variáveis de ambiente:"
    echo "  VIDEO_DIR       - Diretório com vídeos (padrão: /Users/rsm/dba)"
    echo "  DETECTIONS_DIR  - Diretório com .blobs (padrão: ./detections)"
    echo "  OUTPUT_DIR      - Diretório de saída (padrão: ./output)"
    echo "  CONFIGS_DIR     - Diretório com configs (padrão: ./configs)"
    echo ""
    echo "Exemplo:"
    echo "  $0 --detections /data/detections/video.blobs --video-source /data/videos/video.dav --save-snapshots"
    exit 0
fi

# Executa tracking
docker run --rm \
  -v "${VIDEO_DIR}":/data/videos:ro \
  -v "${DETECTIONS_DIR}":/data/detections:ro \
  -v "${OUTPUT_DIR}":/data/output \
  -v "${CONFIGS_DIR}":/data/configs \
  vehicle-tracking-deepsort:latest \
  "$@"
