#!/bin/bash
# Script helper para executar tracking via Docker

set -e

# Configuração padrão
BASE_DIR="${BASE_DIR:-/nfs/hot}"

# Ajuda
if [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    echo "Uso: $0 [opções para tracking_deepsort.py]"
    echo ""
    echo "Variáveis de ambiente:"
    echo "  BASE_DIR  - Diretório base (padrão: /nfs/hot)"
    echo ""
    echo "Exemplo:"
    echo "  $0 --detections /nfs/hot/detections/video.blobs \\"
    echo "     --video-source /nfs/hot/videos/video.dav \\"
    echo "     --save-snapshots"
    exit 0
fi

# Executa tracking (monta /nfs/hot com mesmo caminho)
docker run --rm \
  -v "${BASE_DIR}:${BASE_DIR}" \
  vehicle-tracking-deepsort:latest \
  python3 src/tracking_deepsort.py \
  "$@"
