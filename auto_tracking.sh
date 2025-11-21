#!/bin/bash
#
# Script de tracking automático - roda dentro do container
# Processa continuamente arquivos .blobs que aparecem no diretório
#

set -e

# Diretório base (mesmo caminho do host)
BASE_DIR="${BASE_DIR:-/nfs/hot}"
DETECTIONS_DIR="${BASE_DIR}/detections"
VIDEOS_DIR="${BASE_DIR}/videos"
OUTPUT_DIR="${BASE_DIR}/output"
CONFIGS_DIR="${BASE_DIR}/configs"

# Configurações
MIN_FRAMES="${MIN_FRAMES:-5}"
WATCH_INTERVAL="${WATCH_INTERVAL:-30}"

# Função de log
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

log "=== Iniciando sistema de tracking automático ==="
log "Base: ${BASE_DIR}"
log "Detections: ${DETECTIONS_DIR}"
log "Videos: ${VIDEOS_DIR}"
log "Output: ${OUTPUT_DIR}"
log "Configs: ${CONFIGS_DIR}"
log "Watch interval: ${WATCH_INTERVAL}s"

# Função para processar um vídeo
process_video() {
    local blobs_file="$1"
    local video_file="$2"
    local config_file="$3"
    local basename="$4"

    log ">>> Processando: ${basename}"

    # Monta comando (caminhos absolutos reais)
    python3 src/tracking_deepsort.py \
        --detections "${blobs_file}" \
        --video-source "${video_file}" \
        ${config_file:+--config "${config_file}"} \
        --save-snapshots \
        --min-frames ${MIN_FRAMES}

    local exit_code=$?

    if [ $exit_code -eq 0 ]; then
        log "✓ ${basename} processado com sucesso"

        # Marca como processado (cria arquivo .done)
        touch "${OUTPUT_DIR}/${basename}.done"

        return 0
    else
        log "✗ Erro ao processar ${basename} (exit code: ${exit_code})"
        return $exit_code
    fi
}

# Loop principal - processa arquivos continuamente
log "Iniciando modo watch..."

# Timeout para locks órfãos (em segundos)
LOCK_TIMEOUT=3600  # 1 hora

while true; do
    # Limpa locks órfãos (mais antigos que LOCK_TIMEOUT)
    find "${OUTPUT_DIR}" -maxdepth 1 -name "*.lock" -type d -mmin +$((LOCK_TIMEOUT / 60)) -exec rmdir {} \; 2>/dev/null || true

    # Procura por arquivos .blobs não processados
    processed=0

    for blobs_path in "${DETECTIONS_DIR}"/*.blobs; do
        [ -e "${blobs_path}" ] || continue

        # Extrai nome base do arquivo
        basename=$(basename "${blobs_path}" .blobs)

        # Verifica se já foi processado
        if [ -f "${OUTPUT_DIR}/${basename}.done" ] || \
           [ -f "${OUTPUT_DIR}/${basename}_tracks.csv" ]; then
            continue  # Já processado
        fi

        # Tenta adquirir lock (mkdir é atômico)
        lock_dir="${OUTPUT_DIR}/${basename}.lock"
        if ! mkdir "${lock_dir}" 2>/dev/null; then
            # Outra instância já está processando este arquivo
            continue
        fi

        # Garantir limpeza do lock em caso de erro
        trap "rmdir '${lock_dir}' 2>/dev/null || true" EXIT INT TERM

        log "Encontrado arquivo não processado: ${basename} (lock adquirido)"

        # Procura vídeo correspondente
        video_path=""
        for ext in dav DAV mp4 MP4 avi AVI mkv MKV mov MOV; do
            candidate="${VIDEOS_DIR}/${basename}.${ext}"
            if [ -f "${candidate}" ]; then
                video_path="${candidate}"
                break
            fi

            # Tenta buscar em subdiretórios (padrão 85/01/blob29.dav)
            for subdir in "${VIDEOS_DIR}"/*/*/; do
                candidate="${subdir}${basename}.${ext}"
                if [ -f "${candidate}" ]; then
                    video_path="${candidate}"
                    break 2
                fi
            done
        done

        if [ -z "${video_path}" ]; then
            log "⚠ Vídeo não encontrado para ${basename}, aguardando..."
            continue
        fi

        # Procura arquivo de configuração
        config_path=""
        if [ -f "${CONFIGS_DIR}/${basename}_config.json" ]; then
            config_path="${CONFIGS_DIR}/${basename}_config.json"
        fi

        # Processa vídeo (usa caminhos absolutos reais)
        if process_video "${blobs_path}" "${video_path}" "${config_path}" "${basename}"; then
            processed=$((processed + 1))
        fi

        # Libera lock (sucesso ou falha)
        rmdir "${lock_dir}" 2>/dev/null || true
    done

    if [ $processed -eq 0 ]; then
        log "Nenhum arquivo novo. Aguardando ${WATCH_INTERVAL}s..."
        sleep ${WATCH_INTERVAL}
    fi
done
