#!/bin/bash
#
# Script de tracking automático - roda dentro do container
# Processa múltiplos arquivos .blobs em PARALELO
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
MAX_PARALLEL="${MAX_PARALLEL:-4}"  # Máximo de processos em paralelo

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
log "Max parallel: ${MAX_PARALLEL}"

# Função para processar um vídeo (roda em background)
process_video() {
    local blobs_file="$1"
    local video_file="$2"
    local config_file="$3"
    local basename="$4"

    log "[${basename}] Iniciando processamento..."

    # Monta comando (caminhos absolutos reais)
    python3 src/tracking_deepsort.py \
        --detections "${blobs_file}" \
        --video-source "${video_file}" \
        ${config_file:+--config "${config_file}"} \
        --save-snapshots \
        --min-frames ${MIN_FRAMES} \
        2>&1 | sed "s/^/[${basename}] /"

    local exit_code=$?

    if [ $exit_code -eq 0 ]; then
        log "[${basename}] ✓ Processado com sucesso"
        # Marca como processado
        touch "${OUTPUT_DIR}/${basename}.done"
        return 0
    else
        log "[${basename}] ✗ Erro (exit code: ${exit_code})"
        return $exit_code
    fi
}

# Conta processos em background ativos
count_jobs() {
    jobs -r | wc -l
}

# Loop principal - processa arquivos continuamente
log "Iniciando modo watch..."

while true; do
    # Procura por arquivos .blobs não processados
    for blobs_path in "${DETECTIONS_DIR}"/*.blobs; do
        [ -e "${blobs_path}" ] || continue

        # Extrai nome base do arquivo
        basename=$(basename "${blobs_path}" .blobs)

        # Verifica se já foi processado
        if [ -f "${OUTPUT_DIR}/${basename}.done" ] || \
           [ -f "${OUTPUT_DIR}/${basename}_tracks.csv" ]; then
            continue  # Já processado
        fi

        # Verifica se já está sendo processado (job em background)
        if jobs -r | grep -q "${basename}"; then
            continue  # Já está rodando
        fi

        # Espera se já tem MAX_PARALLEL processos rodando
        while [ $(count_jobs) -ge ${MAX_PARALLEL} ]; do
            sleep 1
        done

        log "Encontrado arquivo não processado: ${basename}"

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

        # Lança processo em BACKGROUND
        process_video "${blobs_path}" "${video_path}" "${config_path}" "${basename}" &

        log "Processo ${basename} lançado em background (PID: $!)"
    done

    # Aguarda antes de próxima verificação
    active_jobs=$(count_jobs)
    log "Aguardando ${WATCH_INTERVAL}s... (${active_jobs} processos ativos)"
    sleep ${WATCH_INTERVAL}
done
