# Vehicle Tracking com DeepSORT

Sistema de rastreamento de veículos usando algoritmo DeepSORT para processar detecções YOLOv5 pré-computadas.

## Características

- ✅ Rastreamento multi-objeto com re-identificação
- ✅ Suporte a ROI poligonal customizada
- ✅ Detecção de direção de movimento
- ✅ Snapshot automático do melhor frame
- ✅ Geração de JSON no formato legado
- ✅ Execução em container Docker (CPU only)
- ✅ Otimizado para servidores sem GPU

## Requisitos

- Docker
- Docker Compose
- Arquivo `.blobs` com detecções (gerado pelo YOLOv5)

## Instalação

### 1. Build da Imagem Docker

```bash
docker-compose build
```

ou

```bash
docker build -t vehicle-tracking-deepsort:latest .
```

## Uso

### Via Docker Compose

Edite as variáveis de ambiente no `docker-compose.yml` ou crie um arquivo `.env`:

```bash
VIDEO_DIR=/caminho/para/videos
DETECTIONS_DIR=/caminho/para/detections
OUTPUT_DIR=/caminho/para/output
CONFIGS_DIR=/caminho/para/configs
```

Execute:

```bash
docker-compose run --rm tracking \
  --detections /data/detections/video.blobs \
  --video-source /data/videos/video.dav \
  --config /data/configs/video_config.json \
  --save-snapshots \
  --min-frames 5
```

### Via Docker Run

```bash
docker run --rm \
  -v /caminho/videos:/data/videos:ro \
  -v /caminho/detections:/data/detections:ro \
  -v /caminho/output:/data/output \
  -v /caminho/configs:/data/configs \
  vehicle-tracking-deepsort:latest \
  --detections /data/detections/video.blobs \
  --video-source /data/videos/video.dav \
  --config /data/configs/video_config.json \
  --save-snapshots \
  --min-frames 5
```

## Parâmetros

| Parâmetro | Descrição | Obrigatório |
|-----------|-----------|-------------|
| `--detections` | Arquivo .blobs com detecções | Sim |
| `--video-source` | Vídeo original (para snapshots) | Sim (se --save-snapshots) |
| `--config` | Arquivo JSON de configuração | Não |
| `--min-frames` | Duração mínima do track | Não (padrão: 3) |
| `--save-snapshots` | Salvar imagens dos tracks | Não |
| `--direction-filter` | Filtrar por direção (both/left-to-right/right-to-left) | Não |
| `--margin` | Margem padrão em pixels | Não (padrão: 100) |
| `--roi-polygon` | Polígono ROI como JSON | Não |

## Arquivo de Configuração

Exemplo de `video_config.json`:

```json
{
  "video_file": "video.dav",
  "video_path": "85/01/video.dav",
  "frame_width": 704,
  "frame_height": 576,
  "roi_polygon": [[100, 200], [600, 200], [600, 400], [100, 400]],
  "direction_mapping": {
    "left_to_right": "AB",
    "right_to_left": "BA"
  },
  "direction_filter": "both"
}
```

## Saídas

### 1. Arquivo CSV
`video_tracks.csv` com informações de cada track:
- track_id, class_id, best_frame, bbox, confidence, direction, duração

### 2. Snapshots
Salvos em `{video_dir}/fotos/{video_name}/`:
- `track_0001_frame_000150_cls_4.jpg`

### 3. JSON Legado
`{video_name}.json` compatível com sistema legado

## Exemplo Completo

```bash
# 1. Build da imagem
docker-compose build

# 2. Processar vídeo
docker-compose run --rm tracking \
  --detections /data/detections/blob29.blobs \
  --video-source /data/videos/85/01/blob29.dav \
  --config /data/configs/blob29_config.json \
  --save-snapshots \
  --min-frames 5 \
  --direction-filter both

# 3. Resultados em /data/output/
```

## Desenvolvimento

Para rodar sem Docker:

```bash
# Instalar dependências
pip install -r requirements.txt

# Executar
python src/tracking_deepsort.py \
  --detections video.blobs \
  --video-source video.dav \
  --save-snapshots
```

## Documentação Técnica

Veja [docs/TRACKING_SYSTEM.md](docs/TRACKING_SYSTEM.md) para detalhes sobre:
- Arquitetura do sistema
- Algoritmos de tracking
- Re-identificação após oclusão
- Troubleshooting

## Autor

**Raniere Machado**
raniere@dba.eng.br
DBA Engenharia

## Licença

Proprietário - DBA Engenharia
