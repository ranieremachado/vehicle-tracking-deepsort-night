# Vehicle Tracking com DeepSORT

Sistema de rastreamento de veículos usando algoritmo DeepSORT para processar detecções YOLOv5 pré-computadas.

python src/captura_noturna.py --detections 000009.dav.blobs --video-source 000009.dav --view  --save-snapshots   --strip-x-min 320 --strip-x-max 400

## Características

- ✅ Rastreamento multi-objeto com re-identificação
- ✅ Suporte a ROI poligonal customizada
- ✅ Detecção de direção de movimento
- ✅ Snapshot automático do melhor frame
- ✅ Geração de JSON no formato legado
- ✅ Execução em container Docker (CPU only)
- ✅ Gerenciado por script externo (SSHFS)
- ✅ Otimizado para servidores sem GPU

## Arquitetura

```
┌─────────────────────────────────────────────────┐
│  Host: /nfs/hot (montado via SSHFS)            │
│  ├── sfw/pfcontrol/automatic/                  │
│  │   └── auto_tracking_volumetricas.sh         │ ← Gerenciador
│  ├── videos/                                    │
│  ├── detections/                                │
│  ├── output/                                    │
│  └── configs/                                   │
└─────────────────────────────────────────────────┘
                    ↓ monta no container
┌─────────────────────────────────────────────────┐
│  Container: vehicle-tracking-deepsort          │
│  - ENTRYPOINT: auto_tracking_volumetricas.sh   │
│  - Spawna múltiplos processos Python           │
│  - Processa .blobs em paralelo                 │
└─────────────────────────────────────────────────┘
```

**Fluxo:**
1. Container inicia e executa `/nfs/hot/sfw/pfcontrol/automatic/auto_tracking_volumetricas.sh`
2. Script gerencia processamento (spawna múltiplos processos Python)
3. Cada processo executa: `python3 /app/src/tracking_deepsort.py --detections ... --video-source ...`

## Instalação

### 1. Build da Imagem

```bash
cd /nfs/hot/sfw/pfcontrol/automatic/vehicle-tracking-deepsort
docker-compose build
```

### 2. Iniciar Container

```bash
docker-compose up -d
```

O container:
- Monta `/nfs/hot` com os mesmos caminhos
- Executa `auto_tracking_volumetricas.sh` (seu script de gerenciamento)
- Roda continuamente até ser parado

## Uso Manual (Processar 1 arquivo)

Se precisar processar um arquivo manualmente:

```bash
docker run --rm \
  -v /nfs/hot:/nfs/hot \
  vehicle-tracking-deepsort:latest \
  python3 /app/src/tracking_deepsort.py \
  --detections /nfs/hot/detections/blob29.blobs \
  --video-source /nfs/hot/videos/85/01/blob29.dav \
  --config /nfs/hot/configs/blob29_config.json \
  --save-snapshots \
  --min-frames 5
```

## Parâmetros do Tracking

| Parâmetro | Descrição | Obrigatório |
|-----------|-----------|-------------|
| `--detections` | Arquivo .blobs com detecções | Sim |
| `--video-source` | Vídeo original (para snapshots) | Sim (se --save-snapshots) |
| `--config` | Arquivo JSON de configuração | Não |
| `--min-frames` | Duração mínima do track | Não (padrão: 3) |
| `--save-snapshots` | Salvar imagens dos tracks | Não |
| `--direction-filter` | Filtrar por direção (both/left-to-right/right-to-left) | Não |
| `--roi-polygon` | Polígono ROI como JSON | Não |

## Arquivo de Configuração

Exemplo `{video_name}_config.json`:

```json
{
  "video_file": "blob29.dav",
  "video_path": "85/01/blob29.dav",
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

## Estrutura de Dados

```
/nfs/hot/
├── sfw/pfcontrol/automatic/
│   ├── auto_tracking_volumetricas.sh  # Seu script gerenciador
│   └── vehicle-tracking-deepsort/     # Este projeto
├── videos/                             # Vídeos originais
│   └── 85/01/blob29.dav
├── detections/                         # Arquivos .blobs
│   └── blob29.blobs
├── configs/                            # Configs JSON
│   └── blob29_config.json
└── output/                             # Resultados
    ├── blob29_tracks.csv
    ├── blob29.json
    ├── blob29.done
    └── fotos/blob29/
        └── track_*.jpg
```

## Saídas

### 1. Arquivo CSV
`{video}_tracks.csv`:
```csv
track_id,class_id,best_frame,bbox_left,bbox_top,bbox_width,bbox_height,confidence,direction,duration_frames,first_frame,last_frame
```

### 2. Snapshots
Salvos em `fotos/{video}/`:
```
track_0001_frame_000150_cls_4.jpg
```

### 3. JSON Legado
`{video}.json` compatível com sistema existente

### 4. Arquivo de Controle
`{video}.done` marca processamento concluído

## Comandos Úteis

```bash
# Ver logs em tempo real
docker logs -f vehicle-tracking

# Status do container
docker ps

# Estatísticas de uso
docker stats vehicle-tracking

# Parar container
docker-compose down

# Reiniciar container
docker-compose restart
```

## Troubleshooting

### Container não inicia

```bash
# Ver logs de erro
docker logs vehicle-tracking

# Verificar se /nfs/hot está montado
ls /nfs/hot/sfw/pfcontrol/automatic/

# Verificar se script existe
ls -la /nfs/hot/sfw/pfcontrol/automatic/auto_tracking_volumetricas.sh
```

### Script não tem permissão

```bash
# Dar permissão de execução
chmod +x /nfs/hot/sfw/pfcontrol/automatic/auto_tracking_volumetricas.sh
```

### Caminhos não encontrados

- Verificar se `/nfs/hot` está montado corretamente via SSHFS
- Todos os caminhos dentro do container são idênticos ao host
- Ex: `/nfs/hot/videos/blob29.dav` no host = `/nfs/hot/videos/blob29.dav` no container

## Desenvolvimento

Para testar localmente sem Docker:

```bash
pip install -r requirements.txt

python src/tracking_deepsort.py \
  --detections /nfs/hot/detections/video.blobs \
  --video-source /nfs/hot/videos/video.dav \
  --save-snapshots
```

## Documentação Técnica

- [TRACKING_SYSTEM.md](docs/TRACKING_SYSTEM.md) - Arquitetura e algoritmos
- [INSTALL.md](INSTALL.md) - Guia de instalação no servidor

## Autor

**Raniere Machado**
raniere@dba.eng.br
DBA Engenharia

## Licença

Proprietário - DBA Engenharia
