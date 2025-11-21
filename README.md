# Vehicle Tracking com DeepSORT

Sistema de rastreamento de veículos usando algoritmo DeepSORT para processar detecções YOLOv5 pré-computadas.

## Características

- ✅ Rastreamento multi-objeto com re-identificação
- ✅ Suporte a ROI poligonal customizada
- ✅ Detecção de direção de movimento
- ✅ Snapshot automático do melhor frame
- ✅ Geração de JSON no formato legado
- ✅ **Processamento automático contínuo**
- ✅ Execução em container Docker (CPU only)
- ✅ Otimizado para servidores sem GPU

## Modos de Operação

### Modo Automático (Padrão)

Container monitora diretório de detecções e processa automaticamente novos arquivos `.blobs`:

```bash
docker-compose up -d
```

O container:
1. Verifica `/data/detections/` a cada 30s
2. Processa arquivos `.blobs` não processados
3. Salva resultados em `/data/output/`
4. Marca como processado (`.done`)
5. Continua rodando indefinidamente

### Modo Manual

Processar um vídeo específico:

```bash
docker run --rm \
  -v /caminho/videos:/data/videos:ro \
  -v /caminho/detections:/data/detections:ro \
  -v /caminho/output:/data/output \
  vehicle-tracking-deepsort:latest \
  python3 src/tracking_deepsort.py \
  --detections /data/detections/video.blobs \
  --video-source /data/videos/video.dav \
  --save-snapshots
```

## Instalação

### 1. Build da Imagem

```bash
docker-compose build
```

### 2. Configurar Volumes

Editar `.env` ou `docker-compose.yml`:

```bash
VIDEO_DIR=/nfs/hot/videos
DETECTIONS_DIR=/nfs/hot/detections
OUTPUT_DIR=/nfs/hot/output
CONFIGS_DIR=/nfs/hot/configs
```

### 3. Iniciar Container

```bash
# Modo daemon (background)
docker-compose up -d

# Ver logs
docker-compose logs -f
```

### 4. Instalar como Serviço (Opcional)

```bash
sudo cp tracking.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable tracking.service
sudo systemctl start tracking.service
```

Ver [INSTALL.md](INSTALL.md) para instruções completas.

## Configuração

### Variáveis de Ambiente

| Variável | Descrição | Padrão |
|----------|-----------|--------|
| `VIDEO_DIR` | Diretório com vídeos | `/nfs/hot/videos` |
| `DETECTIONS_DIR` | Diretório com .blobs | `/nfs/hot/detections` |
| `OUTPUT_DIR` | Diretório de saída | `/nfs/hot/output` |
| `CONFIGS_DIR` | Diretório com configs | `/nfs/hot/configs` |
| `MIN_FRAMES` | Duração mínima do track | `5` |
| `WATCH_INTERVAL` | Intervalo de verificação (segundos) | `30` |

### Arquivo de Configuração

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
├── videos/              # Vídeos originais (ro)
├── detections/          # Arquivos .blobs (ro)
├── configs/             # Configs JSON (ro)
└── output/              # Resultados (rw)
    ├── {video}_tracks.csv
    ├── {video}.json
    ├── {video}.done
    └── fotos/{video}/
        └── track_*.jpg
```

## Saídas

### 1. Arquivo CSV
`{video}_tracks.csv` com informações de cada track:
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

# Reprocessar vídeo (deletar .done)
rm /nfs/hot/output/blob29.done
```

## Monitoramento

### Via Systemd

```bash
sudo systemctl status tracking.service
sudo journalctl -u tracking.service -f
```

### Via Docker

```bash
docker logs --tail 100 vehicle-tracking
docker stats vehicle-tracking
```

## Troubleshooting

### Arquivos não processados
- Verificar se vídeo existe em `VIDEO_DIR`
- Verificar extensão do vídeo (.dav, .mp4, etc)
- Verificar permissões de leitura/escrita
- Ver logs: `docker logs vehicle-tracking`

### Container parou
```bash
# Ver motivo
docker logs vehicle-tracking

# Reiniciar
docker-compose restart
```

### Reprocessar vídeo
```bash
# Deletar marcador
rm /nfs/hot/output/{video}.done

# Container reprocessará no próximo ciclo
```

Ver [INSTALL.md](INSTALL.md) para troubleshooting completo.

## Desenvolvimento

Para rodar sem Docker:

```bash
pip install -r requirements.txt

# Modo manual
python src/tracking_deepsort.py \
  --detections video.blobs \
  --video-source video.dav \
  --save-snapshots

# Modo automático
./auto_tracking.sh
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
