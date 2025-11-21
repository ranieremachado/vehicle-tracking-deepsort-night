# Instalação no Servidor

Guia para deploy do sistema de tracking no servidor de produção.

## Pré-requisitos

- Docker instalado
- Docker Compose instalado
- Usuário `kb2` com acesso ao Docker
- Diretórios NFS montados

## Instalação

### 1. Clonar/Copiar Projeto

```bash
# Como usuário kb2
sudo su - kb2
cd /nfs/hot/sfw/pfcontrol/automatic/

# Copiar projeto (ou git clone se tiver repositório)
cp -r /path/to/vehicle-tracking-deepsort .
cd vehicle-tracking-deepsort
```

### 2. Configurar Variáveis de Ambiente (Opcional)

Criar arquivo `.env` se precisar customizar:

```bash
cat > .env << 'EOF'
VIDEO_DIR=/nfs/hot/videos
DETECTIONS_DIR=/nfs/hot/detections
OUTPUT_DIR=/nfs/hot/output
CONFIGS_DIR=/nfs/hot/configs
MIN_FRAMES=5
WATCH_INTERVAL=30
EOF
```

### 3. Build da Imagem Docker

```bash
docker-compose build
```

### 4. Testar Manualmente

```bash
# Testar em foreground
docker-compose up

# Verificar logs
# Ctrl+C para parar
```

### 5. Instalar Service do Systemd

```bash
# Copiar unit file
sudo cp tracking.service /etc/systemd/system/

# Recarregar systemd
sudo systemctl daemon-reload

# Habilitar para iniciar no boot
sudo systemctl enable tracking.service

# Iniciar serviço
sudo systemctl start tracking.service

# Verificar status
sudo systemctl status tracking.service
```

## Verificação

### Ver Logs

```bash
# Via systemd
sudo journalctl -u tracking.service -f

# Via Docker
docker logs -f vehicle-tracking

# Ambos mostram a mesma saída
```

### Comandos Úteis

```bash
# Status do serviço
sudo systemctl status tracking.service

# Parar serviço
sudo systemctl stop tracking.service

# Reiniciar serviço
sudo systemctl restart tracking.service

# Ver logs recentes
docker logs --tail 100 vehicle-tracking

# Estatísticas do container
docker stats vehicle-tracking
```

## Estrutura de Diretórios

```
/nfs/hot/
├── videos/              # Vídeos originais (read-only)
│   ├── 85/01/blob29.dav
│   └── ...
├── detections/          # Arquivos .blobs (read-only)
│   ├── blob29.blobs
│   └── ...
├── configs/             # Configurações JSON (read-only)
│   ├── blob29_config.json
│   └── ...
└── output/              # Resultados (read-write)
    ├── blob29_tracks.csv
    ├── blob29.json
    ├── blob29.done
    └── fotos/
        └── blob29/
            ├── track_0001_frame_000150_cls_4.jpg
            └── ...
```

## Funcionamento

1. Container inicia e entra em loop de watch
2. A cada 30s verifica diretório `/data/detections/` por arquivos `.blobs`
3. Para cada `.blobs` não processado:
   - Procura vídeo correspondente
   - Procura config (se existir)
   - Executa tracking
   - Salva resultados em `/data/output/`
   - Marca como processado (cria `.done`)
4. Repete indefinidamente

## Troubleshooting

### Container não inicia

```bash
# Ver logs de erro
docker logs vehicle-tracking

# Verificar se Docker está rodando
sudo systemctl status docker

# Verificar se usuário kb2 está no grupo docker
groups kb2
```

### Vídeo não encontrado

- Verificar se vídeo está em `/nfs/hot/videos/`
- Verificar permissões de leitura
- Verificar se nome do arquivo .blobs corresponde ao vídeo

### Tracking muito lento

- Ajustar `MIN_FRAMES` para filtrar tracks muito curtos
- Verificar uso de CPU: `docker stats`
- Considerar aumentar `CPUQuota` na unit

### Arquivos não são processados

- Verificar se já existe `.done` ou `_tracks.csv`
- Deletar arquivo `.done` para reprocessar
- Verificar logs: `docker logs -f vehicle-tracking`

## Desinstalação

```bash
# Parar e desabilitar serviço
sudo systemctl stop tracking.service
sudo systemctl disable tracking.service

# Remover unit file
sudo rm /etc/systemd/system/tracking.service
sudo systemctl daemon-reload

# Parar e remover container
docker-compose down

# Remover imagem (opcional)
docker rmi vehicle-tracking-deepsort:latest
```

## Atualização

```bash
# Parar serviço
sudo systemctl stop tracking.service

# Atualizar código
cd /nfs/hot/sfw/pfcontrol/automatic/vehicle-tracking-deepsort
git pull  # ou copiar nova versão

# Rebuild imagem
docker-compose build

# Reiniciar serviço
sudo systemctl start tracking.service
```
