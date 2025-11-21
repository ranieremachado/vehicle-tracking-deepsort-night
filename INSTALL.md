# Instalação no Servidor

Guia para deploy do sistema de tracking no servidor de produção.

## Pré-requisitos

- Docker instalado
- Docker Compose instalado
- Diretórios NFS montados em `/nfs/hot/`

## Instalação

### 1. Copiar Projeto para o Servidor

```bash
cd /nfs/hot/sfw/pfcontrol/automatic/
cp -r /path/to/vehicle-tracking-deepsort .
cd vehicle-tracking-deepsort
```

### 2. Build da Imagem Docker

```bash
docker-compose build
```

### 3. Iniciar Container

```bash
# Modo daemon (background)
docker-compose up -d
```

Pronto! O container agora:
- Roda continuamente em background
- Monitora `/nfs/hot/detections/` a cada 30s
- Processa automaticamente novos arquivos `.blobs`
- Salva resultados em `/nfs/hot/output/`
- Reinicia automaticamente se falhar

## Mapeamento de Volumes

O `docker-compose.yml` mapeia `/nfs/hot` com o **mesmo caminho** dentro do container:

| Host (servidor) | Container | Modo |
|-----------------|-----------|------|
| `/nfs/hot/videos/85/01/blob29.dav` | `/nfs/hot/videos/85/01/blob29.dav` | read-write |
| `/nfs/hot/detections/blob29.blobs` | `/nfs/hot/detections/blob29.blobs` | read-write |
| `/nfs/hot/output/` | `/nfs/hot/output/` | read-write |
| `/nfs/hot/configs/blob29_config.json` | `/nfs/hot/configs/blob29_config.json` | read-write |

**Vantagem:** Caminhos idênticos facilitam debug e não precisam conversão.

## Estrutura de Diretórios Esperada

```
/nfs/hot/
├── videos/                      # Vídeos originais
│   ├── 85/01/blob29.dav
│   └── ...
├── detections/                  # Arquivos .blobs (gerados pelo YOLO)
│   ├── blob29.blobs
│   └── ...
├── configs/                     # Configurações JSON (opcional)
│   ├── blob29_config.json
│   └── ...
└── output/                      # Resultados do tracking
    ├── blob29_tracks.csv        # Dados dos tracks
    ├── blob29.json              # JSON legado
    ├── blob29.done              # Marcador de processado
    └── fotos/blob29/            # Snapshots
        ├── track_0001_frame_000150_cls_4.jpg
        └── ...
```

## Verificação

### Ver Logs em Tempo Real

```bash
docker logs -f vehicle-tracking
```

### Status do Container

```bash
docker ps
```

### Estatísticas de Uso

```bash
docker stats vehicle-tracking
```

## Comandos Úteis

```bash
# Parar container
docker-compose down

# Reiniciar container
docker-compose restart

# Ver últimas 100 linhas de log
docker logs --tail 100 vehicle-tracking

# Reprocessar vídeo (deletar marcador)
rm /nfs/hot/output/blob29.done
```

## Customização

### Variáveis de Ambiente

Criar arquivo `.env` no diretório do projeto:

```bash
# Diretório base (se diferente do padrão)
BASE_DIR=/nfs/hot

# Parâmetros de processamento
MIN_FRAMES=5              # Duração mínima do track (frames)
WATCH_INTERVAL=30         # Intervalo de verificação (segundos)
```

O script espera esta estrutura dentro de `BASE_DIR`:
- `${BASE_DIR}/videos/` - vídeos originais
- `${BASE_DIR}/detections/` - arquivos .blobs
- `${BASE_DIR}/output/` - resultados
- `${BASE_DIR}/configs/` - configurações JSON

Depois de editar `.env`:
```bash
docker-compose down
docker-compose up -d
```

## Funcionamento Automático

O container executa `auto_tracking.sh` que:

1. **Loop contínuo**: Roda indefinidamente
2. **Limpa locks órfãos**: Remove locks com >1h (de crashes)
3. **Verifica detecções**: A cada 30s (ou `WATCH_INTERVAL`)
4. **Procura .blobs**: Em `/nfs/hot/detections/*.blobs`
5. **Verifica se processado**: Procura `.done` ou `_tracks.csv`
6. **Tenta lock**: `mkdir {arquivo}.lock` (atômico, seguro para múltiplas instâncias)
7. **Se lock falhou**: Outra instância já processando, pula
8. **Se lock OK**: Continua processamento
9. **Procura vídeo**: Busca `.dav`, `.mp4`, etc em `/nfs/hot/videos/`
10. **Procura config**: Busca `{nome}_config.json` (opcional)
11. **Processa**: Executa tracking
12. **Salva resultados**: CSV, JSON, snapshots em `/nfs/hot/output/`
13. **Marca processado**: Cria arquivo `.done`
14. **Libera lock**: Remove diretório `.lock`
15. **Repete**: Volta ao passo 2

## Execução Paralela (Múltiplas Instâncias)

É **seguro** rodar várias instâncias simultaneamente. O sistema usa file locking atômico.

### Método 1: Docker Compose Multi

```bash
# Rodar 4 instâncias
docker-compose -f docker-compose.multi.yml up -d

# Ver logs de todas
docker-compose -f docker-compose.multi.yml logs -f

# Parar todas
docker-compose -f docker-compose.multi.yml down
```

### Método 2: Scale Dinâmico

```bash
# Escalar para N instâncias
docker-compose up -d --scale tracking=4

# Reduzir para 2
docker-compose up -d --scale tracking=2
```

### Vantagens

- **Throughput maior**: 4 instâncias = ~4x mais rápido
- **Uso de CPU**: aproveita múltiplos cores
- **Sem duplicação**: file locking garante processamento único
- **Tolerância a falhas**: se uma instância crasha, outras continuam

### Monitoramento

```bash
# CPU/Memória de todas as instâncias
docker stats

# Logs de uma instância específica
docker logs -f vehicle-tracking-2

# Verificar locks ativos
ls -la /nfs/hot/output/*.lock
```

## Troubleshooting

### Container não está rodando

```bash
# Ver logs de erro
docker logs vehicle-tracking

# Verificar se Docker está ativo
sudo systemctl status docker
```

### Vídeo não encontrado

O script procura vídeo com o mesmo nome do `.blobs` nas extensões:
- `.dav`, `.DAV`
- `.mp4`, `.MP4`
- `.avi`, `.AVI`
- `.mkv`, `.MKV`
- `.mov`, `.MOV`

Também busca em subdiretórios (padrão `85/01/blob29.dav`).

**Verificar:**
- Nome do arquivo `.blobs` corresponde ao vídeo
- Vídeo está em `/nfs/hot/videos/` ou subdiretórios
- Permissões de leitura no arquivo

### Arquivos não são processados

```bash
# Ver logs em tempo real
docker logs -f vehicle-tracking

# Verificar se já existe marcador
ls -la /nfs/hot/output/*.done

# Deletar marcador para reprocessar
rm /nfs/hot/output/blob29.done
```

### Tracking muito lento

Ajustar no `.env`:
```bash
MIN_FRAMES=10  # Aumentar para filtrar tracks curtos
```

### Verificar uso de recursos

```bash
# CPU e memória
docker stats vehicle-tracking

# Espaço em disco
df -h /nfs/hot/output/
```

## Atualização do Sistema

```bash
# Parar container
docker-compose down

# Atualizar código
cd /nfs/hot/sfw/pfcontrol/automatic/vehicle-tracking-deepsort
# (copiar nova versão ou git pull)

# Rebuild imagem
docker-compose build

# Reiniciar
docker-compose up -d
```

## Desinstalação

```bash
# Parar e remover container
docker-compose down

# Remover imagem
docker rmi vehicle-tracking-deepsort:latest

# Remover projeto
cd ..
rm -rf vehicle-tracking-deepsort
```
