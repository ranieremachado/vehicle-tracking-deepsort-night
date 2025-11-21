# Sistema de Tracking de Veículos com YOLOv5 + DeepSORT

## Visão Geral

Sistema de rastreamento de veículos que combina detecção YOLOv5 com tracking estilo DeepSORT para:
- Identificar veículos que entram e saem de uma região de interesse (ROI)
- Salvar snapshots do melhor frame de cada veículo
- Determinar direção de deslocamento
- Lidar com oclusões e re-identificação

## Arquitetura

### Componentes Principais

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  YOLOv5 + TRT   │────▶│  Feature Extract │────▶│  DeepSORT Track │
│   (Detecção)    │     │   (128-dim)      │     │   (Associação)  │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                                          │
                                                          ▼
                                                 ┌─────────────────┐
                                                 │ Snapshot + CSV  │
                                                 │   (Saída)       │
                                                 └─────────────────┘
```

### Arquivos Principais

- `detect_for_tracking_hybrid.py` - Detecção híbrida (TensorRT + PyTorch para features)
- `tracking_deepsort.py` - Algoritmo de tracking principal
- `tracking-config-web/` - Interface web para configurar ROI

## Funcionalidades

### 1. Região de Interesse (ROI)

O sistema suporta dois tipos de ROI:

#### Margens Verticais
- Define margem esquerda e direita em pixels
- Útil para câmeras com visão perpendicular à via

#### Polígono Customizado
- Desenha polígono arbitrário com vértices
- Útil para câmeras oblíquas ou posicionamento não convencional
- Configurável via interface web

### 2. Entrada e Saída de Veículos

O sistema rastreia o ciclo de vida de cada veículo:

```
FORA DA ROI → ENTRA NA ROI → DENTRO DA ROI → SAI DA ROI → SNAPSHOT SALVO
  (entered=F)   (entered=T)    (exited=F)     (exited=T)
```

- **entered**: True quando o centro do bbox cruza para dentro da ROI
- **exited**: True quando o centro sai da ROI (após ter entrado)
- Snapshot salvo apenas quando `entered=True AND exited=True`

### 3. Associação de Detecções (Matching)

O algoritmo usa combinação de:

#### IoU (Intersection over Union)
- Mede sobreposição espacial entre bboxes
- Threshold: 0.3 (30% de sobreposição mínima)

#### Similaridade de Features
- Vetor de 128 dimensões extraído da CNN
- Similaridade cosseno entre features
- Threshold: 0.4 (40% similaridade mínima)

#### Custo Combinado
```python
# Mesma classe
cost = 0.6 * IoU + 0.4 * feature_similarity

# Classes diferentes (permitidas)
cost = 0.3 * IoU + 0.7 * feature_similarity
```

### 4. Tratamento de Oclusão

Quando um veículo é temporariamente ocluído:

1. **max_age = 30 frames**: Track mantido por até 30 frames sem detecção
2. **Re-identificação**: Após oclusão, tenta recuperar track pelo cache de features

#### Cache de Re-identificação
```python
reid_window = 60  # Frames para manter tracks recentes
reid_threshold = 0.7  # Similaridade mínima para re-identificar
```

### 5. Re-identificação

Quando um track é finalizado dentro da ROI (potencial oclusão):

1. Armazena no cache de re-identificação
2. Novas detecções na ROI comparam features com cache
3. Se similaridade > 0.7 e direção consistente → ressuscita track

**Verificações de consistência:**
- Direção de movimento deve ser consistente
- Detecção deve estar dentro da ROI
- Classes devem ser compatíveis

### 6. Merge de Tracks Duplicados

Quando YOLO detecta mesmo objeto com classes diferentes:

```python
# Threshold muito alto para merge
feat_sim >= 0.95  # 95% similaridade
iou >= 0.3        # 30% sobreposição
```

### 7. Classes Similares

Permite matching entre classes de veículos:
```python
similar_classes = frozenset([2, 3, 4, 5, 7])
# 2=car/moto, 3=motorcycle, 4=vehicle, 5=bus, 7=truck
```

### 8. Direção de Movimento

Calculada pela diferença entre primeira e última posição:

```python
if last_center_x > first_center_x:
    direction = "left-to-right"  # ou mapeado para "AB"
else:
    direction = "right-to-left"  # ou mapeado para "BA"
```

O `direction_mapping` no config permite personalizar os nomes.

### 9. Snapshot do Melhor Frame

Critério para selecionar melhor frame:
```python
score = bbox_area * confidence
```

- Prioriza frames com bbox maior (veículo mais próximo)
- Prioriza alta confiança de detecção

## Configuração

### Interface Web (tracking-config-web)

1. Navegar até o vídeo
2. Desenhar polígono ROI com cliques
3. Definir mapeamento de direções (AB/BA)
4. Salvar configuração JSON

### Arquivo de Configuração JSON

```json
{
  "video_file": "video.dav",
  "video_path": "path/to/video.dav",
  "frame_width": 640,
  "frame_height": 480,
  "roi_polygon": [[x1,y1], [x2,y2], [x3,y3], ...],
  "direction_mapping": {
    "left_to_right": "AB",
    "right_to_left": "BA"
  }
}
```

### Parâmetros de Linha de Comando

```bash
python tracking_deepsort.py \
    --detections video.blobs \
    --video-source video.dav \
    --config video_config.json \
    --frame-width 640 \
    --frame-height 480 \
    --min-frames 5 \
    --save-snapshots \
    --view \
    --direction-filter left-to-right
```

| Parâmetro | Descrição | Default |
|-----------|-----------|---------|
| `--detections` | Arquivo .blobs com detecções | Obrigatório |
| `--video-source` | Vídeo original | Obrigatório com --view |
| `--config` | Arquivo JSON de configuração | - |
| `--min-frames` | Duração mínima do track | 3 |
| `--margin` | Margem padrão (pixels) | 100 |
| `--margin-left` | Margem esquerda específica | - |
| `--margin-right` | Margem direita específica | - |
| `--roi-polygon` | Polígono como JSON | - |
| `--direction-filter` | Filtrar por direção | both |
| `--save-snapshots` | Salvar imagens | False |
| `--view` | Visualizar em tempo real | False |

## Saídas

### Arquivo de Tracks (CSV)

```csv
track_id,class_id,best_frame,bbox_left,bbox_top,bbox_width,bbox_height,confidence,direction,duration_frames,first_frame,last_frame
1,4,150,200,100,80,60,0.95,AB,45,120,165
```

### Snapshots

Salvos em `{video_dir}/fotos/{video_name}/`:
```
track_0001_frame_000150_cls_4.jpg
track_0002_frame_000200_cls_2.jpg
```

Cada imagem inclui:
- Bbox desenhado no veículo
- Label com ID, classe, confiança, direção
- Informações do track no canto

## Algoritmos Detalhados

### Non-Maximum Suppression (NMS)

Remove detecções duplicadas no mesmo frame:
```python
# Duplicata se:
# 1. Mesma classe AND IoU > 0.6 AND feat_sim > 0.85
# 2. IoU > 0.8 (independente da classe)
```

### Verificação de Direção Consistente

Previne match de veículos em sentidos opostos:
```python
if abs(track_direction) > 30 and abs(new_direction) > 15:
    if signs_differ(track_direction, new_direction):
        reject_match()
```

### Ponto em Polígono (Ray Casting)

Verifica se centro do bbox está dentro da ROI poligonal:
```python
def _point_in_polygon(x, y):
    # Conta intersecções de raio horizontal com arestas
    # Ímpar = dentro, Par = fora
```

## Troubleshooting

### Track não é salvo
1. Verificar se `entered=True` e `exited=True`
2. Verificar se duração >= min_frames
3. Verificar filtro de direção
4. Verificar se ROI está configurada corretamente

### Veículos não são associados
1. Verificar se classes estão em similar_classes
2. Aumentar max_age se há muita oclusão
3. Reduzir thresholds de IoU/features

### Re-identificação não funciona
1. Verificar se detecção está dentro da ROI
2. Verificar consistência de direção
3. Aumentar reid_window se gaps são longos

## Performance

### Otimizações Implementadas
- TensorRT para detecção (GPU acelerada)
- Pular frames sem detecções
- NMS para reduzir detecções redundantes

### Métricas Típicas
- Detecção: ~5-10ms por frame (RTX 3080)
- Tracking: ~1-2ms por frame
- Feature extraction: ~3-5ms por frame

---

## Roadmap

### Versão Atual (v1.0)
- [x] Tracking single-camera
- [x] ROI poligonal
- [x] Re-identificação após oclusão
- [x] Filtro de direção
- [x] Snapshots automáticos

### Próximas Versões

#### v1.1 - Melhorias de Tracking
- [ ] Kalman Filter para predição de posição
- [ ] Modelo de aparência mais robusto
- [ ] Suporte a múltiplas ROIs por câmera

#### v2.0 - Sistema Multi-Câmera para Rotatória

**Objetivo:** Rastrear veículos através de múltiplas câmeras em uma rotatória para determinar origem e destino.

```
        CAM_NORTE
           │
           ▼
    ┌─────────────┐
    │             │
CAM ─▶   ROTATÓRIA  ◀─ CAM
OESTE│             │  LESTE
    └─────────────┘
           ▲
           │
        CAM_SUL
```

**Funcionalidades Planejadas:**
- Re-identificação cross-camera usando features visuais
- Matriz origem-destino automática
- Sincronização temporal entre câmeras
- Dashboard com fluxo em tempo real

**Arquitetura Proposta:**
```
┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│ CAM_N    │   │ CAM_S    │   │ CAM_L    │   │ CAM_O    │
│ Tracker  │   │ Tracker  │   │ Tracker  │   │ Tracker  │
└────┬─────┘   └────┬─────┘   └────┬─────┘   └────┬─────┘
     │              │              │              │
     └──────────────┴──────────────┴──────────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │  Cross-Camera       │
              │  Re-identification  │
              └──────────┬──────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │  Origin-Destination │
              │  Matrix Generator   │
              └─────────────────────┘
```

**Desafios Técnicos:**
- Variação de iluminação entre câmeras
- Diferentes ângulos e escalas
- Latência de rede
- Sincronização de timestamps

#### v3.0 - Analytics Avançado
- [ ] Contagem volumétrica por período
- [ ] Detecção de anomalias (veículo parado, contramão)
- [ ] Integração com sistemas de tráfego
- [ ] API REST para consultas

---

## Licença

Este projeto é propriedade de DBA Engenharia.

## Contato

- **Desenvolvedor:** Raniere Machado
- **Email:** raniere@dba.eng.br
