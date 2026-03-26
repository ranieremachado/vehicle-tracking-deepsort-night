# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Nighttime vehicle capture system. Fork of `vehicle-tracking-deepsort` adapted for low-light conditions where motion blur prevents reliable multi-frame tracking. Instead of DeepSORT tracking, uses a **single-frame capture** approach: a narrow "capture strip" (~100px wide) is defined at the point where illumination produces the best image quality. When a vehicle detection falls in this strip, a snapshot is saved. Feature vectors (128-dim, from YOLOv5 pre-computed `.blobs` files) are used to **deduplicate** the same vehicle across 2-3 consecutive frames.

Runs inside a Docker container (CPU-only, no GPU/PyTorch needed), reading videos and detections from NFS mounts. The project language is Portuguese (Brazilian).

## Build & Run

```bash
# Build Docker image
docker-compose build

# Run container (production)
docker-compose up -d

# Run capture manually on a single file (local dev)
python src/captura_noturna.py \
  --detections <path>.blobs \
  --video-source <path>.dav \
  --config <path>_config.json \
  --save-snapshots

# Install dependencies locally
pip install -r requirements.txt
```

There are no tests or linting configured in this project.

## Architecture - Nighttime vs Daytime

| | Daytime (`vehicle-tracking-deepsort`) | Nighttime (this project) |
|---|---|---|
| Approach | Full DeepSORT tracking across all frames | Single-frame capture in a narrow strip |
| Why | Good illumination allows consistent tracking | Motion blur makes multi-frame association unreliable |
| ROI | Polygon where vehicle must enter AND exit | Narrow strip (~100px) at best illumination point |
| Deduplication | Track association (IoU + features) | Feature similarity buffer (cosine) to discard repeats |
| Snapshot trigger | After vehicle exits ROI | Immediately when detection falls in strip |

### Capture Strip Sizing

Camera specs: 640x480, 20fps, ~20m from road edge, ~3m height, max 130 km/h.

- 130 km/h = 36.1 m/s → 1.8 m/frame
- With typical 4-6mm lens at 20m: ~40-60 px/frame movement
- **Strip width ~100px** guarantees 2-3 frames of capture opportunity

### Pipeline

1. Load `.blobs` file (pre-computed YOLOv5 detections CSV with 128-dim feature vectors)
2. Iterate frame-by-frame, check if detections fall within the capture strip
3. Compare candidate features against a **recent captures buffer** (cosine similarity)
4. If similar to recent capture → same vehicle → keep the one with higher quality (`bbox_area * confidence`)
5. If no match → new vehicle → save snapshot
6. Output: snapshots in `fotos/`, CSV, legacy JSON (same format as daytime), `.done` marker

### Utility Functions (reused from original)

These functions from the original project remain relevant and should be reused:
- `load_detections()` - loads .blobs CSV with features
- `save_track_snapshot()` - saves snapshot JPG from video frame
- `generate_legacy_json()` - produces JSON for legacy system (`faixa#data_hora#velocidade#comprimento#path_foto#classe_veic#`)
- `parse_relatorio_agenda()` - reads `relatorio_agenda.txt` for video start timestamps
- `get_video_fps()` / `calculate_frame_timestamp()` - frame number to timestamp
- `translate_class()` - vehicle class codes and sizes
- `load_config()` - JSON config loading

## Configuration

Config JSON (per-video) can specify: `capture_strip` (x range or polygon for the illumination sweet spot), `frame_width/height`, `direction_mapping` (e.g. left_to_right -> "AB"), `direction_filter`. CLI args take priority over config file values.

## Deployment

- Container mounts `/nfs/hot` with identical paths inside (host = container paths)
- Runs as user `kb2`, with FUSE/SYS_ADMIN capabilities for SSHFS
- Image/container names in `docker-compose.yml` must differ from the daytime project to avoid conflicts
