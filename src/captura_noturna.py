#!/usr/local/bin/python
"""
Captura Noturna de Veículos.

À noite, motion blur impede tracking multi-frame confiável. Este script usa
abordagem de captura única: uma faixa estreita (~100px) no ponto de melhor
iluminação. Quando uma detecção cai nessa faixa, captura snapshot.
Features 128-dim deduplicam o mesmo veículo visto em 2-3 frames consecutivos.

Uso:
    python captura_noturna.py \
        --detections 000017.dav.blobs \
        --video-source 000017.dav \
        --strip-x-min 270 --strip-x-max 370 \
        --save-snapshots
"""

import argparse
import json
import numpy as np
import cv2
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict

from tracking_deepsort import (
    Track,
    SnapshotGrid,
    load_detections,
    save_track_snapshot,
    generate_legacy_json,
    load_config,
)


# ---------------------------------------------------------------------------
# Funções auxiliares standalone
# ---------------------------------------------------------------------------

def cosine_similarity(f1: np.ndarray, f2: np.ndarray) -> float:
    """Calcula similaridade cosseno entre duas features."""
    norm1 = np.linalg.norm(f1)
    norm2 = np.linalg.norm(f2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(f1, f2) / (norm1 * norm2))


def apply_nms(
    bboxes: np.ndarray,
    confs: np.ndarray,
    classes: np.ndarray,
    features: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    NMS simplificado.

    Args:
        bboxes: (N,4) [left, top, width, height]
        confs: (N,)
        classes: (N,)
        features: (N,128)
        threshold: IoU threshold para supressão

    Returns:
        Tupla filtrada (bboxes, confs, classes, features)
    """
    if len(bboxes) == 0:
        return bboxes, confs, classes, features

    # Converte [l,t,w,h] → [x1,y1,x2,y2]
    x1 = bboxes[:, 0]
    y1 = bboxes[:, 1]
    x2 = bboxes[:, 0] + bboxes[:, 2]
    y2 = bboxes[:, 1] + bboxes[:, 3]
    areas = bboxes[:, 2] * bboxes[:, 3]

    order = confs.argsort()[::-1]
    keep = []

    while len(order) > 0:
        i = order[0]
        keep.append(i)

        if len(order) == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter_w = np.maximum(0, xx2 - xx1)
        inter_h = np.maximum(0, yy2 - yy1)
        inter = inter_w * inter_h

        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
        mask = iou <= threshold
        order = rest[mask]

    keep = np.array(keep)
    return bboxes[keep], confs[keep], classes[keep], features[keep]


def detection_in_strip(bbox: np.ndarray, x_min: int, x_max: int) -> bool:
    """Verifica se center_x do bbox está dentro da faixa [x_min, x_max]."""
    center_x = bbox[0] + bbox[2] / 2
    return x_min <= center_x <= x_max


# ---------------------------------------------------------------------------
# CaptureEntry – representa um veículo candidato no buffer
# ---------------------------------------------------------------------------

@dataclass
class CaptureEntry:
    """Veículo detectado na faixa de captura."""
    capture_id: int
    class_id: int
    feature: np.ndarray
    best_frame: int
    best_bbox: np.ndarray
    best_confidence: float
    best_score: float          # area * confidence
    first_frame: int
    last_frame: int
    all_detections: List[Tuple[int, np.ndarray, float, np.ndarray]] = field(default_factory=list)
    class_votes: Dict[int, int] = field(default_factory=dict)

    def add_detection(
        self,
        frame_id: int,
        bbox: np.ndarray,
        confidence: float,
        feature: np.ndarray,
        class_id: int,
    ):
        """Atualiza a entrada se a qualidade (area*confidence) for melhor."""
        self.all_detections.append((frame_id, bbox.copy(), confidence, feature.copy()))
        self.last_frame = frame_id

        # Voto de classe
        self.class_votes[class_id] = self.class_votes.get(class_id, 0) + 1

        # Atualiza melhor detecção
        score = bbox[2] * bbox[3] * confidence
        if score > self.best_score:
            self.best_frame = frame_id
            self.best_bbox = bbox.copy()
            self.best_confidence = confidence
            self.best_score = score
            self.feature = feature.copy()

    def get_majority_class(self) -> int:
        """Retorna a classe mais votada."""
        if not self.class_votes:
            return self.class_id
        return max(self.class_votes, key=self.class_votes.get)

    def to_track(self, direction_mapping: Optional[Dict[str, str]] = None) -> Track:
        """Converte para Track (ponte com funções legadas de save/JSON)."""
        track = Track(
            track_id=self.capture_id,
            class_id=self.get_majority_class(),
            first_frame=self.first_frame,
            last_frame=self.last_frame,
            best_frame=self.best_frame,
            best_bbox=self.best_bbox.copy(),
            best_confidence=self.best_confidence,
            direction="unknown",
            entered=True,
            exited=True,
            class_votes=dict(self.class_votes),
        )

        # Copia detecções
        for det in self.all_detections:
            track.detections.append(det)

        # Calcula direção
        track.calculate_direction(direction_mapping)

        return track


# ---------------------------------------------------------------------------
# NightCapture – classe principal
# ---------------------------------------------------------------------------

class NightCapture:
    """Captura noturna por faixa única com deduplicação por features."""

    def __init__(
        self,
        strip_x_min: int = 270,
        strip_x_max: int = 370,
        similarity_threshold: float = 0.75,
        buffer_ttl: int = 30,
    ):
        self.strip_x_min = strip_x_min
        self.strip_x_max = strip_x_max
        self.similarity_threshold = similarity_threshold
        self.buffer_ttl = buffer_ttl

        self.buffer: List[CaptureEntry] = []
        self._next_id = 1

    def _new_id(self) -> int:
        cid = self._next_id
        self._next_id += 1
        return cid

    def _find_match(self, feature: np.ndarray, class_id: int) -> Optional[CaptureEntry]:
        """Procura no buffer uma entrada com feature similar."""
        # Classes similares (mesma lógica do tracking diurno)
        similar_classes = [{5, 7}, {2, 3, 4}]

        def classes_compatible(c1: int, c2: int) -> bool:
            if c1 == c2:
                return True
            for group in similar_classes:
                if c1 in group and c2 in group:
                    return True
            return False

        best_entry = None
        best_sim = -1.0

        for entry in self.buffer:
            if not classes_compatible(class_id, entry.class_id):
                continue
            sim = cosine_similarity(feature, entry.feature)
            if sim >= self.similarity_threshold and sim > best_sim:
                best_sim = sim
                best_entry = entry

        return best_entry

    def process_frame(
        self,
        frame_id: int,
        bboxes: np.ndarray,
        confs: np.ndarray,
        classes: np.ndarray,
        features: np.ndarray,
    ) -> List[CaptureEntry]:
        """
        Processa um frame.

        Returns:
            Lista de entradas expiradas (prontas para salvar).
        """
        # 1. NMS
        if len(bboxes) > 0:
            bboxes, confs, classes, features = apply_nms(
                bboxes, confs, classes, features, threshold=0.5
            )

        # 2. Para cada detecção na faixa
        for i in range(len(bboxes)):
            bbox = bboxes[i]
            conf = float(confs[i])
            cls = int(classes[i])
            feat = features[i]

            if not detection_in_strip(bbox, self.strip_x_min, self.strip_x_max):
                continue

            # Compara com buffer
            match = self._find_match(feat, cls)
            if match is not None:
                # Mesmo veículo → atualiza
                match.add_detection(frame_id, bbox, conf, feat, cls)
            else:
                # Novo veículo
                score = bbox[2] * bbox[3] * conf
                entry = CaptureEntry(
                    capture_id=self._new_id(),
                    class_id=cls,
                    feature=feat.copy(),
                    best_frame=frame_id,
                    best_bbox=bbox.copy(),
                    best_confidence=conf,
                    best_score=score,
                    first_frame=frame_id,
                    last_frame=frame_id,
                    all_detections=[(frame_id, bbox.copy(), conf, feat.copy())],
                    class_votes={cls: 1},
                )
                self.buffer.append(entry)

        # 3. Expira entradas antigas
        expired = [e for e in self.buffer if (frame_id - e.last_frame) > self.buffer_ttl]
        self.buffer = [e for e in self.buffer if (frame_id - e.last_frame) <= self.buffer_ttl]

        return expired

    def flush_buffer(self) -> List[CaptureEntry]:
        """Retorna todas as entradas restantes no buffer."""
        remaining = list(self.buffer)
        self.buffer.clear()
        return remaining


# ---------------------------------------------------------------------------
# Loop principal
# ---------------------------------------------------------------------------

def run_night_capture(
    detections_file: str,
    video_source: str,
    strip_x_min: int = 270,
    strip_x_max: int = 370,
    similarity_threshold: float = 0.75,
    buffer_ttl: int = 30,
    save_snapshots: bool = False,
    debug: bool = False,
    view: bool = False,
    direction_mapping: Optional[Dict[str, str]] = None,
    direction_filter: str = "both",
    min_detections: int = 1,
    frame_width: int = 640,
    frame_height: int = 480,
):
    """
    Executa captura noturna completa.

    Args:
        detections_file: Arquivo .blobs com detecções
        video_source: Caminho do vídeo original
        strip_x_min: Limite esquerdo da faixa de captura (pixels)
        strip_x_max: Limite direito da faixa de captura (pixels)
        similarity_threshold: Threshold de similaridade cosseno para deduplicação
        buffer_ttl: Frames antes de expirar entrada do buffer
        save_snapshots: Se True, salva fotos dos veículos capturados
        debug: Se True, desenha marcações nas imagens salvas
        view: Se True, mostra visualização em tempo real com OpenCV
        direction_mapping: Mapeamento de direções (ex: {"left_to_right": "AB"})
        direction_filter: Filtro de direção ("both", "left-to-right", "right-to-left", ou mapeado)
        min_detections: Mínimo de detecções para considerar captura válida
        frame_width: Largura do frame (informativo)
        frame_height: Altura do frame (informativo)
    """
    # Carrega detecções
    df = load_detections(detections_file)

    if df.empty:
        print("Nenhuma detecção encontrada.")
        return

    # Nomes das colunas de features (128 dimensões)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    has_features = len(feature_cols) > 0

    if not has_features:
        print("AVISO: Arquivo sem features 128-dim. Deduplicação será desabilitada.")

    # Determina número de frames
    num_frames = int(df["frame_id"].max()) + 1
    print(f"Total de frames: {num_frames}")

    # Cria capturador
    capture = NightCapture(
        strip_x_min=strip_x_min,
        strip_x_max=strip_x_max,
        similarity_threshold=similarity_threshold,
        buffer_ttl=buffer_ttl,
    )

    # Diretório de saída para fotos
    video_name = Path(video_source).name
    video_dir = Path(video_source).parent
    snapshots_dir = str(video_dir / "fotos" / video_name)
    if save_snapshots:
        Path(snapshots_dir).mkdir(parents=True, exist_ok=True)
        print(f"Fotos serão salvas em: {snapshots_dir}")

    # Abre vídeo para snapshots e/ou visualização
    cap = None
    if save_snapshots or view:
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            print(f"ERRO: Não foi possível abrir vídeo: {video_source}")
            cap = None
            view = False

    # Vídeo separado para visualização (para não interferir com seek dos snapshots)
    cap_view = None
    if view:
        cap_view = cv2.VideoCapture(video_source)
        if not cap_view.isOpened():
            print(f"ERRO: Não foi possível abrir vídeo para visualização: {video_source}")
            cap_view = None
            view = False

    all_captures: List[CaptureEntry] = []
    all_tracks_with_snapshots: List[Track] = []

    # Grade de snapshots para visualização (2x3 = últimos 6 veículos)
    snapshot_grid = None
    # Delay entre frames em ms (controlável com setas cima/baixo)
    view_delay = 1
    if view:
        snapshot_grid = SnapshotGrid()

    # Agrupa detecções por frame
    grouped = df.groupby("frame_id")

    print(f"\nProcessando {num_frames} frames...")
    print(f"Faixa de captura: x=[{strip_x_min}, {strip_x_max}]")
    print(f"Similaridade threshold: {similarity_threshold}")
    print(f"Buffer TTL: {buffer_ttl} frames")
    print()

    # Frames que possuem detecções (ordenados)
    frames_with_detections = sorted(grouped.groups.keys())

    for frame_id in range(num_frames):
        if frame_id not in grouped.groups:
            # Frame sem detecções → só expira buffer (sem processar visual)
            if len(capture.buffer) > 0:
                expired = capture.process_frame(frame_id, np.array([]), np.array([]), np.array([]), np.array([]))
            else:
                continue
        else:
            frame_df = grouped.get_group(frame_id)

            bboxes = frame_df[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values.astype(float)
            confs = frame_df["confidence"].values.astype(float)
            classes = frame_df["class_id"].values.astype(int)

            if has_features:
                features = frame_df[feature_cols].values.astype(float)
            else:
                features = np.zeros((len(frame_df), 128))

            expired = capture.process_frame(frame_id, bboxes, confs, classes, features)

        # Visualização em tempo real
        if view and cap_view is not None:
            cap_view.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap_view.read()
            if ret:
                # Redimensiona se necessário
                h, w = frame.shape[:2]
                if w != frame_width:
                    frame = cv2.resize(frame, (frame_width, frame_height))

                # Desenha a faixa de captura (strip) - duas linhas verticais azuis
                cv2.line(frame, (strip_x_min, 0), (strip_x_min, frame_height), (255, 100, 0), 1)
                cv2.line(frame, (strip_x_max, 0), (strip_x_max, frame_height), (255, 100, 0), 1)
                # Overlay semi-transparente na strip
                overlay = frame.copy()
                cv2.rectangle(overlay, (strip_x_min, 0), (strip_x_max, frame_height), (255, 100, 0), -1)
                cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)

                # Desenha detecções do frame atual
                if frame_id in grouped.groups:
                    frame_df = grouped.get_group(frame_id)
                    for _, row in frame_df.iterrows():
                        x = int(row["bbox_left"])
                        y = int(row["bbox_top"])
                        w_box = int(row["bbox_width"])
                        h_box = int(row["bbox_height"])
                        center_x = x + w_box // 2

                        # Verde = dentro da strip, Branco = fora
                        if strip_x_min <= center_x <= strip_x_max:
                            cor = (0, 255, 0)
                        else:
                            cor = (180, 180, 180)

                        cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), cor, 2)
                        conf = float(row["confidence"])
                        cls = int(row["class_id"])
                        cv2.putText(frame, f"c{cls} {conf:.2f}", (x, y - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, cor, 1)

                # Info do buffer e contagem no canto superior
                cv2.putText(frame, f"Frame: {frame_id}/{num_frames}", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(frame, f"Buffer: {len(capture.buffer)}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(frame, f"Capturas: {len(all_captures)}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(frame, f"Strip: [{strip_x_min}-{strip_x_max}]", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 1)
                cv2.putText(frame, f"Delay: {view_delay}ms (+/- para ajustar)", (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

                # Mostra entradas ativas do buffer na lateral direita
                for buf_idx, buf_entry in enumerate(capture.buffer):
                    buf_y = 20 + buf_idx * 15
                    if buf_y > frame_height - 10:
                        break
                    age = frame_id - buf_entry.last_frame
                    cv2.putText(frame, f"ID:{buf_entry.capture_id} c{buf_entry.class_id} age:{age}",
                                (frame_width - 180, buf_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 200), 1)

                cv2.imshow("Captura Noturna", frame)
                key = cv2.waitKey(view_delay) & 0xFF
                if key == 27:  # ESC para sair
                    print("\n[VIEW] Interrompido pelo usuário (ESC)")
                    break
                elif key == ord(' '):  # Espaço para pausar
                    cv2.waitKey(0)
                elif key == ord('+') or key == ord('='):  # + mais lento
                    view_delay = min(view_delay + 50, 2000)
                    print(f"[VIEW] Delay: {view_delay}ms")
                elif key == ord('-'):  # - mais rápido
                    view_delay = max(view_delay - 50, 1)
                    print(f"[VIEW] Delay: {view_delay}ms")

        # Processa entradas expiradas
        for entry in expired:
            if len(entry.all_detections) < min_detections:
                continue

            track = entry.to_track(direction_mapping)

            # Filtro de direção
            if direction_filter != "both" and track.direction != direction_filter:
                print(f"[FILTRO DIREÇÃO] ID:{entry.capture_id} | Direção:{track.direction} | Filtro:{direction_filter} - NÃO SALVO")
                continue

            bbox = track.best_bbox
            print(
                f"[CAPTURA] ID:{entry.capture_id} | Classe:{track.class_id} | "
                f"Frame:{track.best_frame} | Bbox:[{int(bbox[0])},{int(bbox[1])},{int(bbox[2])},{int(bbox[3])}] | "
                f"Confiança:{track.best_confidence:.3f} | Direção:{track.direction} | "
                f"Detecções:{len(entry.all_detections)} ({entry.first_frame}-{entry.last_frame})"
            )

            all_captures.append(entry)

            # Salva snapshot
            if save_snapshots and cap is not None:
                snapshot_info = save_track_snapshot(track, cap, snapshots_dir, video_name=video_name, debug=debug)
                if snapshot_info:
                    track.saved_photo_path = snapshot_info["output_path"]

                    # Mostra na grade de visualização
                    if snapshot_grid is not None:
                        snap_img = cv2.imread(snapshot_info["output_path"])
                        if snap_img is not None:
                            snapshot_grid.add_snapshot(snap_img, track_id=entry.capture_id, direction=track.direction)

                track.snapshot_saved = True
                all_tracks_with_snapshots.append(track)
            elif view and snapshot_grid is not None and cap is not None:
                # Sem --save-snapshots mas com --view: extrai frame pra mostrar na grade
                cap.set(cv2.CAP_PROP_POS_FRAMES, track.best_frame)
                ret_snap, frame_snap = cap.read()
                if ret_snap:
                    bx = track.best_bbox
                    x1 = max(0, int(bx[0]))
                    y1 = max(0, int(bx[1]))
                    x2 = int(bx[0] + bx[2])
                    y2 = int(bx[1] + bx[3])
                    crop = frame_snap[y1:y2, x1:x2]
                    if crop.size > 0:
                        snapshot_grid.add_snapshot(crop, track_id=entry.capture_id, direction=track.direction)

        # Progresso a cada 500 frames
        if frame_id > 0 and frame_id % 500 == 0:
            print(f"  Frame {frame_id}/{num_frames} | Buffer: {len(capture.buffer)} | Capturas: {len(all_captures)}")

    # Flush do buffer final
    remaining = capture.flush_buffer()
    for entry in remaining:
        if len(entry.all_detections) < min_detections:
            continue

        track = entry.to_track(direction_mapping)

        if direction_filter != "both" and track.direction != direction_filter:
            print(f"[FILTRO DIREÇÃO] ID:{entry.capture_id} | Direção:{track.direction} | Filtro:{direction_filter} - NÃO SALVO")
            continue

        bbox = track.best_bbox
        print(
            f"[CAPTURA FINAL] ID:{entry.capture_id} | Classe:{track.class_id} | "
            f"Frame:{track.best_frame} | Bbox:[{int(bbox[0])},{int(bbox[1])},{int(bbox[2])},{int(bbox[3])}] | "
            f"Confiança:{track.best_confidence:.3f} | Direção:{track.direction} | "
            f"Detecções:{len(entry.all_detections)} ({entry.first_frame}-{entry.last_frame})"
        )

        all_captures.append(entry)

        if save_snapshots and cap is not None:
            snapshot_info = save_track_snapshot(track, cap, snapshots_dir, video_name=video_name, debug=debug)
            if snapshot_info:
                track.saved_photo_path = snapshot_info["output_path"]

                # Mostra na grade de visualização
                if snapshot_grid is not None:
                    snap_img = cv2.imread(snapshot_info["output_path"])
                    if snap_img is not None:
                        snapshot_grid.add_snapshot(snap_img, track_id=entry.capture_id, direction=track.direction)

            track.snapshot_saved = True
            all_tracks_with_snapshots.append(track)
        elif view and snapshot_grid is not None and cap is not None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, track.best_frame)
            ret_snap, frame_snap = cap.read()
            if ret_snap:
                bx = track.best_bbox
                x1 = max(0, int(bx[0]))
                y1 = max(0, int(bx[1]))
                x2 = int(bx[0] + bx[2])
                y2 = int(bx[1] + bx[3])
                crop = frame_snap[y1:y2, x1:x2]
                if crop.size > 0:
                    snapshot_grid.add_snapshot(crop, track_id=entry.capture_id, direction=track.direction)

    # Fecha vídeos
    if cap is not None:
        cap.release()
    if cap_view is not None:
        cap_view.release()
    if snapshot_grid is not None:
        # Mantém a grade aberta até o usuário apertar uma tecla
        print("\n[VIEW] Pressione qualquer tecla na janela para fechar...")
        cv2.waitKey(0)
        snapshot_grid.close()
    cv2.destroyAllWindows()

    # Resultado
    print(f"\n✓ Captura noturna completa!")
    print(f"Total de veículos capturados: {len(all_captures)}")
    if save_snapshots:
        print(f"Total de snapshots salvos: {len(all_tracks_with_snapshots)}")

    # Salva CSV de capturas
    csv_path = Path(detections_file).with_name(video_name + "_capturas.csv")
    save_captures_csv(all_captures, str(csv_path), direction_mapping)
    print(f"✓ CSV salvo: {csv_path}")

    # Gera JSON legado
    if save_snapshots and len(all_tracks_with_snapshots) > 0:
        generate_legacy_json(all_tracks_with_snapshots, video_source, snapshots_dir)
    elif save_snapshots:
        print("\n⚠ Nenhuma captura com snapshot - JSON legado não gerado")

    # Marca como processado (.done)
    done_path = Path(detections_file).with_suffix(".done")
    done_path.touch()
    print(f"✓ Marcador .done criado: {done_path}")


def save_captures_csv(
    captures: List[CaptureEntry],
    output_file: str,
    direction_mapping: Optional[Dict[str, str]] = None,
):
    """Salva capturas em arquivo CSV."""
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        f.write(
            "capture_id,class_id,best_frame,bbox_left,bbox_top,bbox_width,bbox_height,"
            "confidence,direction,num_detections,first_frame,last_frame\n"
        )
        for entry in captures:
            track = entry.to_track(direction_mapping)
            bbox = entry.best_bbox
            f.write(
                f"{entry.capture_id},"
                f"{entry.get_majority_class()},"
                f"{entry.best_frame},"
                f"{int(bbox[0])},"
                f"{int(bbox[1])},"
                f"{int(bbox[2])},"
                f"{int(bbox[3])},"
                f"{entry.best_confidence:.6f},"
                f"{track.direction},"
                f"{len(entry.all_detections)},"
                f"{entry.first_frame},"
                f"{entry.last_frame}\n"
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    """Parse argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description="Captura noturna de veículos - snapshot por faixa única com deduplicação por features"
    )
    parser.add_argument("--detections", type=str, required=True, help="Arquivo .blobs com detecções")
    parser.add_argument("--video-source", type=str, required=True, help="Caminho do vídeo original")
    parser.add_argument("--strip-x-min", type=int, default=270, help="Limite esquerdo da faixa de captura (default: 270)")
    parser.add_argument("--strip-x-max", type=int, default=370, help="Limite direito da faixa de captura (default: 370)")
    parser.add_argument("--similarity-threshold", type=float, default=0.75, help="Threshold de similaridade cosseno (default: 0.75)")
    parser.add_argument("--buffer-ttl", type=int, default=30, help="Frames antes de expirar entrada do buffer (default: 30)")
    parser.add_argument("--config", type=str, help="Arquivo de configuração JSON")
    parser.add_argument("--direction-filter", type=str, choices=["left-to-right", "right-to-left", "both"], default="both",
                        help="Filtrar por sentido de deslocamento (default: both)")
    parser.add_argument("--min-detections", type=int, default=1, help="Mínimo de detecções para considerar captura válida (default: 1)")
    parser.add_argument("--view", action="store_true", help="Visualização em tempo real com OpenCV (ESC=sair, Espaço=pausar)")
    parser.add_argument("--debug", action="store_true", help="Modo debug: desenha marcações nas imagens salvas")
    parser.add_argument("--save-snapshots", action="store_true", help="Salvar snapshots dos veículos capturados")
    parser.add_argument("--frame-width", type=int, default=640, help="Largura do frame (default: 640)")
    parser.add_argument("--frame-height", type=int, default=480, help="Altura do frame (default: 480)")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()

    print("=" * 70)
    print("Captura Noturna de Veículos")
    print("=" * 70)

    # Carrega configuração do arquivo se fornecido
    config = {}
    direction_mapping = None
    if args.config:
        config = load_config(args.config)
        direction_mapping = config.get("direction_mapping")

    # Config JSON tem campos novos: capture_strip, similarity_threshold, buffer_ttl
    # CLI tem prioridade sobre config
    capture_strip = config.get("capture_strip", [args.strip_x_min, args.strip_x_max])
    strip_x_min = args.strip_x_min if args.strip_x_min != 270 else capture_strip[0]
    strip_x_max = args.strip_x_max if args.strip_x_max != 370 else capture_strip[1]

    similarity_threshold = (
        args.similarity_threshold
        if args.similarity_threshold != 0.75
        else config.get("similarity_threshold", 0.75)
    )
    buffer_ttl = (
        args.buffer_ttl
        if args.buffer_ttl != 30
        else config.get("buffer_ttl", 30)
    )

    frame_width = args.frame_width if args.frame_width != 640 else config.get("frame_width", 640)
    frame_height = args.frame_height if args.frame_height != 480 else config.get("frame_height", 480)

    # Filtro de direção
    if args.direction_filter != "both":
        direction_filter_raw = args.direction_filter
    else:
        direction_filter_raw = config.get("direction_filter", "both")

    if direction_filter_raw != "both" and direction_mapping:
        filter_key = direction_filter_raw.replace("-", "_")
        direction_filter = direction_mapping.get(filter_key, direction_filter_raw)
    else:
        direction_filter = direction_filter_raw

    # Resumo
    print(f"\nConfiguração:")
    print(f"  Faixa de captura: x=[{strip_x_min}, {strip_x_max}]")
    print(f"  Similaridade threshold: {similarity_threshold}")
    print(f"  Buffer TTL: {buffer_ttl} frames")
    print(f"  Min detecções: {args.min_detections}")
    print(f"  Filtro de direção: {direction_filter}")
    print(f"  Salvar snapshots: {'Sim' if args.save_snapshots else 'Não'}")
    if direction_mapping:
        print(f"  Mapeamento: E→D={direction_mapping.get('left_to_right', 'N/A')} | D→E={direction_mapping.get('right_to_left', 'N/A')}")
    print("=" * 70 + "\n")

    run_night_capture(
        detections_file=args.detections,
        video_source=args.video_source,
        strip_x_min=strip_x_min,
        strip_x_max=strip_x_max,
        similarity_threshold=similarity_threshold,
        buffer_ttl=buffer_ttl,
        save_snapshots=args.save_snapshots,
        debug=args.debug,
        view=args.view,
        direction_mapping=direction_mapping,
        direction_filter=direction_filter,
        min_detections=args.min_detections,
        frame_width=frame_width,
        frame_height=frame_height,
    )

    print("\n" + "=" * 70)
    print("✓ Captura noturna concluída!")
    print("=" * 70)
