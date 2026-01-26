#!/usr/local/bin/python
"""
DeepSORT Tracking para objetos que entram e saem do campo de visão.

Para cada objeto trackado, salva:
- Frame de melhor visibilidade (maior bbox ou maior confiança)
- Direção do movimento (esquerda->direita ou direita->esquerda)
- Coordenadas do bbox no frame de melhor visibilidade

Um objeto só é considerado válido se:
1. Entra no campo de visão (aparece nas bordas)
2. Permanece por alguns frames (evita falsos positivos)
3. Sai do campo de visão (desaparece)

Uso:
    python tracking_deepsort.py --detections runs/detect/exp/detections.txt --output tracks.txt
"""

import argparse
import json
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import uuid
from datetime import datetime, timedelta
import configparser


class SnapshotGrid:
    """
    Gerencia uma janela de visualização de snapshots em grade 2x3.
    Mantém os últimos 6 snapshots capturados.
    """

    def __init__(self, cell_width: int = 320, cell_height: int = 240, rows: int = 2, cols: int = 3):
        self.cell_width = cell_width
        self.cell_height = cell_height
        self.rows = rows
        self.cols = cols
        self.max_snapshots = rows * cols
        self.snapshots = []  # Lista de imagens (mais recente no final)
        self.window_name = "Snapshots Capturados"

        # Cria imagem preta inicial
        self.grid_image = np.zeros((rows * cell_height, cols * cell_width, 3), dtype=np.uint8)
        self._draw_grid_lines()

    def _draw_grid_lines(self):
        """Desenha linhas de grade na imagem."""
        h, w = self.grid_image.shape[:2]
        color = (50, 50, 50)  # Cinza escuro

        # Linhas horizontais
        for i in range(1, self.rows):
            y = i * self.cell_height
            cv2.line(self.grid_image, (0, y), (w, y), color, 1)

        # Linhas verticais
        for j in range(1, self.cols):
            x = j * self.cell_width
            cv2.line(self.grid_image, (x, 0), (x, h), color, 1)

    def add_snapshot(self, image: np.ndarray, track_id: int = None, direction: str = None):
        """
        Adiciona um novo snapshot à grade.
        Remove o mais antigo se já tiver 6 snapshots.
        """
        # Redimensiona imagem para caber na célula
        resized = cv2.resize(image, (self.cell_width, self.cell_height))

        # Adiciona texto com info do track
        if track_id is not None:
            label = f"ID:{track_id}"
            if direction:
                dir_symbol = "→" if "right" in direction else "←"
                label += f" {dir_symbol}"
            cv2.putText(resized, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Adiciona à lista
        self.snapshots.append(resized)

        # Remove mais antigo se exceder limite
        if len(self.snapshots) > self.max_snapshots:
            self.snapshots.pop(0)

        # Atualiza a grade
        self._update_grid()
        self._show()

    def _update_grid(self):
        """Atualiza a imagem da grade com os snapshots atuais."""
        # Limpa a grade
        self.grid_image = np.zeros((self.rows * self.cell_height, self.cols * self.cell_width, 3), dtype=np.uint8)
        self._draw_grid_lines()

        # Posiciona cada snapshot na grade (mais recente no topo-esquerda, mais antigo no final)
        for idx, snapshot in enumerate(reversed(self.snapshots)):
            row = idx // self.cols
            col = idx % self.cols

            y1 = row * self.cell_height
            y2 = y1 + self.cell_height
            x1 = col * self.cell_width
            x2 = x1 + self.cell_width

            self.grid_image[y1:y2, x1:x2] = snapshot

        # Adiciona contador no canto
        count_text = f"Total: {len(self.snapshots)}/{self.max_snapshots}"
        cv2.putText(self.grid_image, count_text, (10, self.rows * self.cell_height - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def _show(self):
        """Mostra a janela com a grade."""
        cv2.imshow(self.window_name, self.grid_image)
        cv2.waitKey(1)  # Atualiza a janela sem bloquear

    def close(self):
        """Fecha a janela."""
        cv2.destroyWindow(self.window_name)


# Instância global para ser usada no modo debug
_snapshot_grid: Optional['SnapshotGrid'] = None


def get_snapshot_grid() -> SnapshotGrid:
    """Retorna a instância global da grade de snapshots, criando se necessário."""
    global _snapshot_grid
    if _snapshot_grid is None:
        _snapshot_grid = SnapshotGrid()
    return _snapshot_grid


def close_snapshot_grid():
    """Fecha a janela de snapshots se estiver aberta."""
    global _snapshot_grid
    if _snapshot_grid is not None:
        _snapshot_grid.close()
        _snapshot_grid = None


@dataclass
class Track:
    """Representa um objeto sendo trackado"""
    track_id: int
    class_id: int
    first_frame: int = 0
    last_frame: int = 0

    # Lista de detecções (frame_id, bbox, confidence, feature)
    detections: List[Tuple[int, np.ndarray, float, np.ndarray]] = field(default_factory=list)

    # Melhor detecção (frame, bbox, confidence)
    best_frame: int = 0
    best_bbox: np.ndarray = field(default_factory=lambda: np.array([0, 0, 0, 0]))
    best_confidence: float = 0.0

    # Movimento
    direction: str = "unknown"  # "left-to-right", "right-to-left", "unknown"

    # Flags de entrada/saída
    entered: bool = False
    exited: bool = False
    snapshot_saved: bool = False  # Flag para evitar salvar snapshot múltiplas vezes

    # Caminho da foto salva (para JSON legado)
    saved_photo_path: str = ""

    # Contagem de votos por classe (para determinar classe majoritária)
    class_votes: Dict[int, int] = field(default_factory=dict)

    def get_majority_class(self) -> int:
        """Retorna a classe mais votada (detectada mais vezes)"""
        if not self.class_votes:
            return self.class_id
        return max(self.class_votes, key=self.class_votes.get)

    def add_class_vote(self, class_id: int):
        """Adiciona um voto para uma classe"""
        self.class_votes[class_id] = self.class_votes.get(class_id, 0) + 1

    def add_detection(self, frame_id: int, bbox: np.ndarray, confidence: float, feature: np.ndarray, in_roi: bool = True):
        """
        Adiciona uma detecção ao track.

        Args:
            frame_id: ID do frame
            bbox: Bounding box [left, top, width, height]
            confidence: Confiança da detecção
            feature: Feature vector
            in_roi: Se True, a detecção está dentro da ROI (só atualiza best_frame se in_roi=True)
        """
        self.detections.append((frame_id, bbox, confidence, feature))
        self.last_frame = frame_id

        if not self.detections or len(self.detections) == 1:
            self.first_frame = frame_id

        # SÓ atualiza melhor detecção se estiver DENTRO da ROI
        # Isso evita salvar snapshots de objetos fora da região de interesse
        if not in_roi:
            return

        # Atualiza melhor detecção (baseado em área do bbox e confiança)
        bbox_area = bbox[2] * bbox[3]  # width * height
        best_area = self.best_bbox[2] * self.best_bbox[3] if len(self.best_bbox) == 4 else 0

        # Critério: maior área + alta confiança
        score = bbox_area * confidence
        best_score = best_area * self.best_confidence

        if score > best_score:
            self.best_frame = frame_id
            self.best_bbox = bbox.copy()
            self.best_confidence = confidence

    def calculate_direction(self, direction_mapping: Optional[Dict[str, str]] = None):
        """
        Calcula direção do movimento baseado em primeira e última posição.

        Args:
            direction_mapping: Mapeamento opcional {"left_to_right": "AB", "right_to_left": "BA"}
        """
        if len(self.detections) < 2:
            self.direction = "unknown"
            return

        # Posição X do centro do bbox no primeiro e último frame
        first_bbox = self.detections[0][1]  # (frame, bbox, conf, feat)
        last_bbox = self.detections[-1][1]

        first_center_x = first_bbox[0] + first_bbox[2] / 2  # left + width/2
        last_center_x = last_bbox[0] + last_bbox[2] / 2

        # Threshold para considerar movimento (10 pixels)
        if abs(last_center_x - first_center_x) < 10:
            self.direction = "stationary"
            return

        # Determina direção bruta
        if last_center_x > first_center_x:
            raw_direction = "left_to_right"
        else:
            raw_direction = "right_to_left"

        # Aplica mapeamento se fornecido
        if direction_mapping:
            self.direction = direction_mapping.get(raw_direction, raw_direction.replace("_", "-"))
        else:
            self.direction = raw_direction.replace("_", "-")  # Converte para formato antigo

    def get_displacement(self) -> float:
        """
        Calcula o deslocamento total do objeto (distância entre primeira e última posição).

        Returns:
            Distância em pixels entre centro do primeiro e último bbox
        """
        if len(self.detections) < 2:
            return 0.0

        first_bbox = self.detections[0][1]
        last_bbox = self.detections[-1][1]

        first_center_x = first_bbox[0] + first_bbox[2] / 2
        first_center_y = first_bbox[1] + first_bbox[3] / 2
        last_center_x = last_bbox[0] + last_bbox[2] / 2
        last_center_y = last_bbox[1] + last_bbox[3] / 2

        return np.sqrt((last_center_x - first_center_x)**2 + (last_center_y - first_center_y)**2)

    def is_valid(self, min_frames: int = 3, require_entry_exit: bool = False, min_displacement: float = 50.0) -> bool:
        """
        Verifica se o track é válido.

        Args:
            min_frames: Duração mínima em frames
            require_entry_exit: Se True, exige que objeto tenha entrado E saído
            min_displacement: Deslocamento mínimo em pixels (filtra objetos estacionados)
        """
        # Precisa ter duração mínima
        if len(self.detections) < min_frames:
            return False

        # Filtra objetos estacionados (deslocamento muito pequeno)
        displacement = self.get_displacement()
        if displacement < min_displacement:
            return False

        # Se require_entry_exit, precisa ter entrado E saído
        if require_entry_exit:
            return self.entered and self.exited

        # Senão, qualquer track com frames suficientes é válido
        return True


class SimpleTracker:
    """
    Tracker simplificado usando features de similaridade.
    Similar ao DeepSORT mas sem a complexidade do Kalman Filter.
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        feature_threshold: float = 0.5,
        frame_width: int = 1920,
        frame_height: int = 1080,
        entry_exit_margin: int = 50,
        entry_exit_margin_left: int = None,
        entry_exit_margin_right: int = None,
        nms_threshold: float = 0.6,
        allow_class_change: bool = True,
        roi_polygon: List[List[int]] = None,
        roi_check_offset: int = 70
    ):
        """
        Args:
            max_age: Frames máximos sem detecção antes de deletar track
            min_hits: Detecções mínimas para confirmar track
            iou_threshold: Threshold de IoU para matching
            feature_threshold: Threshold de similaridade de features (cosine)
            frame_width: Largura do frame (para detectar entrada/saída)
            frame_height: Altura do frame
            entry_exit_margin: Margem em pixels das bordas (usada se left/right não especificadas)
            entry_exit_margin_left: Margem específica para borda esquerda (para câmera oblíqua)
            entry_exit_margin_right: Margem específica para borda direita (para câmera oblíqua)
            nms_threshold: Threshold de IoU para NMS (merge de duplicatas no mesmo frame)
            allow_class_change: Permite matching entre classes similares (carro/caminhão/ônibus)
            roi_check_offset: Offset do ponto de verificação ROI (0=centro, 100=borda inferior)
                             Valores intermediários (ex: 70) ficam entre centro e borda inferior
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.feature_threshold = feature_threshold
        self.frame_width = frame_width
        self.frame_height = frame_height

        # Margens assimétricas para câmera oblíqua
        self.entry_exit_margin_left = entry_exit_margin_left if entry_exit_margin_left is not None else entry_exit_margin
        self.entry_exit_margin_right = entry_exit_margin_right if entry_exit_margin_right is not None else entry_exit_margin
        self.entry_exit_margin_top = entry_exit_margin
        self.entry_exit_margin_bottom = entry_exit_margin

        self.nms_threshold = nms_threshold
        self.allow_class_change = allow_class_change

        # Offset do ponto de verificação ROI (porcentagem do caminho centro->bottom)
        # 0 = centro do bbox, 100 = borda inferior, valores intermediários ficam entre os dois
        self.roi_check_offset = roi_check_offset
        if roi_check_offset == 0:
            print(f"✓ Verificação de ROI usando CENTRO do bbox (offset=0%)")
        elif roi_check_offset == 100:
            print(f"✓ Verificação de ROI usando BORDA INFERIOR do bbox (offset=100%)")
        else:
            print(f"✓ Verificação de ROI usando offset={roi_check_offset}% (entre centro e borda inferior)")

        # ROI poligonal (se definida, substitui margens)
        self.roi_polygon = roi_polygon
        if roi_polygon:
            self.roi_polygon_np = np.array(roi_polygon, dtype=np.float32)
            print(f"✓ ROI poligonal definida com {len(roi_polygon)} vértices")
            print(f"  Vértices: {roi_polygon}")

            # Calcula centróide do polígono para teste
            centroid_x = np.mean([p[0] for p in roi_polygon])
            centroid_y = np.mean([p[1] for p in roi_polygon])

            # Testa se o centróide está dentro do polígono (deveria estar)
            test_inside = self._point_in_polygon(centroid_x, centroid_y)
            print(f"  Teste: centróide ({centroid_x:.0f}, {centroid_y:.0f}) está dentro? {test_inside}")

            if not test_inside:
                print(f"  ⚠ AVISO: Centróide não está dentro do polígono! Verifique os vértices.")
        else:
            self.roi_polygon_np = None

        # Classes de veículos similares
        # Grupos de classes similares
        # 2=car, 3=motorcycle, 4=vehicle, 5=bus, 7=truck
        # Motos podem ser confundidas com "car"(2) ou "vehicle"(4) pequenos pelo YOLO
        self.similar_classes = {
            frozenset([5, 7]),  # Veículos grandes (ônibus, caminhão)
            frozenset([2, 3, 4])  # Carros, motos e vehicle genérico (YOLO confunde muito)
        }

        self.tracks: List[Track] = []
        self.next_id = 1
        self.frame_count = 0
        self.last_finished_tracks: List[Track] = []  # Tracks finalizados no último update

        # Re-identificação após oclusão
        self.reid_window = 60  # Frames para manter tracks recentes (1-2 segundos)
        self.reid_threshold = 0.7  # Threshold de similaridade para re-identificar
        self.recent_tracks: List[Track] = []  # Tracks finalizados recentemente

    def _classes_are_compatible(self, class1: int, class2: int) -> bool:
        """
        Verifica se duas classes podem ser do mesmo objeto.

        Args:
            class1: Primeira classe
            class2: Segunda classe

        Returns:
            True se as classes podem ser matched
        """
        if not self.allow_class_change:
            return class1 == class2

        # Se são iguais, sempre compatível
        if class1 == class2:
            return True

        # Verifica se estão no mesmo grupo de classes similares
        for similar_group in self.similar_classes:
            if class1 in similar_group and class2 in similar_group:
                return True

        return False

    def update(
        self,
        frame_id: int,
        bboxes: np.ndarray,
        confidences: np.ndarray,
        classes: np.ndarray,
        features: np.ndarray
    ) -> List[Track]:
        """
        Atualiza o tracker com novas detecções.

        Args:
            frame_id: ID do frame atual
            bboxes: Array (N, 4) com [left, top, width, height]
            confidences: Array (N,) com confiânças
            classes: Array (N,) com class IDs
            features: Array (N, feature_dim) com features para matching

        Returns:
            Lista de tracks ativos
        """
        self.frame_count = frame_id
        self.last_finished_tracks = []  # Limpa lista de finalizados do frame anterior

        # Se não há detecções, apenas age os tracks existentes
        if len(bboxes) == 0:
            self.last_finished_tracks = self._age_tracks()
            return self.tracks

        # Aplica NMS para remover detecções duplicadas no mesmo frame
        bboxes, confidences, classes, features = self._apply_nms(
            bboxes, confidences, classes, features
        )

        # Se NMS removeu todas as detecções
        if len(bboxes) == 0:
            self.last_finished_tracks = self._age_tracks()
            return self.tracks

        # Match detecções com tracks existentes
        matched_tracks, unmatched_dets = self._match_detections(
            bboxes, confidences, classes, features
        )

        # Segundo round: tenta recuperar tracks perdidos durante oclusão
        # DESATIVADO temporariamente - estava causando matches excessivos
        # TODO: reativar quando NMS estiver funcionando melhor
        # unmatched_track_indices = set(range(len(self.tracks))) - {t[0] for t in matched_tracks}
        # if unmatched_track_indices and unmatched_dets:
        #     second_round_matches = self._match_by_features_only(
        #         list(unmatched_track_indices), list(unmatched_dets),
        #         bboxes, confidences, classes, features, frame_id
        #     )
        #     matched_tracks.extend(second_round_matches)
        #     for _, det_idx in second_round_matches:
        #         unmatched_dets.remove(det_idx)

        # Atualiza tracks matched
        for track_idx, det_idx in matched_tracks:
            track = self.tracks[track_idx]
            in_roi = self._is_in_roi(bboxes[det_idx])
            track.add_detection(
                frame_id,
                bboxes[det_idx],
                confidences[det_idx],
                features[det_idx],
                in_roi=in_roi  # Só atualiza best_frame se dentro da ROI
            )
            track.add_class_vote(int(classes[det_idx]))  # Vota na classe detectada

            # Verifica se entrou na ROI (marca entered=True quando cruza para dentro)
            if not track.entered:
                was_entered = track.entered
                track.entered = self._is_in_roi(bboxes[det_idx])
                if track.entered and not was_entered:
                    check_x, check_y = self._get_check_point(bboxes[det_idx])
                    print(f"  [ENTERED] Track {track.track_id} ENTROU na ROI no frame {frame_id} | check_point=({check_x:.0f}, {check_y:.0f})")

            # Verifica se saiu do campo (só marca se já entrou antes)
            if track.entered and not track.exited:
                was_exited = track.exited
                track.exited = self._is_exiting(bboxes[det_idx])
                if track.exited and not was_exited:
                    check_x, check_y = self._get_check_point(bboxes[det_idx])
                    print(f"  [EXITED] Track {track.track_id} SAIU da ROI no frame {frame_id} | check_point=({check_x:.0f}, {check_y:.0f})")

        # Cria novos tracks para detecções não matched
        for det_idx in unmatched_dets:
            bbox = bboxes[det_idx]

            # Verifica se está dentro da ROI OU está nas margens (perto das bordas)
            in_roi = self._is_in_roi(bbox)
            in_margin = self._is_in_margin(bbox)

            # SÓ cria track se estiver DENTRO da ROI OU nas margens
            if not in_roi and not in_margin:
                continue  # Ignora detecções completamente fora

            # Primeiro: tenta encontrar track ATIVO com features muito similares
            # (mesmo se classe diferente - YOLO pode classificar errado)
            merged_track = self._find_similar_active_track(
                bbox, features[det_idx], classes[det_idx], frame_id
            )

            if merged_track:
                # Adiciona detecção ao track existente
                merged_track.add_detection(frame_id, bbox, confidences[det_idx], features[det_idx], in_roi=in_roi)
                merged_track.add_class_vote(int(classes[det_idx]))

                # IMPORTANTE: Atualiza flags de entrada/saída (mesmo para MERGE)
                if not merged_track.entered:
                    was_entered = merged_track.entered
                    merged_track.entered = self._is_in_roi(bbox)
                    if merged_track.entered and not was_entered:
                        check_x, check_y = self._get_check_point(bbox)
                        print(f"  [ENTERED-MERGE] Track {merged_track.track_id} ENTROU na ROI no frame {frame_id} | check_point=({check_x:.0f}, {check_y:.0f})")

                if merged_track.entered and not merged_track.exited:
                    was_exited = merged_track.exited
                    merged_track.exited = self._is_exiting(bbox)
                    if merged_track.exited and not was_exited:
                        check_x, check_y = self._get_check_point(bbox)
                        print(f"  [EXITED-MERGE] Track {merged_track.track_id} SAIU da ROI no frame {frame_id} | check_point=({check_x:.0f}, {check_y:.0f})")

                continue  # Não cria novo track

            # Segundo: tenta re-identificar com track recente (após oclusão)
            reidentified_track = self._try_reidentify(
                bbox, confidences[det_idx], classes[det_idx], features[det_idx], frame_id
            )

            if reidentified_track:
                # Ressuscita o track antigo
                reidentified_track.add_detection(
                    frame_id, bbox, confidences[det_idx], features[det_idx], in_roi=in_roi
                )
                reidentified_track.add_class_vote(int(classes[det_idx]))  # Vota na classe
                reidentified_track.exited = False  # Ainda não saiu
                self.tracks.append(reidentified_track)
                # Remove da lista de recentes
                self.recent_tracks = [t for t in self.recent_tracks if t.track_id != reidentified_track.track_id]
            else:
                # Cria novo track
                # entered=True APENAS se está dentro da ROI
                new_track = Track(
                    track_id=self.next_id,
                    class_id=int(classes[det_idx]),
                    entered=in_roi  # True apenas se criado dentro da ROI
                )
                new_track.add_detection(
                    frame_id,
                    bbox,
                    confidences[det_idx],
                    features[det_idx],
                    in_roi=in_roi  # Só atualiza best_frame se dentro da ROI
                )
                new_track.add_class_vote(int(classes[det_idx]))  # Vota na classe inicial

                # Debug: mostra estado inicial do track
                check_x, check_y = self._get_check_point(bbox)
                print(f"  [NEW TRACK] ID:{self.next_id} criado no frame {frame_id} | "
                      f"check_point=({check_x:.0f}, {check_y:.0f}) | in_roi={in_roi} | entered={in_roi}")

                self.tracks.append(new_track)
                self.next_id += 1

        # Remove tracks velhos e armazena finalizados
        finished = self._age_tracks()
        self.last_finished_tracks.extend(finished)

        return self.tracks

    def _match_detections(
        self,
        bboxes: np.ndarray,
        confidences: np.ndarray,
        classes: np.ndarray,
        features: np.ndarray
    ) -> Tuple[List[Tuple[int, int]], List[int]]:
        """
        Faz matching entre tracks existentes e novas detecções.

        Returns:
            (matched_pairs, unmatched_detection_indices)
        """
        if len(self.tracks) == 0:
            return [], list(range(len(bboxes)))

        # Matriz de custo: combina IoU e similaridade de features
        cost_matrix = np.zeros((len(self.tracks), len(bboxes)))

        for t_idx, track in enumerate(self.tracks):
            if len(track.detections) == 0:
                continue

            # Pega última detecção do track
            last_bbox = track.detections[-1][1]
            last_feature = track.detections[-1][3]

            for d_idx in range(len(bboxes)):
                # Verifica compatibilidade de classes
                if not self._classes_are_compatible(track.class_id, classes[d_idx]):
                    cost_matrix[t_idx, d_idx] = 0.0
                    continue

                # Para motos (classe 3 ou 2/4 pequena), usa distância de centroid ao invés de IoU
                # Classes 2/4 podem ser moto mal classificada - usa tamanho do bbox para diferenciar
                track_area = last_bbox[2] * last_bbox[3]
                det_area = bboxes[d_idx][2] * bboxes[d_idx][3]
                track_is_small = track_area < 3500  # Área pequena = provavelmente moto
                det_is_small = det_area < 3500
                is_motorcycle = (track.class_id == 3 or classes[d_idx] == 3 or
                                (track.class_id in [2, 4] and track_is_small) or
                                (classes[d_idx] in [2, 4] and det_is_small))

                # IMPORTANTE: Rejeita match se diferença de área for muito grande
                # Evita confundir moto (área ~1500) com carro (área ~5000)
                area_ratio = max(track_area, det_area) / (min(track_area, det_area) + 1)
                if area_ratio > 2.5:  # Diferença de área > 2.5x = objetos muito diferentes
                    cost_matrix[t_idx, d_idx] = 0.0
                    continue

                if is_motorcycle:
                    # Para motos: prioriza FEATURES sobre distância
                    # Isso resolve o problema de frames com saltos irregulares

                    last_center_x = last_bbox[0] + last_bbox[2] / 2
                    last_center_y = last_bbox[1] + last_bbox[3] / 2
                    det_center_x = bboxes[d_idx][0] + bboxes[d_idx][2] / 2
                    det_center_y = bboxes[d_idx][1] + bboxes[d_idx][3] / 2

                    distance = np.sqrt((det_center_x - last_center_x)**2 + (det_center_y - last_center_y)**2)
                    # Normaliza distância (max 300 pixels - tolerante a saltos)
                    distance_score = max(0, 1 - distance / 300)

                    # Calcula similaridade de features (cosine)
                    feat_sim = self._cosine_similarity(last_feature, features[d_idx])

                    # Para motos: 20% distância, 80% features (prioriza aparência)
                    cost = 0.2 * distance_score + 0.8 * feat_sim
                else:
                    # Para veículos grandes: usa IoU
                    iou = self._calculate_iou(last_bbox, bboxes[d_idx])

                    # Calcula similaridade de features (cosine)
                    feat_sim = self._cosine_similarity(last_feature, features[d_idx])

                    # Custo combinado (média ponderada)
                    # Se mudou de classe, dá peso maior às features
                    if track.class_id != classes[d_idx]:
                        cost = 0.3 * iou + 0.7 * feat_sim  # Prioriza features quando muda classe
                    else:
                        cost = 0.6 * iou + 0.4 * feat_sim  # Balanceado quando é mesma classe

                cost_matrix[t_idx, d_idx] = cost

        # Matching guloso (greedy)
        matched = []
        unmatched_dets = set(range(len(bboxes)))
        unmatched_tracks = set(range(len(self.tracks)))

        # Ordena por melhor custo
        track_det_pairs = []
        for t_idx in range(len(self.tracks)):
            for d_idx in range(len(bboxes)):
                if cost_matrix[t_idx, d_idx] > 0:
                    track_det_pairs.append((t_idx, d_idx, cost_matrix[t_idx, d_idx]))

        track_det_pairs.sort(key=lambda x: x[2], reverse=True)

        # Greedy assignment
        for t_idx, d_idx, cost in track_det_pairs:
            if t_idx in unmatched_tracks and d_idx in unmatched_dets:
                # IMPORTANTE: Verifica IoU/distância E features individualmente
                # Isso previne matches ruins (ex: veículos em direções opostas)
                track = self.tracks[t_idx]
                last_bbox = track.detections[-1][1]
                last_feature = track.detections[-1][3]

                feat_sim = self._cosine_similarity(last_feature, features[d_idx])

                # Para motos, usa distância. Para outros, usa IoU
                # Classes 2/4 pequenas podem ser moto mal classificada
                track_area = last_bbox[2] * last_bbox[3]
                det_area = bboxes[d_idx][2] * bboxes[d_idx][3]
                track_is_small = track_area < 3500
                det_is_small = det_area < 3500
                is_motorcycle = (track.class_id == 3 or classes[d_idx] == 3 or
                                (track.class_id in [2, 4] and track_is_small) or
                                (classes[d_idx] in [2, 4] and det_is_small))

                # Verifica diferença de área - rejeita se muito diferente
                area_ratio = max(track_area, det_area) / (min(track_area, det_area) + 1)
                if area_ratio > 2.5:  # Diferença > 2.5x = objetos diferentes
                    continue

                if is_motorcycle:
                    # Para motos: prioriza FEATURES, tolera distâncias maiores
                    last_center_x = last_bbox[0] + last_bbox[2] / 2
                    last_center_y = last_bbox[1] + last_bbox[3] / 2
                    det_center_x = bboxes[d_idx][0] + bboxes[d_idx][2] / 2
                    det_center_y = bboxes[d_idx][1] + bboxes[d_idx][3] / 2

                    distance = np.sqrt((det_center_x - last_center_x)**2 + (det_center_y - last_center_y)**2)

                    # Distância máxima aumentada para 350 pixels (permite saltos)
                    # MAS só aceita se features forem boas (verifica depois)
                    if distance > 350:
                        continue

                    distance_score = max(0, 1 - distance / 300)
                    spatial_score = distance_score
                else:
                    iou = self._calculate_iou(last_bbox, bboxes[d_idx])

                    # Se IoU for muito baixo (<0.1), objetos estão muito distantes
                    if iou < 0.1:
                        continue

                    spatial_score = iou

                # Verifica direção de movimento (previne match de veículos em sentidos opostos)
                direction_ok = True
                if len(track.detections) >= 3:
                    # Usa direção histórica do track (mais robusta que apenas 2 últimas)
                    first_bbox = track.detections[0][1]
                    curr_bbox = track.detections[-1][1]
                    first_center_x = first_bbox[0] + first_bbox[2] / 2
                    curr_center_x = curr_bbox[0] + curr_bbox[2] / 2
                    track_direction = curr_center_x - first_center_x  # Positivo = direita, Negativo = esquerda

                    # Centro da nova detecção
                    new_center_x = bboxes[d_idx][0] + bboxes[d_idx][2] / 2
                    new_direction = new_center_x - curr_center_x

                    # Se o track já tem direção definida (moveu mais de 30px no total)
                    # e a nova detecção vai na direção oposta (mais de 15px)
                    # Valores aumentados para ser mais tolerante durante cruzamentos
                    if abs(track_direction) > 30 and abs(new_direction) > 15:
                        if (track_direction > 0 and new_direction < 0) or (track_direction < 0 and new_direction > 0):
                            direction_ok = False

                # REGRA: Ambos devem ser razoáveis, não apenas a média ponderada
                # Para motos: PRIORIZA features, tolera distância maior
                # Para outros: IoU razoável + features
                # Direção oposta = não pode ser o mesmo objeto

                if is_motorcycle:
                    # Para motos: aceita se features forem boas (>= 0.4), mesmo com distância maior
                    # OU se ambos forem razoáveis (distância >= 0.1 E features >= 0.35)
                    feat_very_good = feat_sim >= 0.4
                    both_reasonable = (spatial_score >= 0.1 and feat_sim >= 0.35)
                    accept_match = direction_ok and (feat_very_good or both_reasonable or cost >= 0.6)
                else:
                    # Para veículos grandes: mantém regra original
                    spatial_ok = spatial_score >= self.iou_threshold
                    feat_ok = feat_sim >= self.feature_threshold
                    accept_match = direction_ok and ((spatial_ok and feat_ok) or cost >= 0.6)

                if accept_match:
                    matched.append((t_idx, d_idx))
                    unmatched_tracks.remove(t_idx)
                    unmatched_dets.remove(d_idx)

        return matched, list(unmatched_dets)

    def _find_similar_active_track(
        self,
        bbox: np.ndarray,
        feature: np.ndarray,
        class_id: int,
        frame_id: int
    ) -> Optional[Track]:
        """
        Encontra track ativo com features muito similares.
        Usado para mesclar detecções do mesmo objeto com classes diferentes.
        """
        if len(self.tracks) == 0:
            return None

        center_x = bbox[0] + bbox[2] / 2
        best_track = None
        best_sim = 0.0
        best_iou = 0.0

        for track in self.tracks:
            if len(track.detections) < 3:
                continue

            # MERGE só faz sentido se classes são DIFERENTES
            # Se classe é igual, o matching normal deveria ter feito
            if self._classes_are_compatible(track.class_id, class_id):
                continue

            # Verifica direção - nova detecção deve seguir a mesma direção do track
            first_bbox = track.detections[0][1]
            last_bbox = track.detections[-1][1]
            first_center_x = first_bbox[0] + first_bbox[2] / 2
            last_center_x = last_bbox[0] + last_bbox[2] / 2
            track_direction = last_center_x - first_center_x

            new_direction = center_x - last_center_x

            # Se track tem direção definida, nova detecção deve seguir
            if abs(track_direction) > 30:
                if (track_direction > 0 and new_direction < -30) or \
                   (track_direction < 0 and new_direction > 30):
                    continue

            # IMPORTANTE: Verifica IoU - se é o mesmo objeto, bboxes devem se sobrepor
            iou = self._calculate_iou(last_bbox, bbox)
            if iou < 0.3:
                # IoU muito baixo = provavelmente objetos diferentes
                continue

            # Calcula similaridade de features
            track_features = [det[3] for det in track.detections[-5:]]
            avg_feature = np.mean(track_features, axis=0)
            feat_sim = self._cosine_similarity(avg_feature, feature)

            # Threshold MUITO alto para mesclar (precisa ser muito similar)
            # Isso garante que só mescla se for realmente o mesmo objeto
            if feat_sim > best_sim and feat_sim >= 0.95:
                best_sim = feat_sim
                best_iou = iou
                best_track = track

        if best_track:
            # Debug
            GREEN = '\033[92m'
            BOLD = '\033[1m'
            RESET = '\033[0m'
            # Mostra classes: track original e detecção sendo mesclada
            track_cls = best_track.class_id
            print(f"{GREEN}{BOLD}  [MERGE] Frame {frame_id} | Track {best_track.track_id} (cls:{track_cls}) ← Detecção cls:{class_id} "
                  f"| IoU={best_iou:.3f} feat_sim={best_sim:.3f}{RESET}")

        return best_track

    def _match_by_features_only(
        self,
        unmatched_track_indices: List[int],
        unmatched_det_indices: List[int],
        bboxes: np.ndarray,
        confidences: np.ndarray,
        classes: np.ndarray,
        features: np.ndarray,
        frame_id: int
    ) -> List[Tuple[int, int]]:
        """
        Segundo round de matching usando apenas features.
        Útil para recuperar tracks durante oclusões (IoU muito baixo).
        """
        matched = []

        for t_idx in unmatched_track_indices:
            track = self.tracks[t_idx]
            if len(track.detections) < 3:
                continue  # Precisa de histórico para comparar

            # Features médias do track
            track_features = [det[3] for det in track.detections[-5:]]
            avg_feature = np.mean(track_features, axis=0)

            # Posição e direção do track
            first_bbox = track.detections[0][1]
            last_bbox = track.detections[-1][1]
            first_center_x = first_bbox[0] + first_bbox[2] / 2
            last_center_x = last_bbox[0] + last_bbox[2] / 2
            track_direction = last_center_x - first_center_x

            # Se o track já está na margem de SAÍDA, não pode "voltar"
            # Track indo para direita e já na margem direita = não aceita detecções à esquerda
            # Track indo para esquerda e já na margem esquerda = não aceita detecções à direita
            roi_left = self.entry_exit_margin_left
            roi_right = self.frame_width - self.entry_exit_margin_right

            track_exiting_right = track_direction > 30 and last_center_x > roi_right - 50
            track_exiting_left = track_direction < -30 and last_center_x < roi_left + 50

            best_det_idx = None
            best_sim = 0.0

            for d_idx in unmatched_det_indices:
                if d_idx in [m[1] for m in matched]:
                    continue

                # Verifica compatibilidade de classe
                if not self._classes_are_compatible(track.class_id, classes[d_idx]):
                    continue

                # Verifica direção
                new_center_x = bboxes[d_idx][0] + bboxes[d_idx][2] / 2

                # REGRA CRÍTICA: Se track está saindo, nova detecção deve continuar na mesma direção
                if track_exiting_right:
                    # Track saindo pela direita - nova detecção deve estar à direita ou muito perto
                    if new_center_x < last_center_x - 30:
                        continue  # Detecção à esquerda = outro veículo
                elif track_exiting_left:
                    # Track saindo pela esquerda - nova detecção deve estar à esquerda ou muito perto
                    if new_center_x > last_center_x + 30:
                        continue  # Detecção à direita = outro veículo
                elif abs(track_direction) > 30:
                    # Track não está na margem de saída, usa regra normal mais permissiva
                    if track_direction > 0 and new_center_x < last_center_x - 100:
                        continue
                    elif track_direction < 0 and new_center_x > last_center_x + 100:
                        continue

                # Calcula similaridade de features
                feat_sim = self._cosine_similarity(avg_feature, features[d_idx])

                # Threshold mais alto para este round (mais restritivo)
                if feat_sim > best_sim and feat_sim >= 0.75:
                    best_sim = feat_sim
                    best_det_idx = d_idx

            if best_det_idx is not None:
                matched.append((t_idx, best_det_idx))
                # Debug com cor
                MAGENTA = '\033[95m'
                BOLD = '\033[1m'
                RESET = '\033[0m'
                print(f"{MAGENTA}{BOLD}  [OCLUSÃO-MATCH] Track {track.track_id} recuperado no frame {frame_id} "
                      f"(feat_sim={best_sim:.3f}){RESET}")

        return matched

    def _calculate_iou(self, bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        """Calcula Intersection over Union entre dois bboxes em formato ltwh"""
        # Converte para xyxy
        box1 = [bbox1[0], bbox1[1], bbox1[0] + bbox1[2], bbox1[1] + bbox1[3]]
        box2 = [bbox2[0], bbox2[1], bbox2[0] + bbox2[2], bbox2[1] + bbox2[3]]

        # Interseção
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        # União
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        if union == 0:
            return 0.0

        return intersection / union

    def _cosine_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """Calcula similaridade cosseno entre duas features"""
        norm1 = np.linalg.norm(feat1)
        norm2 = np.linalg.norm(feat2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return np.dot(feat1, feat2) / (norm1 * norm2)

    def _apply_nms(
        self,
        bboxes: np.ndarray,
        confidences: np.ndarray,
        classes: np.ndarray,
        features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Aplica Non-Maximum Suppression para remover detecções duplicadas no mesmo frame.

        Args:
            bboxes: Array (N, 4) com [left, top, width, height]
            confidences: Array (N,)
            classes: Array (N,)
            features: Array (N, feature_dim)

        Returns:
            Tupla com arrays filtrados (bboxes, confidences, classes, features)
        """
        if len(bboxes) == 0:
            return bboxes, confidences, classes, features

        # Ordena por confiança (do maior para o menor)
        order = np.argsort(confidences)[::-1]

        keep = []

        while len(order) > 0:
            # Mantém a detecção com maior confiança
            i = order[0]
            keep.append(i)

            if len(order) == 1:
                break

            # Calcula IoU com todas as outras detecções
            ious = np.array([
                self._calculate_iou(bboxes[i], bboxes[j])
                for j in order[1:]
            ])

            # Calcula similaridade de features
            feat_sims = np.array([
                self._cosine_similarity(features[i], features[j])
                for j in order[1:]
            ])

            # Remove detecções muito similares (mesma classe, alto IoU, features similares)
            same_class = classes[order[1:]] == classes[i]
            high_iou = ious > self.nms_threshold
            very_high_iou = ious > 0.8  # IoU muito alto = mesmo objeto com certeza
            high_feat_sim = feat_sims > 0.85  # Features MUITO similares (aumentado de 0.7)

            # Duplicata se:
            # 1. Mesma classe AND alto IoU AND features muito similares, OU
            # 2. IoU muito alto (>0.8) = mesmo objeto independente da classe
            # Caso 2 resolve YOLO detectando mesmo objeto com classes diferentes
            duplicates = (same_class & high_iou & high_feat_sim) | very_high_iou

            # Mantém apenas detecções que NÃO são duplicatas
            order = order[1:][~duplicates]

        # Retorna apenas detecções mantidas
        return bboxes[keep], confidences[keep], classes[keep], features[keep]

    def _point_in_polygon(self, x: float, y: float) -> bool:
        """
        Verifica se ponto (x, y) está dentro do polígono usando ray casting.
        Algoritmo: conta quantas vezes um raio horizontal cruza as arestas.
        """
        if self.roi_polygon_np is None:
            return True

        n = len(self.roi_polygon_np)
        inside = False

        p1x, p1y = self.roi_polygon_np[0]
        for i in range(1, n + 1):
            p2x, p2y = self.roi_polygon_np[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y

        return inside

    def _get_check_point(self, bbox: np.ndarray) -> Tuple[float, float]:
        """
        Retorna o ponto do bbox a ser usado para verificação de ROI.

        Args:
            bbox: [left, top, width, height]

        Returns:
            (x, y) do ponto de verificação
        """
        left, top, width, height = bbox

        # X é sempre o centro horizontal
        check_x = left + width / 2

        # Y depende do offset configurado
        # roi_check_offset: 0 = centro, 50 = metade do caminho, 100 = borda inferior
        center_y = top + height / 2
        bottom_y = top + height

        # Calcula Y baseado no offset (porcentagem do caminho centro->bottom)
        offset_pct = self.roi_check_offset / 100.0
        check_y = center_y + (bottom_y - center_y) * offset_pct

        return check_x, check_y

    def _is_in_roi(self, bbox: np.ndarray) -> bool:
        """
        Verifica se bbox está DENTRO da região de interesse (ROI).
        Se roi_polygon definido, usa verificação ponto-em-polígono.
        Caso contrário, usa margens verticais.

        O ponto do bbox usado é definido por self.roi_check_offset:
        - 0: centro do bbox
        - 100: borda inferior central
        - valores intermediários (ex: 70): entre centro e borda inferior
        """
        check_x, check_y = self._get_check_point(bbox)

        # Se tem polígono definido, usa ponto-em-polígono
        if self.roi_polygon_np is not None:
            return self._point_in_polygon(check_x, check_y)

        # Fallback: usa margens verticais (apenas X, ignora Y)
        in_horizontal_roi = (check_x > self.entry_exit_margin_left and
                            check_x < (self.frame_width - self.entry_exit_margin_right))

        return in_horizontal_roi

    def debug_roi_check(self, bbox: np.ndarray) -> dict:
        """
        Debug: retorna informações detalhadas sobre a verificação de ROI.
        """
        left, top, width, height = bbox
        center_x = left + width / 2
        center_y = top + height / 2
        bottom_x = left + width / 2
        bottom_y = top + height

        check_x, check_y = self._get_check_point(bbox)

        in_roi = self._is_in_roi(bbox)

        return {
            'bbox': [left, top, width, height],
            'center': (center_x, center_y),
            'bottom': (bottom_x, bottom_y),
            'check_point_offset': self.roi_check_offset,
            'check_point': (check_x, check_y),
            'in_roi': in_roi
        }

    def _is_in_margin(self, bbox: np.ndarray) -> bool:
        """
        Verifica se bbox está nas margens de entrada/saída (perto das bordas do frame).
        Isso permite criar tracks de objetos que estão entrando no frame.
        """
        left, top, width, height = bbox
        center_x = left + width / 2
        center_y = top + height / 2

        # Margem de 50 pixels das bordas do frame
        edge_margin = 50

        in_left_edge = center_x <= edge_margin
        in_right_edge = center_x >= (self.frame_width - edge_margin)
        in_top_edge = center_y <= edge_margin
        in_bottom_edge = center_y >= (self.frame_height - edge_margin)

        return in_left_edge or in_right_edge or in_top_edge or in_bottom_edge

    def _is_entering(self, bbox: np.ndarray) -> bool:
        """Verifica se bbox está entrando na ROI (perto das bordas do frame)"""
        left, top, width, height = bbox
        center_x = left + width / 2

        roi_left = self.entry_exit_margin_left
        roi_right = self.frame_width - self.entry_exit_margin_right

        # Margem de tolerância para "quase na ROI"
        near_margin = 100  # pixels

        # Entra pela ESQUERDA se está perto do limite esquerdo da ROI
        # (entre roi_left - near_margin e roi_left)
        entering_left = (roi_left - near_margin) <= center_x < roi_left

        # Entra pela DIREITA se está perto do limite direito da ROI
        # (entre roi_right e roi_right + near_margin)
        entering_right = roi_right < center_x <= (roi_right + near_margin)

        return entering_left or entering_right

    def _is_exiting(self, bbox: np.ndarray) -> bool:
        """
        Verifica se bbox SAIU da ROI (está FORA da região de interesse).
        Com polígono: está fora do polígono = saiu.
        Sem polígono: usa margens verticais.

        O ponto do bbox usado é definido por self.roi_check_offset.
        """
        check_x, check_y = self._get_check_point(bbox)

        # Se tem polígono, saiu = fora do polígono
        if self.roi_polygon_np is not None:
            return not self._point_in_polygon(check_x, check_y)

        # Fallback: margens verticais
        exited_left = check_x < self.entry_exit_margin_left
        exited_right = check_x > (self.frame_width - self.entry_exit_margin_right)

        return exited_left or exited_right

    def _try_reidentify(
        self,
        bbox: np.ndarray,
        confidence: float,
        class_id: int,
        feature: np.ndarray,
        frame_id: int
    ) -> Optional[Track]:
        """
        Tenta re-identificar uma detecção com um track recentemente finalizado.
        Útil para reconectar tracks após oclusão.

        Returns:
            Track re-identificado ou None
        """
        if len(self.recent_tracks) == 0:
            return None

        best_match = None
        best_sim = 0.0
        center_x = bbox[0] + bbox[2] / 2

        # Só tenta re-identificação para detecções DENTRO da ROI
        # Detecções nas margens são provavelmente novos veículos entrando
        roi_left = self.entry_exit_margin_left
        roi_right = self.frame_width - self.entry_exit_margin_right

        if center_x < roi_left or center_x > roi_right:
            print(f"  [REID-SKIP] Detecção em center_x={center_x:.0f} está fora da ROI [{roi_left}, {roi_right}] - não tenta re-identificação")
            return None

        # Debug
        print(f"  [REID-TRY] Tentando re-identificar detecção em center_x={center_x:.0f}, classe={class_id}")
        print(f"  [REID-TRY] Cache tem {len(self.recent_tracks)} tracks: {[t.track_id for t in self.recent_tracks]}")

        for track in self.recent_tracks:
            # Verifica compatibilidade de classe
            if not self._classes_are_compatible(track.class_id, class_id):
                continue

            # Verifica se a direção é consistente
            if len(track.detections) >= 3:
                # Calcula direção do track
                first_bbox = track.detections[0][1]
                last_bbox = track.detections[-1][1]
                first_center_x = first_bbox[0] + first_bbox[2] / 2
                last_center_x = last_bbox[0] + last_bbox[2] / 2
                track_direction = last_center_x - first_center_x

                # Calcula posição esperada baseado na direção
                new_center_x = bbox[0] + bbox[2] / 2

                # Se track ia para direita, nova detecção deve estar à direita
                # Se track ia para esquerda, nova detecção deve estar à esquerda
                if track_direction > 30:  # Indo para direita
                    if new_center_x < last_center_x - 50:  # Nova detecção muito à esquerda
                        print(f"    [REID-SKIP] Track {track.track_id}: direção inconsistente (track→direita, detecção←esquerda)")
                        continue
                elif track_direction < -30:  # Indo para esquerda
                    if new_center_x > last_center_x + 50:  # Nova detecção muito à direita
                        print(f"    [REID-SKIP] Track {track.track_id}: direção inconsistente (track←esquerda, detecção→direita)")
                        continue

            # Calcula similaridade de features usando média das últimas detecções
            # Isso é mais robusto que usar apenas a última
            track_features = [det[3] for det in track.detections[-5:]]  # Últimas 5
            avg_feature = np.mean(track_features, axis=0)

            feat_sim = self._cosine_similarity(avg_feature, feature)

            print(f"    [REID-CHECK] Track {track.track_id}: feat_sim={feat_sim:.3f} (threshold={self.reid_threshold})")

            # Verifica se é melhor match
            if feat_sim > best_sim and feat_sim >= self.reid_threshold:
                best_sim = feat_sim
                best_match = track
            elif feat_sim > best_sim:
                print(f"    [REID-FAIL] Track {track.track_id}: similaridade {feat_sim:.3f} < threshold {self.reid_threshold}")

        if best_match:
            # Cores ANSI para destaque
            CYAN = '\033[96m'
            BOLD = '\033[1m'
            RESET = '\033[0m'
            YELLOW_BG = '\033[43m'
            BLACK = '\033[30m'

            gap = frame_id - best_match.last_frame
            print(f"\n{YELLOW_BG}{BLACK}{BOLD} ★ RE-IDENTIFICAÇÃO ★ {RESET}")
            print(f"{CYAN}{BOLD}  Track {best_match.track_id} RESSUSCITADO no frame {frame_id}{RESET}")
            print(f"{CYAN}  Similaridade: {best_sim:.3f} | Gap: {gap} frames | Direção: {best_match.direction}{RESET}\n")

        return best_match

    def _age_tracks(self, min_frames_for_log: int = 5):
        """
        Remove tracks muito antigos sem detecções recentes.

        Args:
            min_frames_for_log: Duração mínima para logar track finalizado

        Returns:
            Lista de tracks finalizados (para salvar snapshots)
        """
        tracks_to_keep = []
        finished_tracks = []

        for track in self.tracks:
            # Se foi detectado neste frame, mantém
            if track.last_frame == self.frame_count:
                tracks_to_keep.append(track)
            # Se não foi detectado mas ainda está dentro do max_age, mantém
            elif (self.frame_count - track.last_frame) <= self.max_age:
                tracks_to_keep.append(track)
            # Senão, finaliza o track
            else:
                # NÃO marca automaticamente como exited=True
                # Só marca se realmente saiu da ROI (verificado em update())
                track.calculate_direction()

                # Atualiza class_id para a classe majoritária (mais votada)
                track.class_id = track.get_majority_class()

                # Adiciona à lista de finalizados se tiver duração mínima
                if len(track.detections) >= min_frames_for_log:
                    finished_tracks.append(track)

        self.tracks = tracks_to_keep

        # Adiciona tracks finalizados à lista de recentes (para re-identificação)
        for track in finished_tracks:
            # Só adiciona se tiver entrado na ROI e não tiver saído ainda
            # (potencial candidato para re-identificação após oclusão)
            if track.entered and not track.exited:
                self.recent_tracks.append(track)
                print(f"  [REID-CACHE] Track {track.track_id} adicionado ao cache de re-identificação")

        # Limpa tracks muito antigos da lista de recentes
        self.recent_tracks = [
            t for t in self.recent_tracks
            if (self.frame_count - t.last_frame) <= self.reid_window
        ]

        # Loga tracks finalizados
        for track in finished_tracks:
            duration = track.last_frame - track.first_frame + 1
            bbox = track.best_bbox
            print(f"[TRACK FINALIZADO] ID:{track.track_id} | Classe:{track.class_id} | "
                  f"Melhor frame:{track.best_frame} | Bbox:[{int(bbox[0])},{int(bbox[1])},{int(bbox[2])},{int(bbox[3])}] | "
                  f"Confiança:{track.best_confidence:.3f} | Direção:{track.direction} | "
                  f"Duração:{duration} frames ({track.first_frame}-{track.last_frame})")

        return finished_tracks

    def get_completed_tracks(self, min_frames: int = 3, require_entry_exit: bool = False, min_displacement: float = 50.0) -> List[Track]:
        """
        Retorna tracks completos.

        Args:
            min_frames: Duração mínima
            require_entry_exit: Se True, só retorna tracks que entraram E saíram
            min_displacement: Deslocamento mínimo em pixels (filtra estacionados)
        """
        completed = []

        for track in self.tracks:
            track.calculate_direction()

            if track.is_valid(min_frames, require_entry_exit, min_displacement):
                completed.append(track)

        return completed


def load_detections(detections_file: str) -> pd.DataFrame:
    """Carrega arquivo de detecções"""
    print(f"Carregando detecções de: {detections_file}")
    df = pd.read_csv(detections_file)
    print(f"✓ {len(df)} detecções em {df['frame_id'].max() + 1} frames")
    return df


def save_track_snapshot(track: Track, video_cap, snapshots_dir: str, video_name: str = "", color: tuple = (0, 255, 0), debug: bool = False):
    """
    Salva snapshot do frame de melhor visibilidade do track.

    Args:
        track: Track a ser salvo
        video_cap: VideoCapture já aberto (ou caminho do vídeo para compatibilidade)
        snapshots_dir: Diretório de saída
        video_name: Nome do arquivo de vídeo (ex: 000034.dav)
        color: Cor do bbox (BGR)
        debug: Se True, desenha marcações na imagem. Se False, salva imagem limpa.
    """
    # Atualiza class_id para a classe majoritária antes de salvar
    track.class_id = track.get_majority_class()

    # Se recebeu string (caminho), abre vídeo (modo legado)
    if isinstance(video_cap, str):
        cap = cv2.VideoCapture(video_cap)
        should_release = True
        if not cap.isOpened():
            print(f"ERRO: Não foi possível abrir vídeo para snapshot do track {track.track_id}")
            return
    else:
        # Usa VideoCapture já aberto
        cap = video_cap
        should_release = False

    # Vai para o frame de melhor visibilidade
    cap.set(cv2.CAP_PROP_POS_FRAMES, track.best_frame)
    ret, frame = cap.read()

    # Só fecha se abriu nesta função
    if should_release:
        cap.release()

    if not ret or frame is None:
        print(f"ERRO: Não foi possível ler frame {track.best_frame} para track {track.track_id}")
        return

    bbox = track.best_bbox.astype(int)
    left, top, width, height = bbox

    # Desenha marcações apenas em modo debug
    if debug:
        # Retângulo do bbox
        cv2.rectangle(frame, (left, top), (left + width, top + height), color, 3)

        # Label com informações
        label = f"ID:{track.track_id} | Cls:{track.class_id} | Conf:{track.best_confidence:.2f} | {track.direction}"

        # Fundo para o texto
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (left, top - text_height - 10), (left + text_width, top), color, -1)
        cv2.putText(frame, label, (left, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Info adicional no canto
        info_lines = [
            f"Track ID: {track.track_id}",
            f"Classe: {track.class_id}",
            f"Frame: {track.best_frame}",
            f"Confianca: {track.best_confidence:.3f}",
            f"Direcao: {track.direction}",
            f"Duracao: {track.last_frame - track.first_frame + 1} frames",
            f"Periodo: {track.first_frame}-{track.last_frame}"
        ]

        y_offset = 30
        for line in info_lines:
            cv2.putText(frame, line, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_offset += 25

    # Salva imagem com formato legado: {uuid}_{video_name}-{frame}_{x1}_{y1}_{x2}_{y2}.jpg
    import uuid
    uuid_hash = str(uuid.uuid4().int)  # UUID numérico
    x1, y1 = left, top
    x2, y2 = left + width, top + height
    filename = f"{uuid_hash}_{video_name}-{track.best_frame}_{x1}_{y1}_{x2}_{y2}.jpg"
    output_path = Path(snapshots_dir) / filename
    cv2.imwrite(str(output_path), frame)
    print(f"  → Snapshot salvo: {filename}")

    # No modo debug, adiciona snapshot à grade de visualização
    if debug:
        grid = get_snapshot_grid()
        grid.add_snapshot(frame, track_id=track.track_id, direction=track.direction)

    # Retorna informações para o registro legado
    return {
        'filename': filename,
        'output_path': str(output_path),
        'bbox': bbox
    }


def parse_relatorio_agenda(video_dir: Path) -> Tuple[Optional[str], Optional[Dict[str, str]]]:
    """
    Lê o arquivo relatorio_agenda.txt para extrair data e horários dos vídeos.

    Args:
        video_dir: Diretório onde está o vídeo e o relatorio_agenda.txt

    Returns:
        Tupla (data, videos_dict) onde:
        - data: string no formato "DD/MM/YYYY"
        - videos_dict: dicionário {nome_video: horario_inicio}
    """
    relatorio_path = video_dir / "relatorio_agenda.txt"

    if not relatorio_path.exists():
        print(f"⚠ Arquivo relatorio_agenda.txt não encontrado em {video_dir}")
        return None, None

    try:
        config = configparser.ConfigParser()
        config.read(relatorio_path, encoding='latin-1')

        # Extrai data
        data = config.get('INFO', 'data', fallback=None)

        # Extrai vídeos
        videos = {}
        if 'VIDEOS' in config:
            for key, value in config['VIDEOS'].items():
                # Formato: "000000.dav,00:00:00"
                parts = value.split(',')
                if len(parts) == 2:
                    video_name = parts[0].strip()
                    horario = parts[1].strip()
                    videos[video_name] = horario

        print(f"✓ Relatorio agenda lido: data={data}, {len(videos)} vídeos")
        return data, videos

    except Exception as e:
        print(f"⚠ Erro ao ler relatorio_agenda.txt: {e}")
        return None, None


def get_video_fps(video_path: str) -> float:
    """
    Obtém o FPS do vídeo.

    Args:
        video_path: Caminho do vídeo

    Returns:
        FPS do vídeo (default: 20.0)
    """
    try:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        if fps > 0:
            return fps
        else:
            print(f"⚠ FPS inválido ({fps}), usando padrão 20.0")
            return 20.0

    except Exception as e:
        print(f"⚠ Erro ao ler FPS do vídeo: {e}, usando padrão 20.0")
        return 20.0


def calculate_frame_timestamp(frame_number: int, video_start_datetime: datetime, fps: float) -> str:
    """
    Calcula o timestamp de um frame específico.

    Args:
        frame_number: Número do frame
        video_start_datetime: Data/hora de início do vídeo
        fps: Frames por segundo do vídeo

    Returns:
        String no formato "DD/MM/YYYY HH:MM:SS.ffffff"
    """
    # Calcula segundos desde o início do vídeo
    seconds_elapsed = frame_number / fps

    # Adiciona ao timestamp inicial
    frame_datetime = video_start_datetime + timedelta(seconds=seconds_elapsed)

    # Formata no formato legado
    return frame_datetime.strftime("%d/%m/%Y %H:%M:%S.%f")


def translate_class(class_id: int) -> Tuple[str, str]:
    """
    Traduz class_id para classe de veículo e tamanho (em decímetros).

    Classes do modelo:
    0=especial, 1=leves, 2=moto, 3=onibus, 4=passeio, 5=pesados

    Args:
        class_id: ID da classe (0-5)

    Returns:
        Tupla (classe_veic, class_size_dm) onde class_size está em decímetros:
        - "037" = 3.7 metros
        - "020" = 2.0 metros
        - "080" = 8.0 metros
        - "100" = 10.0 metros
        - "250" = 25.0 metros
    """
    # Mapeamento: índice → nome da classe
    class_names = ['especial', 'leves', 'moto', 'onibus', 'passeio', 'pesados']

    # Pega o nome da classe
    if 0 <= class_id < len(class_names):
        name = class_names[class_id]
    else:
        name = "passeio"  # Default

    # Traduz para código legado (comprimento em decímetros)
    if name == "passeio":  # car - 3.7m
        classe_veic = "P1"
        class_size = "037"
    elif name == "onibus":  # bus - 10.0m
        classe_veic = "O1"
        class_size = "100"
    elif name == "moto":  # motorbike - 2.0m
        classe_veic = "M"
        class_size = "020"
    elif name in ["leves", "pesados"]:  # truck - 8.0m
        classe_veic = "C1"
        class_size = "080"
    elif name == "especial":  # train - 25.0m
        classe_veic = "SE1"
        class_size = "250"
    else:  # default - 2.3m
        classe_veic = "P1"
        class_size = "023"

    return classe_veic, class_size


def generate_legacy_json(tracks: List[Track], video_path: str, snapshots_dir: str,
                         equipment_id: int = 0, station_id: int = 25, user_id: int = 17):
    """
    Gera arquivo JSON no formato legado do sistema.

    Formato do registro:
    faixa#data_hora#velocidade#comprimento#path_foto

    Args:
        tracks: Lista de tracks salvos
        video_path: Caminho do vídeo original
        snapshots_dir: Diretório onde foram salvas as fotos
        equipment_id: ID do equipamento
        station_id: ID da estação
        user_id: ID do usuário
    """
    video_path = Path(video_path)
    video_name = video_path.name
    video_dir = video_path.parent

    # Arquivo de saída: {video_name}.json
    output_file = video_dir / f"{video_name}.json"

    # Lê relatorio_agenda.txt
    data_str, videos_dict = parse_relatorio_agenda(video_dir)

    # Obtém FPS e dimensões do vídeo
    fps = get_video_fps(str(video_path))

    # Obtém dimensões do vídeo
    try:
        cap = cv2.VideoCapture(str(video_path))
        video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        print(f"✓ Vídeo: {video_width}x{video_height} @ {fps} FPS")
    except Exception as e:
        print(f"⚠ Erro ao ler dimensões do vídeo: {e}")
        video_width, video_height = 0, 0

    # Determina data/hora de início do vídeo
    video_start_datetime = None
    if data_str and videos_dict and video_name in videos_dict:
        # Extrai horário de início deste vídeo
        horario_inicio = videos_dict[video_name]

        # Combina data + horário
        datetime_str = f"{data_str} {horario_inicio}"
        try:
            video_start_datetime = datetime.strptime(datetime_str, "%d/%m/%Y %H:%M:%S")
            print(f"✓ Data/hora inicial do vídeo: {video_start_datetime.strftime('%d/%m/%Y %H:%M:%S')}")
        except ValueError as e:
            print(f"⚠ Erro ao parsear data/hora: {e}")
            video_start_datetime = None

    # Fallback: usa timestamp atual
    if video_start_datetime is None:
        print(f"⚠ Usando timestamp atual como fallback")
        video_start_datetime = datetime.now()

    # Timestamp para os campos do JSON
    now = datetime.utcnow()
    started_at = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "+0000"
    timestamp = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "+0000"

    # Monta registros
    records = []

    for track in tracks:
        # Faixa: AB=1, BA=2
        if track.direction == "AB":
            faixa = "1"
        elif track.direction == "BA":
            faixa = "2"
        else:
            # Se não foi mapeado, tenta inferir
            if "left" in track.direction.lower() or "right" in track.direction.lower():
                # left-to-right = AB = 1
                faixa = "1" if "left" in track.direction.lower() else "2"
            else:
                faixa = "0"  # Desconhecido

        # Data e hora calculada a partir do frame e FPS
        data_hora = calculate_frame_timestamp(track.best_frame, video_start_datetime, fps)

        # Velocidade (não temos - por enquanto)
        velocidade = "000"

        # Traduz classe para obter comprimento e código da classe
        classe_veic, class_size = translate_class(track.class_id)
        comprimento = class_size

        # Path da foto salva
        if track.saved_photo_path:
            # Extrai nome do arquivo da foto realmente salva
            foto_filename = Path(track.saved_photo_path).name
        else:
            # Fallback: gera nome com hash
            bbox = track.best_bbox.astype(int)
            left, top, width, height = bbox
            x1, y1 = left, top
            x2, y2 = left + width, top + height

            # Gera hash único
            hash_id = str(uuid.uuid4().int)

            # Nome do arquivo
            foto_filename = f"{hash_id}_{video_name}-{track.best_frame}_{x1}_{y1}_{x2}_{y2}.jpg"

        # Path completo (relativo a /nfs)
        # Formato: hot/.../fotos/{video_name}/{filename}
        snapshots_path = Path(snapshots_dir)
        if snapshots_path.is_absolute():
            # Se absoluto, extrai parte após /nfs/
            try:
                relative_path = snapshots_path.relative_to("/nfs")
                foto_path = f"{relative_path}/{foto_filename}"
            except ValueError:
                foto_path = f"{snapshots_dir}/{foto_filename}"
        else:
            # Já é relativo, usa diretamente
            foto_path = f"{snapshots_dir}/{foto_filename}"

        # Monta registro
        # Formato: faixa#data_hora#velocidade#comprimento#path_foto#classe_veic#
        record = f"{faixa}#{data_hora}#{velocidade}#{comprimento}#{foto_path}#{classe_veic}#"
        records.append(record)

    # Junta todos os registros em uma string única (CRLF para sistema legado)
    data_string = "\r\n".join(records)

    # Monta JSON
    legacy_json = {
        "equipment_id": equipment_id,
        "station_id": station_id,
        "user_id": user_id,
        "started_at": started_at,
        "timestamp": timestamp,
        "data": data_string
    }

    # Salva arquivo
    with open(output_file, 'w') as f:
        json.dump(legacy_json, f, indent=2)

    print(f"\n✓ JSON legado salvo: {output_file}")
    print(f"  → {len(records)} registros exportados")

    # Mostra exemplo do primeiro registro (se houver)
    if len(records) > 0:
        print(f"\n  Exemplo de registro:")
        print(f"  {records[0]}")

    return str(output_file)


def load_config(config_file: str) -> Dict:
    """
    Carrega arquivo de configuração JSON.

    Args:
        config_file: Caminho para o arquivo de configuração

    Returns:
        Dicionário com as configurações
    """
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        print(f"✓ Configuração carregada de: {config_file}")
        return config
    except Exception as e:
        print(f"ERRO ao carregar configuração: {e}")
        return {}


def run_tracking(
    detections_file: str,
    output_file: str,
    frame_width: int = 1920,
    frame_height: int = 1080,
    min_track_frames: int = 3,
    entry_exit_margin: int = 100,
    entry_exit_margin_left: int = None,
    entry_exit_margin_right: int = None,
    view: bool = False,
    video_source: str = None,
    require_entry_exit: bool = False,
    save_snapshots: bool = False,
    snapshots_dir: str = "tracks_snapshots",
    allow_class_change: bool = True,
    direction_mapping: Optional[Dict[str, str]] = None,
    start_frame: int = 0,
    direction_filter: str = 'both',
    roi_polygon: List[List[int]] = None,
    debug: bool = False,
    min_displacement: float = 50.0,
    roi_check_offset: int = 70
):
    """
    Executa tracking completo.

    Args:
        detections_file: Arquivo CSV com detecções do YOLOv5
        output_file: Arquivo de saída com tracks
        frame_width: Largura do frame
        frame_height: Altura do frame
        min_track_frames: Mínimo de frames para considerar track válido
        entry_exit_margin: Margem das bordas para detectar entrada/saída
        view: Se True, mostra visualização em tempo real
        video_source: Caminho para o vídeo original (necessário se view=True ou save_snapshots=True)
        save_snapshots: Se True, salva snapshots dos tracks finalizados
        snapshots_dir: Diretório para salvar snapshots
        min_displacement: Deslocamento mínimo em pixels para considerar objeto em movimento (filtra estacionados)
    """
    # Carrega detecções
    df = load_detections(detections_file)

    # Cria diretório de snapshots se necessário
    if save_snapshots:
        # Precisa do vídeo para snapshots
        if video_source is None:
            print("ERRO: --save-snapshots requer --video-source")
            return

        # Cria estrutura: {video_dir}/fotos/{video_name}/
        video_path = Path(video_source)
        video_dir = video_path.parent
        video_name = video_path.name  # Nome completo com extensão (ex: 000034.dav)
        snapshots_path = video_dir / "fotos" / video_name
        snapshots_path.mkdir(parents=True, exist_ok=True)
        snapshots_dir = str(snapshots_path)
        print(f"✓ Snapshots serão salvos em: {snapshots_path}")

    # Descobre dimensão das features
    feature_cols = [col for col in df.columns if col.startswith('feature_')]
    feature_dim = len(feature_cols)
    print(f"Dimensão das features: {feature_dim}")

    # Abre vídeo se view ou save_snapshots está ativo
    cap = None
    cap_for_snapshots = None

    if view or save_snapshots:
        if video_source is None:
            print("ERRO: --view ou --save-snapshots requer --video-source")
            return

        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            print(f"ERRO: Não foi possível abrir o vídeo: {video_source}")
            return

        print(f"✓ Vídeo carregado: {video_source}")

        # Se não tem view mas tem snapshots, usa o mesmo cap
        # Se tem view, cria um cap separado para snapshots (evita conflito de seek)
        if save_snapshots and not view:
            cap_for_snapshots = cap
        elif save_snapshots and view:
            # Abre segundo cap para snapshots (view usa o primeiro)
            cap_for_snapshots = cv2.VideoCapture(video_source)
            if not cap_for_snapshots.isOpened():
                print("AVISO: Não foi possível abrir segundo vídeo para snapshots, usando o mesmo")
                cap_for_snapshots = cap

    # Inicializa tracker
    tracker = SimpleTracker(
        max_age=30,          # Aguarda 30 frames antes de deletar track perdido
        min_hits=3,          # Precisa aparecer em 3 frames para ser confirmado
        iou_threshold=0.3,   # IoU mínimo para matching (0.3 = objetos devem estar próximos)
        feature_threshold=0.4,  # Feature similarity mínimo (0.4 = aparência similar)
        frame_width=frame_width,
        frame_height=frame_height,
        entry_exit_margin=entry_exit_margin,
        entry_exit_margin_left=entry_exit_margin_left,
        entry_exit_margin_right=entry_exit_margin_right,
        allow_class_change=allow_class_change,
        roi_polygon=roi_polygon,
        roi_check_offset=roi_check_offset
    )

    # Loga configuração de margens
    if entry_exit_margin_left or entry_exit_margin_right:
        print(f"✓ Margens assimétricas: Esquerda={tracker.entry_exit_margin_left}px, Direita={tracker.entry_exit_margin_right}px")
    if allow_class_change:
        print(f"✓ Permitindo mudança de classe (carro ↔ caminhão ↔ ônibus)")
    if direction_filter != 'both':
        print(f"✓ Filtro de direção: Apenas {direction_filter}")
    else:
        print(f"✓ Filtro de direção: Ambos sentidos")

    # Processa frame by frame
    num_frames = df['frame_id'].max() + 1
    print(f"\nProcessando {num_frames} frames...")

    all_completed_tracks = []
    all_tracks_with_snapshots = []  # Tracks que salvaram snapshots

    # Cores para diferentes tracks (para visualização)
    np.random.seed(42)
    colors = {}

    def get_color(track_id):
        if track_id not in colors:
            colors[track_id] = tuple(map(int, np.random.randint(0, 255, 3)))
        return colors[track_id]

    # Controle de pausa
    paused = False
    wait_time = 1  # ms para cv2.waitKey (1 = máxima velocidade com display)

    # Ajusta frame inicial
    if start_frame > 0:
        print(f"✓ Pulando para frame {start_frame}...")

    for frame_id in range(start_frame, num_frames):
        # Lê frame do vídeo se view está ativo
        # Pega detecções deste frame
        frame_dets = df[df['frame_id'] == frame_id]

        if len(frame_dets) == 0:
            # Frame sem detecções - pula completamente (não processa, não lê vídeo, não mostra)
            # Apenas age os tracks existentes
            tracker.update(frame_id, np.array([]), np.array([]), np.array([]), np.array([]))
            continue

        # Só lê o frame do vídeo se houver detecções E view estiver ativo
        frame = None
        if view and cap is not None:
            # Busca o frame específico (importante pois pulamos frames sem detecções)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            if not ret:
                print(f"AVISO: Não foi possível ler frame {frame_id}")
                # Continua processamento mesmo se não conseguir ler o frame
                frame = None

        # Extrai dados
        bboxes = frame_dets[['bbox_left', 'bbox_top', 'bbox_width', 'bbox_height']].values
        confidences = frame_dets['confidence'].values
        classes = frame_dets['class_id'].values

        if feature_dim > 0:
            features = frame_dets[feature_cols].values
        else:
            features = np.zeros((len(bboxes), 128))  # Dummy features

        # Update tracker
        tracker.update(frame_id, bboxes, confidences, classes, features)

        # Verifica se algum track acabou de sair da ROI e salva snapshot imediatamente
        if save_snapshots:
            for track in tracker.tracks:
                # Se o track acabou de sair, mostra debug
                if track.exited and len(track.detections) >= min_track_frames:
                    print(f"  [CHECK-SNAPSHOT] ID:{track.track_id} | entered:{track.entered} | "
                          f"exited:{track.exited} | saved:{track.snapshot_saved} | "
                          f"detections:{len(track.detections)}")

                # Se saiu da ROI, tem entrada confirmada, duração mínima e ainda não salvou snapshot
                if (track.exited and track.entered and
                    not track.snapshot_saved and
                    len(track.detections) >= min_track_frames):

                    # Calcula direção antes de salvar
                    track.calculate_direction(direction_mapping)

                    # FILTRO 1: Verifica deslocamento mínimo (filtra veículos estacionados)
                    displacement = track.get_displacement()
                    if displacement < min_displacement:
                        track.snapshot_saved = True  # Marca como processado (não salva)
                        print(f"[FILTRO ESTACIONADO] ID:{track.track_id} | Deslocamento:{displacement:.1f}px < {min_displacement}px - NÃO SALVO")
                        continue

                    # FILTRO 2: Verifica se best_bbox está dentro da ROI
                    if not tracker._is_in_roi(track.best_bbox):
                        track.snapshot_saved = True  # Marca como processado (não salva)
                        check_x, check_y = tracker._get_check_point(track.best_bbox)
                        print(f"[FILTRO ROI] ID:{track.track_id} | check_point=({check_x:.0f},{check_y:.0f}) FORA da ROI - NÃO SALVO")
                        continue

                    # FILTRO 3: Verifica filtro de direção
                    if direction_filter != 'both' and track.direction != direction_filter:
                        track.snapshot_saved = True  # Marca como processado (não salva)
                        print(f"[FILTRO DIREÇÃO] ID:{track.track_id} | Direção:{track.direction} | "
                              f"Filtro:{direction_filter} - NÃO SALVO")
                        continue

                    # Salva snapshot
                    snapshot_info = save_track_snapshot(track, cap_for_snapshots, snapshots_dir, video_name=video_name, debug=debug)
                    if snapshot_info:
                        track.saved_photo_path = snapshot_info['output_path']
                    track.snapshot_saved = True  # Marca como salvo
                    all_tracks_with_snapshots.append(track)  # Adiciona à lista de tracks com snapshots

                    duration = track.last_frame - track.first_frame + 1
                    bbox = track.best_bbox
                    print(f"[SNAPSHOT SALVO] ID:{track.track_id} | Classe:{track.class_id} | "
                          f"Melhor frame:{track.best_frame} | Bbox:[{int(bbox[0])},{int(bbox[1])},{int(bbox[2])},{int(bbox[3])}] | "
                          f"Confiança:{track.best_confidence:.3f} | Direção:{track.direction} | "
                          f"Duração:{duration} frames")

            # GATILHO 2: Salva snapshot de tracks finalizados DENTRO da ROI
            # (objetos que pararam de ser trackeados antes de sair)
            for track in tracker.last_finished_tracks:
                # Se entrou na ROI mas NÃO saiu (finalizou dentro), duração mínima e ainda não salvou
                if (track.entered and not track.exited and
                    not track.snapshot_saved and
                    len(track.detections) >= min_track_frames):

                    # Calcula direção antes de salvar
                    track.calculate_direction(direction_mapping)

                    # FILTRO 1: Verifica deslocamento mínimo (filtra veículos estacionados)
                    displacement = track.get_displacement()
                    if displacement < min_displacement:
                        track.snapshot_saved = True  # Marca como processado (não salva)
                        print(f"[FILTRO ESTACIONADO] ID:{track.track_id} | Deslocamento:{displacement:.1f}px < {min_displacement}px - NÃO SALVO")
                        continue

                    # FILTRO 2: Verifica se best_bbox está dentro da ROI
                    if not tracker._is_in_roi(track.best_bbox):
                        track.snapshot_saved = True  # Marca como processado (não salva)
                        check_x, check_y = tracker._get_check_point(track.best_bbox)
                        print(f"[FILTRO ROI] ID:{track.track_id} | check_point=({check_x:.0f},{check_y:.0f}) FORA da ROI - NÃO SALVO")
                        continue

                    # FILTRO 3: Verifica filtro de direção
                    if direction_filter != 'both' and track.direction != direction_filter:
                        track.snapshot_saved = True  # Marca como processado (não salva)
                        print(f"[FILTRO DIREÇÃO] ID:{track.track_id} | Direção:{track.direction} | "
                              f"Filtro:{direction_filter} - NÃO SALVO")
                        continue

                    # Salva snapshot
                    snapshot_info = save_track_snapshot(track, cap_for_snapshots, snapshots_dir, video_name=video_name, debug=debug)
                    if snapshot_info:
                        track.saved_photo_path = snapshot_info['output_path']
                    track.snapshot_saved = True  # Marca como salvo
                    all_tracks_with_snapshots.append(track)  # Adiciona à lista de tracks com snapshots

                    duration = track.last_frame - track.first_frame + 1
                    bbox = track.best_bbox
                    print(f"[SNAPSHOT SALVO - FINALIZADO DENTRO DA ROI] ID:{track.track_id} | Classe:{track.class_id} | "
                          f"Melhor frame:{track.best_frame} | Bbox:[{int(bbox[0])},{int(bbox[1])},{int(bbox[2])},{int(bbox[3])}] | "
                          f"Confiança:{track.best_confidence:.3f} | Direção:{track.direction} | "
                          f"Duração:{duration} frames")
                else:
                    # Log de debug: track finalizado mas não salvou
                    duration = track.last_frame - track.first_frame + 1
                    if len(track.detections) >= min_track_frames:
                        print(f"[DEBUG] Track finalizado mas não salvou: ID:{track.track_id} | "
                              f"entered:{track.entered} | exited:{track.exited} | "
                              f"snapshot_saved:{track.snapshot_saved} | detections:{len(track.detections)} | "
                              f"Duração:{duration} frames")
                    else:
                        print(f"[DEBUG] Track muito curto (ignorado): ID:{track.track_id} | "
                              f"detections:{len(track.detections)} (min={min_track_frames}) | "
                              f"Duração:{duration} frames")

        # Visualização
        if view and frame is not None:
            # Desenha zonas de entrada/saída
            # Desenha ROI: polígono ou margens
            if tracker.roi_polygon_np is not None:
                # Desenha polígono ROI
                pts = tracker.roi_polygon_np.astype(np.int32).reshape((-1, 1, 2))
                # Área preenchida semi-transparente
                overlay = frame.copy()
                cv2.fillPoly(overlay, [pts], (0, 255, 0))  # Verde
                cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
                # Contorno do polígono
                cv2.polylines(frame, [pts], True, (0, 255, 0), 3)
                # Label
                cv2.putText(frame, f"ROI: {len(tracker.roi_polygon)} vertices", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                # Linhas verticais para margens esquerda e direita
                margin_left = tracker.entry_exit_margin_left
                margin_right = tracker.entry_exit_margin_right
                margin_top = tracker.entry_exit_margin_top
                margin_bottom = tracker.entry_exit_margin_bottom

                # Linha vertical ESQUERDA (vermelha se diferente, amarela se igual)
                left_color = (0, 0, 255) if margin_left != margin_right else (0, 255, 255)
                cv2.line(frame, (margin_left, 0), (margin_left, frame_height), left_color, 3)
                cv2.putText(frame, f"L:{margin_left}px", (margin_left + 5, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, left_color, 2)

                # Linha vertical DIREITA (azul se diferente, amarela se igual)
                right_color = (255, 0, 0) if margin_left != margin_right else (0, 255, 255)
                cv2.line(frame, (frame_width - margin_right, 0),
                        (frame_width - margin_right, frame_height), right_color, 3)
                cv2.putText(frame, f"R:{margin_right}px", (frame_width - margin_right - 80, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, right_color, 2)

                # Linhas horizontais (superior e inferior) - amarelo
                cv2.line(frame, (0, margin_top), (frame_width, margin_top), (0, 255, 255), 2)
                cv2.line(frame, (0, frame_height - margin_bottom),
                        (frame_width, frame_height - margin_bottom), (0, 255, 255), 2)

            # Desenha cada track ativo
            for track in tracker.tracks:
                if len(track.detections) == 0:
                    continue

                # Pega última detecção
                last_frame_id, last_bbox, last_conf, _ = track.detections[-1]

                if last_frame_id != frame_id:
                    continue

                # Coordenadas
                left, top, width, height = last_bbox.astype(int)
                color = get_color(track.track_id)

                # Desenha bbox
                cv2.rectangle(frame, (left, top), (left + width, top + height), color, 2)

                # Desenha ponto de verificação (check_point)
                check_x, check_y = tracker._get_check_point(last_bbox)
                check_x, check_y = int(check_x), int(check_y)
                # Ponto de verificação em VERMELHO (círculo grande)
                cv2.circle(frame, (check_x, check_y), 8, (0, 0, 255), -1)
                # Centro em AZUL (círculo pequeno) para comparação
                center_x = int(left + width / 2)
                center_y = int(top + height / 2)
                cv2.circle(frame, (center_x, center_y), 4, (255, 0, 0), -1)
                # Linha conectando centro ao check_point
                cv2.line(frame, (center_x, center_y), (check_x, check_y), (255, 255, 0), 1)

                # Label com ID do track
                label = f"ID:{track.track_id} cls:{track.class_id}"
                if track.entered and not track.exited:
                    label += " [TRACKING]"
                elif track.entered and track.exited:
                    label += " [EXITED]"

                cv2.putText(frame, label, (left, top - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # Desenha trajetória (últimos 30 pontos)
                if len(track.detections) > 1:
                    points = []
                    for det_frame_id, det_bbox, _, _ in track.detections[-30:]:
                        center_x = int(det_bbox[0] + det_bbox[2] / 2)
                        center_y = int(det_bbox[1] + det_bbox[3] / 2)
                        points.append((center_x, center_y))

                    for i in range(1, len(points)):
                        cv2.line(frame, points[i-1], points[i], color, 2)

            # Info no canto superior
            info_text = f"Frame: {frame_id}/{num_frames} | Tracks: {len(tracker.tracks)} | Completos: {len(all_completed_tracks)}"
            cv2.putText(frame, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Legenda dos pontos de verificação
            cv2.circle(frame, (15, 55), 6, (0, 0, 255), -1)
            cv2.putText(frame, f"= Check point (offset={tracker.roi_check_offset}%)", (25, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.circle(frame, (15, 75), 4, (255, 0, 0), -1)
            cv2.putText(frame, "= Centro do bbox", (25, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # Legenda
            controls_text = "q: sair | p: pausar/retomar | ESPACO: proximo frame (quando pausado)"
            if paused:
                controls_text = "[PAUSADO] " + controls_text
            cv2.putText(frame, controls_text, (10, frame_height - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Mostra frame
            cv2.imshow('DeepSORT Tracking', frame)

            # Controle de teclado
            key = cv2.waitKey(0 if paused else wait_time) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print(f"{'PAUSADO' if paused else 'RETOMADO'}")
            elif key == ord(' ') and paused:
                # Quando pausado, espaço avança para o próximo frame
                pass  # Continua para o próximo frame

        # A cada 100 frames, mostra progresso e remove tracks que JÁ SAIRAM
        if frame_id % 100 == 0:
            # Só considera completos os tracks que JÁ SAIRAM da ROI
            completed = [t for t in tracker.tracks
                        if t.exited and t.entered and len(t.detections) >= min_track_frames]

            # Loga e salva snapshots de tracks completos neste batch
            for track in completed:
                if track.snapshot_saved:
                    continue  # Já foi salvo antes

                track.calculate_direction(direction_mapping)

                # FILTRO 1: Verifica deslocamento mínimo (filtra veículos estacionados)
                displacement = track.get_displacement()
                if displacement < min_displacement:
                    track.snapshot_saved = True  # Marca como processado (não salva)
                    print(f"[FILTRO ESTACIONADO] ID:{track.track_id} | Deslocamento:{displacement:.1f}px < {min_displacement}px - NÃO SALVO")
                    continue

                # FILTRO 2: Verifica se best_bbox está dentro da ROI
                if not tracker._is_in_roi(track.best_bbox):
                    track.snapshot_saved = True  # Marca como processado (não salva)
                    check_x, check_y = tracker._get_check_point(track.best_bbox)
                    print(f"[FILTRO ROI] ID:{track.track_id} | check_point=({check_x:.0f},{check_y:.0f}) FORA da ROI - NÃO SALVO")
                    continue

                # FILTRO 3: Verifica filtro de direção
                if direction_filter != 'both' and track.direction != direction_filter:
                    track.snapshot_saved = True  # Marca como processado (não salva)
                    print(f"[FILTRO DIREÇÃO] ID:{track.track_id} | Direção:{track.direction} | Filtro:{direction_filter} - NÃO SALVO")
                    continue

                duration = track.last_frame - track.first_frame + 1
                bbox = track.best_bbox
                print(f"[TRACK COMPLETO] ID:{track.track_id} | Classe:{track.class_id} | "
                      f"Melhor frame:{track.best_frame} | Bbox:[{int(bbox[0])},{int(bbox[1])},{int(bbox[2])},{int(bbox[3])}] | "
                      f"Confiança:{track.best_confidence:.3f} | Direção:{track.direction} | "
                      f"Duração:{duration} frames ({track.first_frame}-{track.last_frame})")

                # Salva snapshot se habilitado E ainda não foi salvo
                if save_snapshots and not track.snapshot_saved:
                    snapshot_info = save_track_snapshot(track, cap_for_snapshots, snapshots_dir, video_name=video_name, debug=debug)
                    if snapshot_info:
                        track.saved_photo_path = snapshot_info['output_path']
                    track.snapshot_saved = True
                    all_tracks_with_snapshots.append(track)  # Adiciona à lista de tracks com snapshots

            all_completed_tracks.extend(completed)
            # Só remove tracks que JÁ SAIRAM da ROI (não remove tracks ativos!)
            tracker.tracks = [t for t in tracker.tracks if not (t.exited and t.entered and len(t.detections) >= min_track_frames)]

            print(f"  Frame {frame_id}/{num_frames} | Tracks ativos: {len(tracker.tracks)} | Completos: {len(all_completed_tracks)}")

    # Pega tracks restantes que completaram
    final_completed = tracker.get_completed_tracks(min_track_frames, min_displacement=min_displacement)

    # Loga e salva snapshots de tracks finais
    if len(final_completed) > 0:
        print(f"\n=== Tracks Finais ===")
        for track in final_completed:
            if track.snapshot_saved:
                continue  # Já foi salvo antes

            track.calculate_direction(direction_mapping)

            # FILTRO 1: Verifica deslocamento mínimo (filtra veículos estacionados)
            displacement = track.get_displacement()
            if displacement < min_displacement:
                track.snapshot_saved = True  # Marca como processado (não salva)
                print(f"[FILTRO ESTACIONADO] ID:{track.track_id} | Deslocamento:{displacement:.1f}px < {min_displacement}px - NÃO SALVO")
                continue

            # FILTRO 2: Verifica se best_bbox está dentro da ROI
            if not tracker._is_in_roi(track.best_bbox):
                track.snapshot_saved = True  # Marca como processado (não salva)
                check_x, check_y = tracker._get_check_point(track.best_bbox)
                print(f"[FILTRO ROI] ID:{track.track_id} | check_point=({check_x:.0f},{check_y:.0f}) FORA da ROI - NÃO SALVO")
                continue

            # FILTRO 3: Verifica filtro de direção
            if direction_filter != 'both' and track.direction != direction_filter:
                track.snapshot_saved = True  # Marca como processado (não salva)
                print(f"[FILTRO DIREÇÃO] ID:{track.track_id} | Direção:{track.direction} | Filtro:{direction_filter} - NÃO SALVO")
                continue

            duration = track.last_frame - track.first_frame + 1
            bbox = track.best_bbox
            print(f"[TRACK COMPLETO] ID:{track.track_id} | Classe:{track.class_id} | "
                  f"Melhor frame:{track.best_frame} | Bbox:[{int(bbox[0])},{int(bbox[1])},{int(bbox[2])},{int(bbox[3])}] | "
                  f"Confiança:{track.best_confidence:.3f} | Direção:{track.direction} | "
                  f"Duração:{duration} frames ({track.first_frame}-{track.last_frame})")

            # Salva snapshot se habilitado E ainda não foi salvo
            if save_snapshots and not track.snapshot_saved:
                snapshot_info = save_track_snapshot(track, cap_for_snapshots, snapshots_dir, video_name=video_name, debug=debug)
                if snapshot_info:
                    track.saved_photo_path = snapshot_info['output_path']
                track.snapshot_saved = True
                all_tracks_with_snapshots.append(track)  # Adiciona à lista de tracks com snapshots
                # Nota: tracks finais são processados após o loop, então view já está fechado

    all_completed_tracks.extend(final_completed)

    # Fecha vídeo se estava aberto
    if cap is not None:
        cap.release()
    # Fecha cap_for_snapshots se for diferente do cap principal
    if cap_for_snapshots is not None and cap_for_snapshots != cap:
        cap_for_snapshots.release()
    if view:
        cv2.destroyAllWindows()

    # Fecha janela de snapshots se estava em modo debug
    if debug:
        close_snapshot_grid()

    print(f"\n✓ Tracking completo!")
    print(f"Total de tracks válidos: {len(all_completed_tracks)}")
    if save_snapshots:
        print(f"Total de snapshots salvos: {len(all_tracks_with_snapshots)}")

    # Gera JSON legado se houver tracks salvos com snapshots
    if save_snapshots and len(all_tracks_with_snapshots) > 0:
        generate_legacy_json(all_tracks_with_snapshots, video_source, snapshots_dir)
    elif save_snapshots:
        print("\n⚠ Nenhum track com snapshot salvo - JSON legado não gerado")


def save_tracks(tracks: List[Track], output_file: str):
    """Salva tracks em arquivo CSV"""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        # Cabeçalho
        f.write("track_id,class_id,best_frame,bbox_left,bbox_top,bbox_width,bbox_height,confidence,direction,duration_frames,first_frame,last_frame\n")

        # Dados
        for track in tracks:
            bbox = track.best_bbox
            duration = track.last_frame - track.first_frame + 1

            line = (
                f"{track.track_id},"
                f"{track.class_id},"
                f"{track.best_frame},"
                f"{int(bbox[0])},"
                f"{int(bbox[1])},"
                f"{int(bbox[2])},"
                f"{int(bbox[3])},"
                f"{track.best_confidence:.6f},"
                f"{track.direction},"
                f"{duration},"
                f"{track.first_frame},"
                f"{track.last_frame}\n"
            )
            f.write(line)


def parse_args():
    """Parse argumentos da linha de comando"""
    parser = argparse.ArgumentParser(description='DeepSORT-style tracking para objetos que entram e saem')
    parser.add_argument('--detections', type=str, required=True, help='Arquivo de detecções (detections.txt)')
    parser.add_argument('--output', type=str, default='tracks.txt', help='Arquivo de saída com tracks')
    parser.add_argument('--frame-width', type=int, default=1920, help='Largura do frame')
    parser.add_argument('--frame-height', type=int, default=1080, help='Altura do frame')
    parser.add_argument('--min-frames', type=int, default=3, help='Mínimo de frames para track válido')
    parser.add_argument('--margin', type=int, default=100, help='Margem padrão das bordas (pixels)')
    parser.add_argument('--margin-left', type=int, help='Margem da borda ESQUERDA (para câmera oblíqua)')
    parser.add_argument('--margin-right', type=int, help='Margem da borda DIREITA (para câmera oblíqua)')
    parser.add_argument('--allow-class-change', action='store_true', default=True, help='Permite matching entre classes similares (carro/caminhão/ônibus)')
    parser.add_argument('--strict-class', action='store_true', help='NÃO permite mudança de classe (desativa --allow-class-change)')
    parser.add_argument('--view', action='store_true', help='Mostrar tracking em tempo real')
    parser.add_argument('--debug', action='store_true', help='Modo debug: desenha marcações (bbox, labels) nas imagens salvas')
    parser.add_argument('--video-source', type=str, help='Caminho para o vídeo original (necessário com --view ou --save-snapshots)')
    parser.add_argument('--save-snapshots', action='store_true', help='Salvar snapshots dos tracks finalizados')
    parser.add_argument('--snapshots-dir', type=str, default='tracks_snapshots', help='Diretório para salvar snapshots')
    parser.add_argument('--start-frame', type=int, default=0, help='Frame inicial para começar o processamento')
    parser.add_argument('--direction-filter', type=str, choices=['left-to-right', 'right-to-left', 'both'],
                        default='both', help='Filtrar por sentido de deslocamento (default: both)')
    parser.add_argument('--roi-polygon', type=str,
                        help='Vértices do polígono ROI como JSON: "[[x1,y1],[x2,y2],...]"')
    parser.add_argument('--config', type=str, help='Arquivo de configuração JSON (sobrescrito por argumentos da linha de comando)')
    parser.add_argument('--min-displacement', type=float, default=50.0,
                        help='Deslocamento mínimo em pixels para considerar veículo em movimento (filtra estacionados, default: 50)')
    parser.add_argument('--roi-check-offset', type=int, default=70,
                        help='Offset percentual do centro à borda inferior para verificar ROI (0=centro, 100=bottom, default: 70)')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    print("=" * 70)
    print("DeepSORT Tracking - Objetos que Entram e Saem")
    print("=" * 70)

    # Carrega configuração do arquivo se fornecido
    config = {}
    direction_mapping = None
    if args.config:
        print(f"[DEBUG] Carregando configuração de: {args.config}")
        config = load_config(args.config)
        direction_mapping = config.get('direction_mapping')

        # Debug: mostra o que foi carregado
        if config:
            print(f"[DEBUG] Configuração carregada com sucesso")
            if config.get('roi_polygon'):
                print(f"[DEBUG] roi_polygon encontrado: {len(config.get('roi_polygon'))} vértices")
                print(f"[DEBUG] Vértices: {config.get('roi_polygon')}")
            else:
                print(f"[DEBUG] roi_polygon NÃO encontrado na configuração")
                print(f"[DEBUG] Chaves disponíveis: {list(config.keys())}")
        else:
            print(f"[ERRO] Falha ao carregar configuração")
    else:
        print(f"[DEBUG] Nenhum arquivo de configuração especificado (--config)")

    # Linha de comando tem prioridade sobre arquivo de configuração
    frame_width = args.frame_width if args.frame_width != 1920 else config.get('frame_width', 1920)
    frame_height = args.frame_height if args.frame_height != 1080 else config.get('frame_height', 1080)
    margin_left = args.margin_left if args.margin_left is not None else config.get('margin_left')
    margin_right = args.margin_right if args.margin_right is not None else config.get('margin_right')

    # Offset de verificação ROI: CLI tem prioridade sobre config
    roi_check_offset = args.roi_check_offset if args.roi_check_offset != 70 else config.get('roi_check_offset', 70)

    # Filtro de direção: CLI tem prioridade sobre config
    if args.direction_filter != 'both':
        direction_filter_raw = args.direction_filter
        print(f"[CONFIG] Filtro de direção (CLI): {direction_filter_raw}")
    else:
        direction_filter_raw = config.get('direction_filter', 'both')
        if direction_filter_raw != 'both':
            print(f"[CONFIG] Filtro de direção (arquivo): {direction_filter_raw}")
        else:
            print(f"[CONFIG] Filtro de direção: ambas as direções (padrão)")

    # Aplica mapeamento ao filtro de direção (para comparar com track.direction que já está mapeado)
    if direction_filter_raw != 'both' and direction_mapping:
        # Converte "left-to-right" para "left_to_right" para buscar no mapeamento
        filter_key = direction_filter_raw.replace("-", "_")
        direction_filter = direction_mapping.get(filter_key, direction_filter_raw)
        print(f"[CONFIG] Mapeamento aplicado: {direction_filter_raw} → {direction_filter}")
    else:
        direction_filter = direction_filter_raw

    # ROI poligonal: CLI tem prioridade sobre config
    roi_polygon = None
    if args.roi_polygon:
        try:
            roi_polygon = json.loads(args.roi_polygon)
            print(f"[DEBUG] ROI polígono carregado da CLI: {len(roi_polygon)} vértices")
        except json.JSONDecodeError as e:
            print(f"ERRO: Formato inválido para --roi-polygon: {e}")
            print("Use formato JSON: '[[x1,y1],[x2,y2],[x3,y3],...]'")
            exit(1)
    elif config.get('roi_polygon'):
        roi_polygon = config.get('roi_polygon')
        print(f"[DEBUG] ROI polígono carregado do arquivo de config: {len(roi_polygon)} vértices")
    else:
        print(f"[DEBUG] Nenhum ROI polígono definido - usando margens verticais")

    # Resumo da configuração
    print("\n" + "=" * 70)
    print("CONFIGURAÇÃO DO TRACKING")
    print("=" * 70)
    print(f"Frame: {frame_width}x{frame_height}")
    if roi_polygon:
        print(f"ROI: Polígono com {len(roi_polygon)} vértices")
    else:
        print(f"ROI: Margens verticais (esquerda={margin_left or 'padrão'}, direita={margin_right or 'padrão'})")

    if direction_mapping:
        print(f"Mapeamento de direções:")
        print(f"  • Esquerda→Direita = {direction_mapping.get('left_to_right', 'N/A')}")
        print(f"  • Direita→Esquerda = {direction_mapping.get('right_to_left', 'N/A')}")

    if direction_filter != 'both':
        print(f"Filtro de direção: {direction_filter} (apenas este sentido será salvo)")
    else:
        print(f"Filtro de direção: ambas as direções")

    print(f"Duração mínima: {args.min_frames} frames")
    print(f"Deslocamento mínimo: {args.min_displacement}px (filtra veículos estacionados)")
    if roi_check_offset == 0:
        print(f"Ponto de verificação ROI: CENTRO do bbox (offset=0%)")
    elif roi_check_offset == 100:
        print(f"Ponto de verificação ROI: BORDA INFERIOR do bbox (offset=100%)")
    else:
        print(f"Ponto de verificação ROI: offset={roi_check_offset}% (entre centro e borda inferior)")
    print(f"Salvar snapshots: {'Sim' if args.save_snapshots else 'Não'}")
    print(f"Visualização: {'Sim' if args.view else 'Não'}")
    print("=" * 70 + "\n")

    run_tracking(
        detections_file=args.detections,
        output_file=args.output,
        frame_width=frame_width,
        frame_height=frame_height,
        min_track_frames=args.min_frames,
        entry_exit_margin=args.margin,
        entry_exit_margin_left=margin_left,
        entry_exit_margin_right=margin_right,
        view=args.view,
        video_source=args.video_source,
        save_snapshots=args.save_snapshots,
        snapshots_dir=args.snapshots_dir,
        allow_class_change=not args.strict_class,  # Se strict_class=True, então allow=False
        direction_mapping=direction_mapping,
        start_frame=args.start_frame,
        direction_filter=direction_filter,
        roi_polygon=roi_polygon,
        debug=args.debug,
        min_displacement=args.min_displacement,
        roi_check_offset=roi_check_offset
    )

    print("\n" + "=" * 70)
    print("✓ Tracking concluído!")
    print("=" * 70)
