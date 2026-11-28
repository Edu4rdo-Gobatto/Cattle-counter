"""
Módulo Tracker (tracker.py)
Encapsula o algoritmo ByteTrack utilizando a biblioteca supervision.
Gerencia a persistência espacial de IDs através de predições de Filtro de Kalman.
"""

import supervision as sv
from src import config


class CattleTracker:
    """Gerenciador de rastreamento de instâncias com ByteTrack."""

    def __init__(
        self,
        track_activation_threshold: float = config.TRACK_ACTIVATION_THRESHOLD,
        lost_track_buffer: int = config.LOST_TRACK_BUFFER,
        minimum_matching_threshold: float = config.MINIMUM_MATCHING_THRESHOLD,
        frame_rate: int = config.DEFAULT_FPS,
        jump_max_shift: float = config.TRACK_JUMP_MAX_SHIFT,
    ):
        print(
            f"[Tracker] Inicializando ByteTrack (LostBuffer: {lost_track_buffer}, "
            f"ActivationThresh: {track_activation_threshold})"
        )
        self.tracker = sv.ByteTrack(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=minimum_matching_threshold,
            frame_rate=frame_rate,
        )
        # Trava anti-salto (T5): remapeia o ID do supervision quando o centro
        # teleporta entre frames consecutivos. IDs divididos ganham números
        # negativos (-1, -2, ...), visíveis como fragmentos no relatório.
        self.jump_max_shift = jump_max_shift
        self._remap: dict = {}
        self._last_center: dict = {}
        self._next_split_id = -1
        self._frame_index = 0

    def update(self, detections: sv.Detections) -> sv.Detections:
        """
        Atualiza o estado do rastreador com as novas detecções do quadro atual.
        
        Args:
            detections: Objeto supervision.Detections do frame atual.
            
        Returns:
            supervision.Detections: Detecções contendo o atributo 'tracker_id' preenchido.
        """
        tracked_detections = self.tracker.update_with_detections(detections)
        if tracked_detections.tracker_id is None:
            return tracked_detections
        self._frame_index += 1
        if self.jump_max_shift > 0:
            self._split_jumps(tracked_detections)
        return tracked_detections

    def _split_jumps(self, tracked: sv.Detections) -> None:
        """Divide o ID quando o centro desloca além do teto entre frames consecutivos."""
        for i, sup_id in enumerate(tracked.tracker_id):
            sup_id = int(sup_id)
            x1, y1, x2, y2 = tracked.xyxy[i]
            cx, cy = (float(x1) + float(x2)) / 2, (float(y1) + float(y2)) / 2
            size = max(float(x2 - x1), float(y2 - y1))
            prev = self._last_center.get(sup_id)
            if prev is not None and prev[2] == self._frame_index - 1 and size > 0:
                dist = ((cx - prev[0]) ** 2 + (cy - prev[1]) ** 2) ** 0.5
                if dist > self.jump_max_shift * size:
                    # Cada salto gera um ID novo: o mesmo sup_id pode
                    # teleportar mais de uma vez (ex. logo reutilizado).
                    self._remap[sup_id] = self._next_split_id
                    self._next_split_id -= 1
            self._last_center[sup_id] = (cx, cy, self._frame_index)
            if sup_id in self._remap:
                tracked.tracker_id[i] = self._remap[sup_id]

    def reset(self):
        """Reinicia os estados internos do tracker."""
        self.tracker.reset()
        self._remap = {}
        self._last_center = {}
        self._next_split_id = -1
        self._frame_index = 0
