"""
Núcleo compartilhado do pipeline (pipeline.py).
Lê o vídeo frame a frame e emite eventos para CLI (main.py) ou web (app.py):
detecção YOLO -> ByteTrack -> CattleCounter -> anotação -> gravação.
"""

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Dict, Iterator, List, Optional

import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm

from src import config
from src.detector import CattleDetector
from src.tracker import CattleTracker
from src.counter import CattleCounter


HudItem = tuple


def draw_hud(
    frame: np.ndarray,
    counts: Dict[str, int],
    current_frame: int,
    total_frames: int,
    current_fps: float,
    enable_linezone: bool,
) -> np.ndarray:
    """Painel superior translúcido com telemetria; quebra linha em vídeo estreito."""
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_DUPLEX

    ui = min(max(min(width, height) / 720.0, 0.6), 2.0)
    margin = int(20 * ui)
    gap_x = int(30 * ui)
    gap_y = int(14 * ui)

    def item(text, scale, color, thick) -> HudItem:
        return (text, scale * ui, color, max(1, round(thick * ui)))

    def size(it: HudItem):
        (w, h), baseline = cv2.getTextSize(it[0], font, it[1], it[3])
        return w, h + baseline

    title = item("MONITORAMENTO AEREO DE BOVINOS", 0.65, config.COLOR_TEXT, 1)
    telemetry = item(
        f"Frame: {current_frame}/{total_frames} | {current_fps:.1f} FPS", 0.55, (200, 200, 200), 1
    )
    metrics: List[HudItem] = [
        item(f"NO QUADRO: {counts['active_in_frame']}", 0.85, config.COLOR_PRIMARY_HUD, 2),
        item(f"TOTAL CONFIRMADO: {counts['confirmed_unique_total']}", 0.85, config.COLOR_ACCENT, 2),
    ]
    if enable_linezone:
        metrics.append(
            item(f"LINE IN: {counts['line_in']} | OUT: {counts['line_out']}", 0.65, (0, 255, 255), 2)
        )

    available = width - 2 * margin
    rows: List[List[HudItem]] = [[]]
    row_width = 0
    for it in metrics:
        w = size(it)[0]
        if rows[-1] and row_width + gap_x + w > available:
            rows.append([])
            row_width = 0
        row_width += (gap_x if rows[-1] else 0) + w
        rows[-1].append(it)

    telemetry_inline = size(title)[0] + gap_x + size(telemetry)[0] <= available
    all_rows = [[title]] + rows + ([] if telemetry_inline else [[telemetry]])

    row_heights = [max(size(it)[1] for it in row) for row in all_rows]
    hud_height = margin + sum(row_heights) + gap_y * (len(all_rows) - 1) + margin // 2

    panel = frame[:hud_height]
    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 0), (width, hud_height), config.COLOR_PANEL_BG, -1)
    cv2.addWeighted(overlay, config.PANEL_OPACITY, panel, 1.0 - config.PANEL_OPACITY, 0, panel)
    cv2.line(frame, (0, hud_height), (width, hud_height), config.COLOR_ACCENT, max(1, round(2 * ui)))

    y = margin
    for row, row_h in zip(all_rows, row_heights):
        baseline_y = y + row_h - int(4 * ui)
        x = margin
        for it in row:
            cv2.putText(frame, it[0], (x, baseline_y), font, it[1], it[2], it[3], cv2.LINE_AA)
            x += size(it)[0] + gap_x
        if row[0] is title and telemetry_inline:
            tx = width - margin - size(telemetry)[0]
            cv2.putText(frame, telemetry[0], (tx, baseline_y), font, telemetry[1], telemetry[2], telemetry[3], cv2.LINE_AA)
        y += row_h + gap_y

    return frame


@dataclass
class PipelineParams:
    """Parâmetros de uma execução (espelha as flags do CLI)."""

    model_path: str = config.MODEL_WEIGHTS
    enable_linezone: bool = config.ENABLE_LINEZONE
    use_slicing: bool = config.USE_SLICING
    confidence: float = config.CONFIDENCE_THRESHOLD
    iou: float = config.IOU_THRESHOLD
    imgsz: int = config.INFERENCE_IMAGE_SIZE
    track_activation: float = config.TRACK_ACTIVATION_THRESHOLD
    min_matching: float = config.MINIMUM_MATCHING_THRESHOLD
    streak_tolerance: int = config.STREAK_GAP_TOLERANCE
    end_frame: Optional[int] = config.END_FRAME
    frame_stride: int = config.FRAME_STRIDE_PRECISE
    preview_width: int = config.APP_PREVIEW_WIDTH


@dataclass
class PipelineResult:
    """Resumo final de uma execução, base do relatório em quartis."""

    frames_processed: int = 0
    total_time: float = 0.0
    avg_fps: float = 0.0
    confirmed_raw: int = 0
    final_total: int = 0
    total_ids: int = 0
    frag: float = 0.0
    static_ids: List[int] = field(default_factory=list)
    line_in: int = 0
    line_out: int = 0
    output_path: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    history: List[Dict[str, int]] = field(default_factory=list)


def _downscale(frame: np.ndarray, max_width: int) -> np.ndarray:
    # Preview leve para a web: reduz largura sem tocar no frame gravado.
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def stream_pipeline(
    input_path: Path,
    output_path: Optional[Path],
    params: PipelineParams,
    show_progress: bool = False,
) -> Iterator[Dict]:
    """Gera eventos de progresso; o último evento é {"done": True, "result": ...}.

    Frames pulados pelo stride exibem o HUD com a última contagem, sem
    tocar no tracker (a persistência conta frames processados).
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Vídeo de entrada não encontrado em:\n{input_path}")

    model_file = Path(params.model_path)
    if model_file.parent != Path(".") and not model_file.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em: {model_file}\n"
            "Baixe o especializado em 'models/yolo11ft.pt' ou rode com --model yolov8n.pt "
            "(nesse caso ajuste CLASSES_OF_INTEREST para [18, 19])."
        )

    stride = max(1, int(params.frame_stride))
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise IOError(f"Falha ao abrir o arquivo de vídeo: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or config.DEFAULT_FPS
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if params.end_frame is not None and 0 < params.end_frame < total_frames:
        total_frames = params.end_frame

    writer = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    detector = CattleDetector(
        model_path=params.model_path,
        use_slicing=params.use_slicing,
        confidence=params.confidence,
        iou=params.iou,
        imgsz=params.imgsz,
    )
    tracker = CattleTracker(
        frame_rate=int(fps),
        track_activation_threshold=params.track_activation,
        minimum_matching_threshold=params.min_matching,
    )
    counter = CattleCounter(
        frame_width=width,
        frame_height=height,
        enable_linezone=params.enable_linezone,
        streak_gap_tolerance=params.streak_tolerance,
    )

    box_annotator = sv.BoxAnnotator(thickness=config.BOX_THICKNESS, color=sv.Color.from_hex("#00BFFF"))
    label_annotator = sv.LabelAnnotator(
        text_scale=0.5, text_thickness=1, text_padding=3,
        text_color=sv.Color.from_hex("#FFFFFF"), color=sv.Color.from_hex("#00BFFF"),
    )
    trace_annotator = sv.TraceAnnotator(
        trace_length=config.TRACE_LENGTH, thickness=config.TRACE_THICKNESS,
        color=sv.Color.from_hex("#FF8C00"),
    )

    counts: Dict[str, int] = {"active_in_frame": 0, "confirmed_unique_total": 0, "line_in": 0, "line_out": 0}
    history: List[Dict[str, int]] = []
    frame_idx = 0
    start_time = time.time()
    last_time = start_time
    proc_fps = 0.0

    try:
        progress = tqdm(total=total_frames, desc="Processando Vídeo", unit="frame", disable=not show_progress)
        while params.end_frame is None or frame_idx < params.end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now = time.time()
            elapsed = now - last_time
            last_time = now
            if elapsed > 0:
                proc_fps = 1.0 / elapsed

            if (frame_idx - 1) % stride == 0:
                detections = detector.detect(frame)
                tracked = tracker.update(detections)
                counts = counter.update(tracked)

                annotated = frame.copy()
                annotated = trace_annotator.annotate(scene=annotated, detections=tracked)
                annotated = box_annotator.annotate(scene=annotated, detections=tracked)
                if tracked.tracker_id is not None and len(tracked.tracker_id) > 0:
                    labels = []
                    for i, tid in enumerate(tracked.tracker_id):
                        conf = f" {tracked.confidence[i]:.2f}" if tracked.confidence is not None and len(tracked.confidence) > i else ""
                        labels.append(f"#{int(tid)}{conf}")
                    annotated = label_annotator.annotate(scene=annotated, detections=tracked, labels=labels)
                annotated = counter.annotate_linezone(annotated)
            else:
                annotated = frame.copy()

            annotated = draw_hud(
                frame=annotated, counts=counts, current_frame=frame_idx,
                total_frames=total_frames, current_fps=proc_fps,
                enable_linezone=params.enable_linezone,
            )
            if writer is not None:
                writer.write(annotated)
            history.append({
                "frame": frame_idx,
                "active": counts["active_in_frame"],
                "confirmed": counts["confirmed_unique_total"],
            })
            progress.update(1)
            yield {
                "done": False,
                "preview": _downscale(annotated, params.preview_width),
                "counts": dict(counts),
                "frame_idx": frame_idx,
                "total_frames": total_frames,
                "fps": proc_fps,
            }
        progress.close()
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    total_time = time.time() - start_time
    static_ids = sorted(counter.static_track_ids())
    final_total = counter.unique_total()
    total_ids = len(counter.id_frame_counts)
    yield {
        "done": True,
        "result": PipelineResult(
            frames_processed=frame_idx,
            total_time=total_time,
            avg_fps=frame_idx / total_time if total_time > 0 else 0,
            confirmed_raw=counts["confirmed_unique_total"],
            final_total=final_total,
            total_ids=total_ids,
            frag=total_ids / final_total if final_total > 0 else 0.0,
            static_ids=static_ids,
            line_in=counts["line_in"],
            line_out=counts["line_out"],
            output_path=str(output_path) if output_path else "",
            width=width,
            height=height,
            fps=fps,
            history=history,
        ),
    }
