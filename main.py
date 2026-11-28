"""
Pipeline Principal (main.py).
CLI fino sobre pipeline.stream_pipeline: parse de argumentos, janela ao vivo
opcional e resumo no terminal. O laço de detecção/tracking vive em pipeline.py.
"""

import argparse
from pathlib import Path
from typing import Dict, Optional

import cv2

from src import config
from pipeline import PipelineParams, draw_hud, stream_pipeline
from validate import suggest_end_frame

# Reexportado para compatibilidade (testes importam draw_hud de main).
__all__ = ["draw_hud", "process_video"]


def process_video(
    input_path: Path,
    output_path: Path,
    model_path: str = config.MODEL_WEIGHTS,
    enable_linezone: bool = config.ENABLE_LINEZONE,
    show_window: bool = config.SHOW_WINDOW,
    use_slicing: bool = config.USE_SLICING,
    confidence: float = config.CONFIDENCE_THRESHOLD,
    iou: float = config.IOU_THRESHOLD,
    imgsz: int = config.INFERENCE_IMAGE_SIZE,
    track_activation: float = config.TRACK_ACTIVATION_THRESHOLD,
    min_matching: float = config.MINIMUM_MATCHING_THRESHOLD,
    streak_tolerance: int = config.STREAK_GAP_TOLERANCE,
    end_frame: Optional[int] = config.END_FRAME,
):
    """Roda o pipeline completo e grava o vídeo anotado."""
    print(f"\n{'='*70}")
    print("INICIANDO PIPELINE DE CONTAGEM AEREA DE BOVINOS")
    print(f"{'='*70}")
    print(f"Vídeo de Entrada: {input_path}")
    print(f"Vídeo de Saída:   {output_path}")
    print(f"Modelo:           {model_path}")
    print(f"Confiança / IoU:  {confidence:.2f} / {iou:.2f} | imgsz {imgsz}")
    print(f"Tracker:          ativação {track_activation:.2f} | matching {min_matching:.2f} | "
          f"tolerância de falha {streak_tolerance}f")
    print(f"Modo LineZone:    {'ATIVADO' if enable_linezone else 'DESATIVADO (Rastreamento por Persistência)'}")
    print(f"Modo Fatiamento:  {'ATIVADO (SAHI)' if use_slicing else 'DESATIVADO'}")

    params = PipelineParams(
        model_path=model_path,
        enable_linezone=enable_linezone,
        use_slicing=use_slicing,
        confidence=confidence,
        iou=iou,
        imgsz=imgsz,
        track_activation=track_activation,
        min_matching=min_matching,
        streak_tolerance=streak_tolerance,
        end_frame=end_frame,
        preview_width=100000,
    )

    if show_window:
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        print("Janela ao vivo:   [ESPACO] pausa | [F] tela cheia | [Q]/ESC encerra")
    fullscreen = False
    interrupted = False

    counts: Dict[str, int] = {"active_in_frame": 0, "confirmed_unique_total": 0, "line_in": 0, "line_out": 0}
    result = None
    try:
        for event in stream_pipeline(input_path, output_path, params, show_progress=True):
            if event["done"]:
                result = event["result"]
                break
            counts = event["counts"]
            if show_window:
                frame = event["preview"]
                h, w = frame.shape[:2]
                if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                cv2.resizeWindow(config.WINDOW_NAME, int(config.WINDOW_HEIGHT * w / h), config.WINDOW_HEIGHT)
                cv2.imshow(config.WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    key = 0
                    while key not in (ord(" "), ord("q"), 27):
                        key = cv2.waitKey(50) & 0xFF
                if key in (ord("f"), ord("F")):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(
                        config.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                    )
                if key in (ord("q"), 27) or cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    print("\n[INFO] Exibição encerrada pelo usuário.")
                    interrupted = True
                    break
    finally:
        if show_window:
            cv2.destroyAllWindows()

    if result is None:
        print(f"\nInterrompido no frame atual. Contagem parcial: {counts['confirmed_unique_total']}.")
        return counts

    print(f"\n{'='*70}")
    print("PROCESSAMENTO CONCLUIDO COM SUCESSO!")
    print(f"{'='*70}")
    print(f"Frames Processados:       {result.frames_processed}")
    print(f"Tempo Total:              {result.total_time:.2f} s")
    print(f"Velocidade Média da CPU:  {result.avg_fps:.2f} FPS")
    print(f"Bovinos Únicos Validados: {result.final_total}")
    if result.static_ids:
        print(f"Descartados (fixos na tela): {len(result.static_ids)} "
              f"-> IDs {result.static_ids} (confirmados brutos: {result.confirmed_raw})")
    print(f"IDs Criados pelo Tracker: {result.total_ids}")
    if result.final_total > 0:
        print(f"Fragmentação (IDs/conf.): {result.frag:.2f}")
    if enable_linezone:
        print(f"LineZone In / Out:        {result.line_in} / {result.line_out}")
    print(f"Vídeo Anotado Salvo Em:   {Path(result.output_path).resolve()}\n")
    _ = interrupted
    return {
        "active_in_frame": counts["active_in_frame"],
        "confirmed_unique_total": result.final_total,
        "line_in": result.line_in,
        "line_out": result.line_out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sistema de Detecção, Rastreamento e Contagem Aérea de Bovinos."
    )
    parser.add_argument("--input", type=str, default=str(config.INPUT_VIDEO_PATH))
    parser.add_argument("--output", type=str, default=str(config.OUTPUT_VIDEO_PATH))
    parser.add_argument("--model", type=str, default=config.MODEL_WEIGHTS)
    parser.add_argument("--enable-linezone", action="store_true", default=config.ENABLE_LINEZONE)
    parser.add_argument("--show", action="store_true", default=config.SHOW_WINDOW)
    parser.add_argument("--slicing", action="store_true", default=config.USE_SLICING)
    parser.add_argument("--conf", type=float, default=config.CONFIDENCE_THRESHOLD)
    parser.add_argument("--iou", type=float, default=config.IOU_THRESHOLD)
    parser.add_argument("--imgsz", type=int, default=config.INFERENCE_IMAGE_SIZE)
    parser.add_argument("--track-act", type=float, default=config.TRACK_ACTIVATION_THRESHOLD)
    parser.add_argument("--min-match", type=float, default=config.MINIMUM_MATCHING_THRESHOLD)
    parser.add_argument("--streak-tol", type=int, default=config.STREAK_GAP_TOLERANCE)
    parser.add_argument("--end-frame", type=int, default=config.END_FRAME)
    parser.add_argument("--auto-end-frame", action="store_true", default=config.AUTO_END_FRAME,
                        help="Detecta a vinheta final (trecho sem pasto) e usa como --end-frame.")

    args = parser.parse_args()
    end_frame = args.end_frame
    if args.auto_end_frame:
        if end_frame is not None:
            print("[Auto] --end-frame explícito tem prioridade; detecção automática ignorada.")
        else:
            suggested = suggest_end_frame(Path(args.input))
            if suggested is not None:
                end_frame = suggested
    process_video(
        input_path=Path(args.input),
        output_path=Path(args.output),
        model_path=args.model,
        enable_linezone=args.enable_linezone,
        show_window=args.show,
        use_slicing=args.slicing,
        confidence=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        track_activation=args.track_act,
        min_matching=args.min_match,
        streak_tolerance=args.streak_tol,
        end_frame=end_frame,
    )
