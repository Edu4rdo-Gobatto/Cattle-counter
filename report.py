"""
Relatório final da análise (report.py).
Divide o vídeo em quartis temporais e gera gráfico, CSV/JSON e PDF simples.
"""

import csv
import json
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from pipeline import PipelineResult

VERDE_CAMPO = "#2E7D32"
AMBAR = "#B26A00"
CINZA_SOLO = "#5D4037"


def build_quartiles(history: List[Dict[str, int]], n: int = config.QUARTILES) -> List[Dict]:
    """Fatia o histórico em n partes iguais com novos confirmados, pico e média."""
    if not history or n < 1:
        return []
    total = len(history)
    confirmed = [h["confirmed"] for h in history]
    out = []
    for i in range(n):
        start = i * total // n
        end = (i + 1) * total // n - 1
        if end < start:
            continue
        antes = confirmed[start - 1] if start > 0 else 0
        ativos = [history[k]["active"] for k in range(start, end + 1)]
        out.append({
            "indice": i + 1,
            "rotulo": f"Q{i + 1}",
            "frame_ini": history[start]["frame"],
            "frame_fim": history[end]["frame"],
            "frames": end - start + 1,
            "novos_confirmados": max(0, confirmed[end] - antes),
            "pico_ativos": max(ativos) if ativos else 0,
            "media_ativos": round(sum(ativos) / len(ativos), 1) if ativos else 0.0,
        })
    return out


def extract_thumbnails(video_path: Path, quartiles: List[Dict], width: int = config.REPORT_THUMB_WIDTH) -> List[str]:
    """Salva o frame central de cada quartil como PNG e devolve os caminhos."""
    cap = cv2.VideoCapture(str(video_path))
    paths = []
    out_dir = Path(video_path).parent
    for q in quartiles:
        mid = (q["frame_ini"] + q["frame_fim"]) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, mid - 1))
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        if w > width:
            frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
        dest = out_dir / f"{video_path.stem}_q{q['indice']}.jpg"
        cv2.imwrite(str(dest), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        paths.append(str(dest))
    cap.release()
    return paths


def make_chart(history: List[Dict[str, int]], quartiles: List[Dict], dest: Path) -> Path:
    """Curva de bovinos visíveis por frame, com as divisórias dos quartis."""
    frames = [h["frame"] for h in history]
    ativos = [h["active"] for h in history]
    confirmados = [h["confirmed"] for h in history]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(frames, ativos, color=VERDE_CAMPO, linewidth=1.2, label="No quadro (bois/frame)")
    ax.plot(frames, confirmados, color=AMBAR, linewidth=1.0, linestyle="--", label="Confirmados acumulado (bois)")
    for q in quartiles[1:]:
        ax.axvline(q["frame_ini"], color=CINZA_SOLO, linewidth=0.8, linestyle=":",
                   label=f"{q['rotulo']} inicia no frame {q['frame_ini']}")
    ax.set_xlabel("Frame (n)")
    ax.set_ylabel("Bovinos (n)")
    ax.set_title("Bovinos visíveis por frame (pico indica lotação máxima)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.2, linestyle="--")
    fig.text(0.99, 0.01, "Linhas pontilhadas: início de cada quartil (Q2–Q4).",
             ha="right", va="bottom", fontsize=7, color=CINZA_SOLO)
    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)
    return dest


def build_summary(result: PipelineResult, video_name: str, model_name: str, modo: str) -> Dict:
    """Dicionário único com totais e quartis, base do PDF/CSV/JSON."""
    quartiles = build_quartiles(result.history)
    return {
        "video": video_name,
        "modelo": model_name,
        "modo": modo,
        "frames": result.frames_processed,
        "tempo_s": round(result.total_time, 1),
        "fps_medio": round(result.avg_fps, 2),
        "total_confirmado": result.final_total,
        "confirmados_brutos": result.confirmed_raw,
        "ids_criados": result.total_ids,
        "fragmentacao": round(result.frag, 2),
        "descartados_fixos": result.static_ids,
        "line_in": result.line_in,
        "line_out": result.line_out,
        "quartis": quartiles,
    }


def save_csv(history: List[Dict[str, int]], dest: Path) -> Path:
    """Histórico frame a frame para conferência na banca."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "active", "confirmed"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(history)
    return dest


def save_json(summary: Dict, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return dest


def _pdf_fonts(pdf) -> str:
    """Registra DejaVu (Unicode) se existir; devolve a família a usar."""
    reg = Path(config.REPORT_FONT_REGULAR)
    bold = Path(config.REPORT_FONT_BOLD)
    try:
        if reg.exists():
            pdf.add_font("DejaVu", "", str(reg))
            pdf.add_font("DejaVu", "B", str(bold if bold.exists() else reg))
            return "DejaVu"
    except Exception:
        pass
    return "Helvetica"


def save_pdf(summary: Dict, chart_png: Path, thumbs: List[str], dest: Path) -> Path:
    """PDF de 1-2 páginas: capa com totais, tabela dos quartis, gráfico e miniaturas."""
    from fpdf import FPDF

    dest.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=18)
    fam = _pdf_fonts(pdf)
    pdf.add_page()
    pdf.set_font(fam, "B", 18)
    pdf.cell(0, 10, "Contagem aérea de bovinos - relatório", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(fam, "", 10)
    pdf.cell(0, 6, f"Vídeo: {summary['video']}   |   Modelo: {summary['modelo']}   |   Modo: {summary['modo']}",
             new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Frames: {summary['frames']}   Tempo: {summary['tempo_s']}s   FPS médio: {summary['fps_medio']}",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.set_font(fam, "B", 13)
    pdf.cell(0, 8, f"Total confirmado: {summary['total_confirmado']} bovinos", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(fam, "", 10)
    pdf.cell(0, 6, f"IDs criados: {summary['ids_criados']}   Fragmentação: {summary['fragmentacao']}   "
             f"Confirmados brutos: {summary['confirmados_brutos']}",
             new_x="LMARGIN", new_y="NEXT")
    fixos = ", ".join(map(str, summary["descartados_fixos"])) or "nenhum"
    pdf.cell(0, 6, f"Descartados (objeto fixo na tela): {fixos}", new_x="LMARGIN", new_y="NEXT")
    if summary["line_in"] or summary["line_out"]:
        pdf.cell(0, 6, f"LineZone in/out: {summary['line_in']} / {summary['line_out']}",
                 new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font(fam, "B", 12)
    pdf.cell(0, 8, "Contagem por quartil do vídeo", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(fam, "B", 9)
    cols = [("Quartil", 24), ("Frames (ini-fim)", 44), ("Novos (bois)", 30),
            ("Pico (bois)", 28), ("Média (bois/f)", 30)]
    for titulo, larg in cols:
        pdf.cell(larg, 7, titulo, border=1)
    pdf.ln()
    pdf.set_font(fam, "", 9)
    for q in summary["quartis"]:
        pdf.cell(cols[0][1], 7, q["rotulo"], border=1)
        pdf.cell(cols[1][1], 7, f"{q['frame_ini']}-{q['frame_fim']}", border=1)
        pdf.cell(cols[2][1], 7, str(q["novos_confirmados"]), border=1)
        pdf.cell(cols[3][1], 7, str(q["pico_ativos"]), border=1)
        pdf.cell(cols[4][1], 7, str(q["media_ativos"]), border=1)
        pdf.ln()
    pdf.ln(2)

    if Path(chart_png).exists():
        pdf.set_font(fam, "B", 12)
        pdf.cell(0, 8, "Evolução da contagem", new_x="LMARGIN", new_y="NEXT")
        pdf.image(str(chart_png), w=175)
        pdf.ln(2)

    if thumbs:
        pdf.set_font(fam, "B", 12)
        pdf.cell(0, 8, "Amostra de cada quartil (frame central)", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font(fam, "", 9)
        for caminho, q in zip(thumbs, summary["quartis"]):
            if pdf.get_y() > 235:
                pdf.add_page()
            pdf.cell(0, 6, f"{q['rotulo']} - frames {q['frame_ini']}-{q['frame_fim']}: "
                     f"{q['novos_confirmados']} novos, pico {q['pico_ativos']}",
                     new_x="LMARGIN", new_y="NEXT")
            pdf.image(caminho, w=120)
            pdf.ln(2)

    pdf.output(str(dest))
    return dest
