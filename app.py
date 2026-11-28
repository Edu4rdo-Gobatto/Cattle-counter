"""
Interface web do contador (app.py).
Upload de qualquer vídeo, painel de contagem ao lado e relatório em PDF por quartil.
"""

from pathlib import Path

import cv2
import streamlit as st

from src import config
from pipeline import PipelineParams, stream_pipeline
from report import build_summary, extract_thumbnails, make_chart, save_csv, save_json, save_pdf

st.set_page_config(page_title="Contador aéreo de bovinos", page_icon="🐄", layout="wide")

# Barra sólida verde-pasto: identidade do campo, sem gradiente nem brilho.
st.markdown(
    """
    <style>
    .faixa-topo { background: #1B5E20; color: #fff; padding: 14px 20px; border-radius: 8px; }
    .faixa-topo h1 { font-size: 1.4rem; margin: 0; }
    .faixa-topo p { margin: 2px 0 0; opacity: 0.9; }
    .total-destaque { font-size: 3rem; font-weight: 700; color: #1B5E20; line-height: 1; }
    .quadro-num { font-size: 2rem; font-weight: 700; }
    </style>
    <div class="faixa-topo"><h1>Contador aéreo de bovinos</h1>
    <p>Envie o vídeo do drone, acompanhe a contagem ao lado e baixe o relatório.</p></div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Parâmetros")
    modo = st.radio("Modo", ["Preciso", "Rápido"],
                    help="Rápido usa imagem menor e pula frames: dobra a velocidade, perde bois pequenos.")
    conf = st.slider("Confiança mínima", 0.05, 0.60, float(config.CONFIDENCE_THRESHOLD), 0.01)
    iou = st.slider("IoU (NMS)", 0.30, 0.90, float(config.IOU_THRESHOLD), 0.05)
    slicing = st.checkbox("Fatiamento SAHI (lento, pega bois pequenos)", value=False)
    linezone = st.checkbox("LineZone (voo retilíneo em corredor)", value=False)

arquivo = st.file_uploader("Vídeo do voo", type=["mp4", "webm", "avi", "mov", "mkv"])

if arquivo is None:
    st.info("Envie um vídeo acima para começar. O processamento roda nesta máquina (CPU).")
    st.stop()

if modo == "Rápido":
    imgsz, stride = config.FAST_IMGSZ, config.FRAME_STRIDE_FAST
else:
    imgsz, stride = config.INFERENCE_IMAGE_SIZE, config.FRAME_STRIDE_PRECISE
st.caption(f"Modo {modo}: imgsz {imgsz}, stride {stride}. O modo fica carimbado no relatório.")

tamanho_mb = len(arquivo.getvalue()) / (1024 * 1024)
if tamanho_mb > config.APP_MAX_UPLOAD_MB:
    st.error(f"Vídeo com {tamanho_mb:.0f} MB excede o limite de {config.APP_MAX_UPLOAD_MB} MB. "
             "Comprima ou corte o vídeo e envie de novo.")
    st.stop()

config.TEMP_DIR.mkdir(parents=True, exist_ok=True)
config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
entrada = config.TEMP_DIR / arquivo.name
entrada.write_bytes(arquivo.getvalue())
base = config.REPORTS_DIR / entrada.stem
saida_mp4 = base.with_name(base.name + "_anotado.mp4")

if not Path(config.MODEL_WEIGHTS).exists():
    st.error("Modelo especializado não encontrado em models/yolo11ft.pt. "
             "Baixe os pesos antes de processar (ver README).")
    st.stop()

anterior = st.session_state.get("relatorio")
if anterior and anterior.get("video_nome") != arquivo.name:
    del st.session_state["relatorio"]

if st.button("Processar vídeo", type="primary"):
    params = PipelineParams(
        enable_linezone=linezone, use_slicing=slicing,
        confidence=conf, iou=iou, imgsz=imgsz, frame_stride=stride,
    )
    col_video, col_painel = st.columns([3, 2])
    with col_video:
        st.subheader("Vídeo anotado")
        slot_video = st.empty()
        barra = st.progress(0.0)
        st.caption("Preview em resolução reduzida; o arquivo baixado sai em resolução cheia.")
    with col_painel:
        st.subheader("Contagem")
        slot_quadro = st.empty()
        slot_total = st.empty()
        slot_info = st.empty()
        st.caption("No quadro por frame (ao vivo)")
        slot_graf = st.empty()

    serie_ativos = []
    resultado = None
    for evento in stream_pipeline(entrada, saida_mp4, params):
        if evento["done"]:
            resultado = evento["result"]
            break
        rgb = cv2.cvtColor(evento["preview"], cv2.COLOR_BGR2RGB)
        slot_video.image(rgb, use_container_width=True)
        cont = evento["counts"]
        slot_quadro.markdown(f"**No quadro**<br><span class='quadro-num'>{cont['active_in_frame']}</span>",
                             unsafe_allow_html=True)
        slot_total.markdown(f"**Total confirmado**<br><span class='total-destaque'>{cont['confirmed_unique_total']}</span>",
                            unsafe_allow_html=True)
        slot_info.caption(f"Frame {evento['frame_idx']}/{evento['total_frames']} | {evento['fps']:.1f} FPS")
        serie_ativos.append(cont["active_in_frame"])
        if len(serie_ativos) % 10 == 0:
            slot_graf.line_chart(serie_ativos, height=140)
        barra.progress(evento["frame_idx"] / max(1, evento["total_frames"]))
    barra.progress(1.0)

    resumo = build_summary(resultado, arquivo.name, Path(config.MODEL_WEIGHTS).name, modo)
    grafico = make_chart(resultado.history, resumo["quartis"], base.with_name(base.name + "_grafico.png"))
    miniaturas = extract_thumbnails(saida_mp4, resumo["quartis"])
    st.session_state["relatorio"] = {
        "video_nome": arquivo.name,
        "resumo": resumo,
        "grafico": str(grafico),
        "miniaturas": miniaturas,
        "csv": str(save_csv(resultado.history, base.with_name(base.name + "_historico.csv"))),
        "json": str(save_json(resumo, base.with_name(base.name + "_resumo.json"))),
        "pdf": str(save_pdf(resumo, grafico, miniaturas,
                            base.with_name(base.name + "_relatorio.pdf"))),
        "video": str(saida_mp4),
    }

if "relatorio" in st.session_state:
    rel = st.session_state["relatorio"]
    resumo = rel["resumo"]
    st.divider()
    st.header("Relatório da análise")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total confirmado", resumo["total_confirmado"])
    c2.metric("IDs criados", resumo["ids_criados"])
    c3.metric("Fragmentação", resumo["fragmentacao"])
    c4.metric("FPS médio", resumo["fps_medio"])

    st.subheader("Contagem por quartil do vídeo")
    st.table([{k: q[k] for k in ("rotulo", "frame_ini", "frame_fim", "novos_confirmados", "pico_ativos", "media_ativos")}
              for q in resumo["quartis"]])
    st.image(rel["grafico"], caption="Bovinos visíveis por frame, com as divisórias dos quartis",
             use_container_width=True)
    if rel["miniaturas"]:
        cols = st.columns(len(rel["miniaturas"]))
        for col, caminho, q in zip(cols, rel["miniaturas"], resumo["quartis"]):
            col.image(caminho, caption=f"{q['rotulo']}: {q['novos_confirmados']} novos",
                      use_container_width=True)

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("Baixar vídeo anotado", data=Path(rel["video"]).read_bytes(),
                       file_name=Path(rel["video"]).name, mime="video/mp4")
    d2.download_button("Baixar relatório PDF", data=Path(rel["pdf"]).read_bytes(),
                       file_name=Path(rel["pdf"]).name, mime="application/pdf")
    d3.download_button("Baixar histórico CSV", data=Path(rel["csv"]).read_bytes(),
                       file_name=Path(rel["csv"]).name, mime="text/csv")
    d4.download_button("Baixar resumo JSON", data=Path(rel["json"]).read_bytes(),
                       file_name=Path(rel["json"]).name, mime="application/json")
    fixos = ", ".join(map(str, resumo["descartados_fixos"])) or "nenhum"
    st.caption(f"Descartados como objeto fixo na tela: {fixos}.")
