"""
Interface web do contador (app.py).
Upload de qualquer vídeo, painel de contagem ao lado e relatório em PDF por quartil.
"""

from collections import deque
from pathlib import Path
import hashlib
import re
import time
import uuid

import cv2
import streamlit as st

from src import config
from pipeline import PipelineParams, stream_pipeline
from report import build_summary, extract_thumbnails, make_chart, save_csv, save_json, save_pdf


def sanitize_stem(name: str) -> str:
    """Devolve só [a-z0-9_-] a partir do nome original (sem extensão)."""
    stem = Path(name).stem.lower()
    stem = re.sub(r"[^a-z0-9_-]+", "_", stem).strip("_")
    return (stem or "video")[:60]


def safe_upload_path(original_name: str) -> Path:
    """Caminho em temp/ com prefixo uuid curto + stem sanitizado (anti-traversal)."""
    ext = Path(original_name).suffix.lower().lstrip(".")
    if ext not in ("mp4", "webm", "avi", "mov", "mkv"):
        ext = "mp4"
    short = uuid.uuid4().hex[:6]
    return config.TEMP_DIR / f"{short}_{sanitize_stem(original_name)}.{ext}"


def file_key(name: str, size_bytes: int) -> str:
    """Chave do session_state por hash nome+tamanho (não só nome)."""
    raw = f"{name}|{size_bytes}".encode("utf-8", "ignore")
    return hashlib.sha1(raw).hexdigest()[:12]


def format_eta(remaining_frames: int, avg_fps: float) -> str:
    if avg_fps <= 0:
        return "--"
    secs = int(remaining_frames / avg_fps)
    if secs < 60:
        return f"{secs}s"
    return f"{secs // 60}min {secs % 60:02d}s"


def main() -> None:
    st.set_page_config(page_title="Contador aéreo de bovinos", page_icon="🐄", layout="wide")

    st.markdown(
        """
        <style>
        .faixa-topo { background: #1B5E20; color: #fff; padding: 14px 20px; border-radius: 8px; }
        .faixa-topo h1 { font-size: 1.4rem; margin: 0; }
        .faixa-topo p { margin: 2px 0 0; opacity: 0.9; }
        .total-destaque { font-size: 3rem; font-weight: 700; color: #1B5E20; line-height: 1; }
        .quadro-num { font-size: 2rem; font-weight: 700; }
        .preview-fixo { min-height: 480px; }
        .wizard { display: flex; gap: 8px; flex-wrap: wrap; margin: 12px 0; }
        .wizard span { padding: 6px 12px; border-radius: 16px; border: 1px solid #2a3d31; font-size: 0.9rem; }
        .wizard .atual { background: #1B5E20; color: #fff; border-color: #1B5E20; }
        .wizard .ok { background: #e8f5e9; color: #1B5E20; }
        @media (max-width: 900px) { .preview-fixo { min-height: 300px; } }
        </style>
        <div class="faixa-topo"><h1>Contador aéreo de bovinos</h1>
        <p>Envie o vídeo do drone, acompanhe a contagem ao lado e baixe o relatório.</p></div>
        """,
        unsafe_allow_html=True,
    )

    rel = st.session_state.get("relatorio")
    etapa = 1
    if st.session_state.get("processando"):
        etapa = 3
    elif rel is not None:
        etapa = 4
    elif st.session_state.get("arquivo_pronto"):
        etapa = 2
    passos = ["1 Enviar", "2 Ajustar", "3 Processar", "4 Relatório"]
    html = '<div class="wizard">'
    for i, nome in enumerate(passos, start=1):
        cls = "atual" if i == etapa else ("ok" if i < etapa else "")
        html += f'<span class="{cls}">{nome}</span>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    with st.sidebar:
        st.header("Parâmetros")
        modo = st.radio("Modo", ["Preciso", "Rápido"],
                        help="Rápido usa imagem menor e pula frames: dobra a velocidade, perde bois pequenos.")
        conf = st.slider("Confiança mínima", 0.05, 0.60, float(config.CONFIDENCE_THRESHOLD), 0.01)
        iou = st.slider("IoU (NMS)", 0.30, 0.90, float(config.IOU_THRESHOLD), 0.05)
        slicing = st.checkbox("Fatiamento SAHI (lento, pega bois pequenos)", value=False)
        linezone = st.checkbox("LineZone (voo retilíneo em corredor)", value=False)
        hud = st.checkbox("Mostrar HUD no vídeo", value=bool(config.HUD_ENABLED))
        st.caption("Modo e parâmetros ficam carimbados no relatório.")

    arquivo = st.file_uploader("Vídeo do voo", type=["mp4", "webm", "avi", "mov", "mkv"])

    if arquivo is None:
        st.info("Envie um vídeo acima para começar. O processamento roda nesta máquina (CPU).")
        exemplo = Path(config.APP_SAMPLE_VIDEO)
        if exemplo.exists():
            st.subheader("Exemplo curto")
            st.video(str(exemplo))
            st.caption(f"Sem vídeo em mãos? Teste com {exemplo.name} (demonstração).")
        else:
            st.caption("Dica para a demo: deixe um vídeo curto (30–60s) separado como plano B.")
        st.stop()

    if modo == "Rápido":
        imgsz, stride = config.FAST_IMGSZ, config.FRAME_STRIDE_FAST
    else:
        imgsz, stride = config.INFERENCE_IMAGE_SIZE, config.FRAME_STRIDE_PRECISE
    st.caption(f"Modo {modo}: imgsz {imgsz}, stride {stride}. O modo fica carimbado no relatório.")

    # Salva o upload em chunks (sem carregar tudo na RAM) e chaveia por nome+tamanho.
    # O caminho fica no session_state por chave: reruns (slider/checkbox) reutilizam
    # o arquivo já salvo em vez de gravar outra cópia de dezenas de MB em temp/.
    config.TEMP_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        tamanho_up = int(getattr(arquivo, "size", 0) or 0)
    except Exception:
        tamanho_up = 0
    if tamanho_up <= 0:
        try:
            tamanho_up = len(arquivo.getvalue())
        except Exception:
            tamanho_up = 0
    if tamanho_up == 0:
        st.error("O arquivo chegou vazio. Envie outro vídeo.")
        st.stop()
    if tamanho_up > config.APP_MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"Vídeo com {tamanho_up / 1024 / 1024:.0f} MB excede o limite de {config.APP_MAX_UPLOAD_MB} MB. "
                 "Comprima ou corte o vídeo e envie de novo.")
        st.stop()

    chave = file_key(arquivo.name, tamanho_up)
    cache = st.session_state.setdefault("upload_cache", {})
    entrada_cached = cache.get(chave)
    if entrada_cached and Path(entrada_cached).exists():
        entrada = Path(entrada_cached)
        tamanho = tamanho_up
    else:
        entrada = safe_upload_path(arquivo.name)
        tamanho = 0
        try:
            arquivo.seek(0)
            with open(entrada, "wb") as f:
                while True:
                    bloco = arquivo.read(config.APP_CHUNK_BYTES)
                    if not bloco:
                        break
                    f.write(bloco)
                    tamanho += len(bloco)
                    if tamanho > config.APP_MAX_UPLOAD_MB * 1024 * 1024:
                        break
            arquivo.seek(0)
        except Exception:
            try:
                entrada.unlink(missing_ok=True)
            except Exception:
                pass
            st.error("Não consegui salvar o vídeo enviado. Tente outro arquivo.")
            st.stop()
        if tamanho == 0:
            try:
                entrada.unlink(missing_ok=True)
            except Exception:
                pass
            st.error("O arquivo chegou vazio. Envie outro vídeo.")
            st.stop()
        if tamanho > config.APP_MAX_UPLOAD_MB * 1024 * 1024:
            try:
                entrada.unlink(missing_ok=True)
            except Exception:
                pass
            st.error(f"Vídeo com {tamanho / 1024 / 1024:.0f} MB excede o limite de {config.APP_MAX_UPLOAD_MB} MB. "
                     "Comprima ou corte o vídeo e envie de novo.")
            st.stop()
        # Apaga a entrada anterior desta sessão e evita acumular cópias em temp/.
        anterior_path = st.session_state.get("entrada_atual")
        if anterior_path and anterior_path != str(entrada):
            try:
                p_old = Path(anterior_path)
                if p_old.exists() and p_old.resolve().is_relative_to(config.TEMP_DIR.resolve()):
                    p_old.unlink()
            except Exception:
                pass
        cache[chave] = str(entrada)
        st.session_state["entrada_atual"] = str(entrada)
        while len(cache) > 3:
            try:
                velha, _ = next(iter(cache.items()))
                p_velha = Path(cache.pop(velha))
                if p_velha.exists() and p_velha.resolve().is_relative_to(config.TEMP_DIR.resolve()):
                    if str(p_velha) != str(entrada):
                        p_velha.unlink()
            except Exception:
                break

    st.session_state["arquivo_pronto"] = True
    anterior = st.session_state.get("relatorio")
    if anterior and anterior.get("chave") != chave:
        st.session_state.pop("relatorio", None)
        rel = None

    if not Path(config.MODEL_WEIGHTS).exists():
        st.error("Modelo especializado não encontrado em models/yolo11ft.pt. "
                 "Baixe os pesos antes de processar (ver README).")
        st.stop()

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        processar = st.button("Processar vídeo", type="primary")
    with col_btn2:
        if st.button("Limpar temporários"):
            n = 0
            try:
                for p in config.TEMP_DIR.glob("*"):
                    try:
                        p.unlink()
                        n += 1
                    except Exception:
                        pass
            except Exception:
                pass
            st.session_state.pop("relatorio", None)
            st.session_state.pop("arquivo_pronto", None)
            st.success(f"Temporários limpos ({n} arquivos em temp/).")
            st.stop()

    if processar:
        st.session_state["processando"] = True
        params = PipelineParams(
            enable_linezone=linezone, use_slicing=slicing,
            confidence=conf, iou=iou, imgsz=imgsz, frame_stride=stride,
            show_hud=hud,
        )
        base = config.REPORTS_DIR / entrada.stem
        saida_mp4 = base.with_name(base.name + "_anotado.mp4")
        col_video, col_painel = st.columns([3, 2])
        with col_video:
            st.subheader("Vídeo anotado")
            slot_video = st.empty()
            barra = st.progress(0.0)
            st.caption("Preview em resolução reduzida e altura fixa; o arquivo baixado sai em resolução cheia.")
        with col_painel:
            st.subheader("Contagem")
            slot_quadro = st.empty()
            slot_total = st.empty()
            slot_info = st.empty()
            st.caption("No quadro por frame (ao vivo)")
            slot_graf = st.empty()

        serie_ativos = []
        velocidades = deque(maxlen=20)
        resultado = None
        t0 = time.time()
        st.caption("Não interrompa nem feche a aba durante o processamento.")
        try:
            for evento in stream_pipeline(entrada, saida_mp4, params):
                if evento["done"]:
                    resultado = evento["result"]
                    break
                velocidades.append(max(0.01, float(evento["fps"])))
                avg_fps = sum(velocidades) / len(velocidades)
                restantes = max(0, evento["total_frames"] - evento["frame_idx"])
                eta = format_eta(restantes, avg_fps)
                if evento["frame_idx"] == 1 or evento["frame_idx"] % config.APP_PREVIEW_EVERY == 0:
                    rgb = cv2.cvtColor(evento["preview"], cv2.COLOR_BGR2RGB)
                    slot_video.image(rgb, use_container_width=True)
                cont = evento["counts"]
                slot_quadro.markdown(f"**No quadro**<br><span class='quadro-num'>{cont['active_in_frame']}</span>",
                                     unsafe_allow_html=True)
                slot_total.markdown(f"**Total confirmado**<br><span class='total-destaque'>{cont['confirmed_unique_total']}</span>",
                                    unsafe_allow_html=True)
                slot_info.caption(f"Frame {evento['frame_idx']}/{evento['total_frames']} | "
                                  f"{avg_fps:.1f} FPS (média) | ETA {eta}")
                serie_ativos.append(cont["active_in_frame"])
                if len(serie_ativos) % config.APP_CHART_EVERY == 0:
                    slot_graf.line_chart(serie_ativos, height=140)
                barra.progress(min(1.0, evento["frame_idx"] / max(1, evento["total_frames"])))
        except FileNotFoundError:
            st.error("Arquivo de vídeo ou modelo não encontrado. Confira a pasta do projeto e tente de novo.")
            st.session_state["processando"] = False
            st.stop()
        except IOError:
            st.error("Não consegui abrir o vídeo. Envie outro arquivo MP4/WebM válido.")
            st.session_state["processando"] = False
            st.stop()
        except Exception:
            st.error("Falha ao processar o vídeo. Tente um arquivo menor ou outro formato.")
            st.session_state["processando"] = False
            st.stop()
        st.session_state["processando"] = False
        if resultado is None:
            st.stop()
        if not getattr(resultado, "h264_ok", True):
            st.warning("ffmpeg ausente ou falha na conversão — o vídeo pode não tocar no Chrome. "
                       "Use o plano B em reports/.")
        barra.progress(1.0)
        if serie_ativos:
            slot_graf.line_chart(serie_ativos, height=140)
        st.caption(f"Processado em {time.time() - t0:.0f}s. Frames pulados pelo stride ficam marcados no CSV.")

        try:
            resumo = build_summary(resultado, arquivo.name, Path(config.MODEL_WEIGHTS).name, modo)
            grafico = make_chart(resultado.history, resumo["quartis"], base.with_name(base.name + "_grafico.png"))
            miniaturas = extract_thumbnails(saida_mp4, resumo["quartis"])
            st.session_state["relatorio"] = {
                "chave": chave,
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
        except Exception:
            st.error("Terminei a contagem mas falhei ao gerar o relatório. Tente de novo.")
            st.stop()

    if "relatorio" in st.session_state:
        rel = st.session_state["relatorio"]
        resumo = rel["resumo"]
        st.divider()
        st.header("Relatório da análise")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total confirmado", resumo["total_confirmado"],
                  help="IDs que apareceram por 15 quadros seguidos. É o número de bois estimados.")
        c2.metric("IDs criados", resumo["ids_criados"],
                  help="Todos os rastros criados, inclusive fragmentos do mesmo boi.")
        c3.metric("Fragmentação", resumo["fragmentacao"],
                  help="IDs por boi (IDs ÷ total). Perto de 1 é bom; alto indica que o mesmo boi ganhou vários números.")
        c4.metric("FPS médio", resumo["fps_medio"])
        st.caption(config.APP_ESTIMATE_CAPTION)
        with st.expander("O que significa cada número?"):
            st.markdown(
                "- **Total confirmado:** bois que o sistema viu por tempo suficiente para confiar.\n"
                "- **IDs criados:** quantos números o rastreador abriu (um boi pode ganhar mais de um).\n"
                "- **Fragmentação:** IDs ÷ total. Ex.: 1,43 = cada boi virou ~1,4 números em média.\n"
                "- **FPS médio:** velocidade do processamento nesta máquina."
            )

        st.subheader("Contagem por quartil do vídeo")
        st.table([{k: q[k] for k in ("rotulo", "frame_ini", "frame_fim", "novos_confirmados", "pico_ativos", "media_ativos")}
                  for q in resumo["quartis"]])
        st.caption("Unidades: frames em número do frame; novos e pico em bois; média em bois por frame.")
        st.image(rel["grafico"], caption="Bovinos visíveis por frame, com as divisórias dos quartis (Q2–Q4)",
                 use_container_width=True)
        if rel["miniaturas"]:
            cols = st.columns(len(rel["miniaturas"]))
            for col, caminho, q in zip(cols, rel["miniaturas"], resumo["quartis"]):
                col.image(caminho, caption=f"{q['rotulo']}: {q['novos_confirmados']} novos",
                          use_container_width=True)

        video_path = Path(rel["video"])
        try:
            video_mb = video_path.stat().st_size / 1024 / 1024
        except Exception:
            video_mb = 0
        st.subheader("Downloads")
        if video_mb > 100:
            st.warning(f"Vídeo grande ({video_mb:.0f} MB): o download pode travar o navegador. "
                       f"O arquivo já está salvo em {video_path} nesta máquina; use o plano B offline em reports/.")
            st.video(str(video_path))
        else:
            st.video(str(video_path))
            try:
                with open(video_path, "rb") as vf:
                    st.download_button("Baixar vídeo anotado", data=vf.read(),
                                       file_name=video_path.name, mime="video/mp4")
            except Exception:
                st.caption(f"Vídeo pronto em: {video_path}")
        d2, d3, d4 = st.columns(3)
        d2.download_button("Baixar relatório PDF", data=Path(rel["pdf"]).read_bytes(),
                           file_name=Path(rel["pdf"]).name, mime="application/pdf")
        d3.download_button("Baixar histórico CSV", data=Path(rel["csv"]).read_bytes(),
                           file_name=Path(rel["csv"]).name, mime="text/csv")
        d4.download_button("Baixar resumo JSON", data=Path(rel["json"]).read_bytes(),
                           file_name=Path(rel["json"]).name, mime="application/json")
        fixos = ", ".join(map(str, resumo["descartados_fixos"])) or "nenhum"
        st.caption(f"Descartados como objeto fixo na tela: {fixos}.")


if __name__ == "__main__":
    main()
