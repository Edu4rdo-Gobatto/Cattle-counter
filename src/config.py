"""
Módulo de Configuração Central (config.py)
Projeto: Sistema de Contagem Aérea de Bovinos
Otimizado para: AMD Ryzen 7 5700U (8C/16T, CPU Processing)
"""

from pathlib import Path
import os

# Diretórios e arquivos.
BASE_DIR = Path(__file__).resolve().parent.parent  # raiz do projeto (T13: config vive em src/)
INPUT_VIDEO_PATH = BASE_DIR / "input_video.mp4"
OUTPUT_VIDEO_PATH = BASE_DIR / "output_annotated_video.mp4"

# Hardware e inferência.
# Automático: usa GPU quando disponível (CUDA, depois MPS), senão CPU.
def _default_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


DEVICE = _default_device()

# Núcleos dedicados à inferência PyTorch (metade dos threads lógicos ~ núcleos físicos)
CPU_NUM_THREADS = max(1, (os.cpu_count() or 2) // 2)

# Caminho ou nome do modelo YOLO
# Modelo especializado em gado aéreo (transfer learning, pesos prontos da internet):
# https://github.com/xxilytoo/cattle_graze_model (YOLOv11 fine-tuned, classe 0 = cow)
# Benchmark local: ~8x mais detecções que o yolov8n no vídeo denso (gado.webm).
MODEL_WEIGHTS = str(BASE_DIR / "models" / "yolo11ft.pt")

# Alternativa genérica (COCO): "yolov8n.pt" — nesse caso use CLASSES_OF_INTEREST = [18, 19]

# Resolução de inferência (640 para alta velocidade; 1280 para pequenos bovinos a grande altitude)
INFERENCE_IMAGE_SIZE = 640

# conf 0.15 + iou 0.60: calibrado em 18/11/2026 contra a contagem humana
# (70 animais distintos em 0..491). Caixas fracas (0.15-0.25) não criam IDs
# novos (a ativação é 0.30), mas mantêm o track vivo quando o animal some por
# 1-2 frames — foi o que levou o total de 56 para 67 (erro -20% -> -4%).
# Custo: ~4,0-4,6 FPS contra 5,1 FPS e 1 falso positivo na marca d'água,
# removido pelo filtro de track fixo (STATIC_TRACK_MAX_SPREAD).
CONFIDENCE_THRESHOLD = 0.15
IOU_THRESHOLD = 0.60         # IoU do NMS (maior preserva animais agrupados)

# O modelo especializado usa apenas a classe 0 = 'cow'.
# Para o modelo COCO (yolov8n.pt), troque por [18, 19] (sheep + cow).
CLASSES_OF_INTEREST = [0]

# Detecção por fatias com SAHI.
# Divide cada frame em fatias sobrepostas e detecta em cada uma. Melhora a
# detecção de animais pequenos/distantes em voos altos, ao custo de ~8x mais
# inferências. Desligado por padrão para manter a demo ao vivo rápida.
USE_SLICING = False

SLICE_SIZE = 640

# Sobreposição entre fatias, em pixels (~20% de 640 reduz animais cortados na borda)
SLICE_OVERLAP = 128

# Rastreamento com ByteTrack.
# Taxa de quadros assumida caso não seja detectada no metadado do vídeo
DEFAULT_FPS = 30

# Limiar de confiança para transformar uma detecção em um track ativo
TRACK_ACTIVATION_THRESHOLD = 0.30

# Buffer de retenção para oclusões (copas de árvores, sombras ou perdas temporárias)
# 45 frames a 30 FPS = 1.5 segundos de tolerância à oclusão
LOST_TRACK_BUFFER = 45

# Limiar de IoU mínimo para associar detecções a tracks existentes no filtro de Kalman
# 0.70 (IoU > 0.30) era estrito demais para bovinos pequenos e parecidos: o
# tracker perdia o animal por 1 frame e criava um ID novo. O grid de tune.py
# (02/11) mostrou fragmentação 2,31 -> 1,33 e IDs-lixo 10 -> 1 com 0.90
# (IoU > 0.10); 0.90 e 0.95 empatam, então fica o menos arriscado (evita fundir
# dois bois vizinhos).
MINIMUM_MATCHING_THRESHOLD = 0.90

# Trava anti-salto de track (T5).
# Mesmo com MINIMUM_MATCHING_THRESHOLD=0.90 (IoU > 0,10), um ID pode ser
# associado à caixa errada entre frames consecutivos (ex. histórico #47, que
# saltou de um boi para o logo). A camada de remapeamento no tracker.py divide
# o ID quando o centro desloca mais que este fator × maior lado da caixa.
# Medição de 28/11: deslocamento máximo em 36 mil associações consecutivas nos
# 3 vídeos com GT foi 0,79 (gado.webm; p99 0,38; video-1 0,32; video-3 0,22) —
# 1,0 nunca divide um track real e só atua contra saltos futuros. 0.0 desliga.
TRACK_JUMP_MAX_SHIFT = 1.0

# Contagem e persistência.
# Quantidade mínima de frames consecutivos que um ID precisa persistir
# antes de ser confirmado como um animal real (elimina falsos positivos de vegetação/sombras)
MIN_FRAMES_PERSISTENCE = 15

# Tolerância a ausências curtas durante a confirmação.
# O ByteTrack mantém o ID de um boi ocluído/indetectado por até LOST_TRACK_BUFFER
# frames; com 0, um único frame perdido zera o streak (comportamento original).
# Medição histórica em video-gado.mp4: tolerância 2 aumentou ~7% sem referência
# para validar o ganho. O efeito no gado.webm ainda não foi comparado; manter 0.
STREAK_GAP_TOLERANCE = 0

# Filtro de objeto fixo na tela.
# Uma marca d'água não se move com o pasto: o centro da caixa fica praticamente
# fixo durante centenas de frames, mesmo com o drone voando. Um bovino sempre
# desloca com o movimento da câmera. Medição de 18/11/2026: o ID da marca do
# TikTok variou 1 px em 339 frames (conf 0.36) e virou falso positivo confirmed;
# o boi mais parado do vídeo variou 217 px. O filtro é conservador de propósito:
# exige as duas condições (vida longa E deslocamento quase nulo), então um boi
# sob um drone parado continua sendo contado.
STATIC_TRACK_MAX_SPREAD = 10   # px de variação máxima do centro (x e y)
STATIC_TRACK_MIN_FRAMES = 100  # só descarta IDs que viveram pelo menos isso

# Último frame a processar (exclusivo). None = vídeo inteiro.
# Serve para cortar vinhetas/créditos: no video-gado.mp4 a vinheta do TikTok
# começa no frame 492 e o logo gerava 3 IDs confirmados falsos (validação 05/11).
END_FRAME = None

# Recorte automático de vinheta (T15, opt-in via --auto-end-frame).
# Amostra 1 frame a cada VIGNETTE_SAMPLE_EVERY e classifica pasto x não-pasto:
# cartela clara = brilho médio alto com pouco verde em excesso (ExG = 2G-R-B);
# fundido a preto = brilho médio quase nulo. Só a cauda do vídeo é cortada,
# e um --end-frame explícito sempre tem prioridade sobre a sugestão.
AUTO_END_FRAME = False
VIGNETTE_SAMPLE_EVERY = 30
VIGNETTE_BRIGHTNESS_MIN = 170.0  # brilho médio >= isso é claro demais p/ pasto
VIGNETTE_GREEN_EXCESS_MAX = 12.0  # ExG médio <= isso é pouco verde (inclui branco)
VIGNETTE_DARKNESS_MAX = 25.0  # brilho médio <= isso é fundido a preto
VIGNETTE_MIN_TRAILING = 2  # amostras ruins seguidas no fim para sugerir o corte

# Modo LineZone (Opcional - útil quando o voo é puramente retilíneo em funis/porteiras)
ENABLE_LINEZONE = False

# Coordenadas relativas da LineZone na tela (percentual da largura e altura: 0.0 a 1.0)
# (x_start, y_start) e (x_end, y_end)
LINEZONE_START_RELATIVE = (0.05, 0.50)  # 5% da borda esquerda, 50% da altura
LINEZONE_END_RELATIVE = (0.95, 0.50)    # 95% da borda direita, 50% da altura

# Aparência e telemetria do HUD.
# Espessura da linha do Bounding Box
BOX_THICKNESS = 2

# Exibir rastro de movimento dos animais (em frames)
TRACE_LENGTH = 30
TRACE_THICKNESS = 2

# Cores em formato BGR para OpenCV
COLOR_PRIMARY_HUD = (34, 139, 34)     # Verde Floresta
COLOR_ACCENT = (0, 165, 255)          # Laranja Âmbar
COLOR_BOX = (255, 191, 0)             # Deep Sky Blue
COLOR_TEXT = (255, 255, 255)          # Branco
COLOR_PANEL_BG = (20, 20, 20)         # Cinza escuro quase preto
PANEL_OPACITY = 0.75                  # Transparência do HUD superior

# Exibição ao vivo.
# Abre uma janela do OpenCV mostrando o vídeo anotado enquanto ele é processado
SHOW_WINDOW = False
WINDOW_NAME = "Contador Aereo de Bovinos"

# Altura inicial da janela em pixels (a janela pode ser redimensionada ou maximizada)
WINDOW_HEIGHT = 900

# Interface web (app.py, Streamlit).
APP_PORT = 3000
APP_MAX_UPLOAD_MB = 500
APP_PREVIEW_WIDTH = 720
TEMP_DIR = BASE_DIR / "temp"
REPORTS_DIR = BASE_DIR / "reports"

# Modo rápido da interface: imgsz menor + stride > 1.
FAST_IMGSZ = 416
FRAME_STRIDE_PRECISE = 1
FRAME_STRIDE_FAST = 2

# Relatório final em quartis temporais (Q1-Q4).
QUARTILES = 4
REPORT_THUMB_WIDTH = 480

# Interface web — robustez da demo (só UI, sem tocar na contagem).
APP_PREVIEW_EVERY = 5  # mostra 1 preview a cada N frames (evita travar o navegador)
APP_CHART_EVERY = 30  # atualiza o gráfico a cada N frames
APP_CHUNK_BYTES = 1024 * 1024  # escrita do upload em blocos de 1 MB
APP_PREVIEW_HEIGHT = 480  # altura fixa do preview (evita pulo de layout)
APP_SAMPLE_VIDEO = "gado.webm"  # vídeo exemplo curto para o estado vazio
APP_ESTIMATE_CAPTION = "Estimativa, faixa medida −25% a +29% em 3 vídeos com GT humana"

# HUD — apresentação (só desenho, sem tocar na contagem).
HUD_ENABLED = True  # False esconde o painel (modo retrátil)
HUD_COMPACT = True  # True usa fontes e margens menores (não cobre bois em 1080x1920)

# Saída de vídeo — compatibilidade com o <video> do Chrome (só embalagem).
VIDEO_H264_CRF = 23  # qualidade da conversão H.264 (menor = melhor e maior)
VIDEO_H264_PRESET = "veryfast"  # velocidade da conversão ffmpeg
VIDEO_H264_FALLBACK_KEEP_RAW = False  # False apaga o mp4v após converter para H.264

# Relatório PDF — fonte Unicode (só apresentação, sem tocar na contagem).
REPORT_FONT_REGULAR = "/usr/share/fonts/TTF/DejaVuSans.ttf"
REPORT_FONT_BOLD = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"

# Plano B offline — demo curta pronta (só embalagem).
DEMO_CLIP_NAME = "demo_curto_anotado.mp4"
DEMO_PDF_NAME = "demo_curto_relatorio.pdf"

# Treinamento e fine-tuning (docs/PLANO-TREINAMENTO.md).
# Todos os parâmetros do `train.py` e do `pseudo_label.py` ficam aqui (regra 6:
# caminhos e parâmetros só no config.py). Nada de fine-tuning muda o pipeline
# de contagem sozinho: trocar MODEL_WEIGHTS pelo best.pt novo é decisão
# posterior (Etapa 5 do plano), com tabela antes x depois.
TRAIN_DATA_YAML = "data/datasets/aerial-cows/data.yaml"
TRAIN_EPOCHS = 30
TRAIN_IMGSZ = 640
TRAIN_BATCH = 16
TRAIN_FREEZE = 10  # congela o backbone (transfer learning de fato)
TRAIN_PATIENCE = 10  # early stopping sobre o mAP de validação
TRAIN_PROJECT = str(BASE_DIR / "runs" / "train")
TRAIN_NAME_A = "a"  # opção A: só dataset público anotado
TRAIN_NAME_AB = "ab"  # opção A+B: público + pseudo-rótulos
TRAIN_SEED = 0

# Pseudo-rotulagem (opção B): só entra no treino, nunca na avaliação.
PSEUDO_CONF = 0.5  # conf mínima para virar pseudo-rótulo
PSEUDO_EVERY_N = 30  # extrai 1 frame a cada N (evita frames quase idênticos)
