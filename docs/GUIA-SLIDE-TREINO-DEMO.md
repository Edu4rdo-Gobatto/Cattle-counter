# Guia slide treino + demo em sala

## 1. O que usar no slide (sem trocar `slides.html` aqui)
- Slide 6 mantém `validation/results-a-training.png` 27/11 e `validation/results-ab-training.png` 28/11. São as curvas reais do Colab.
- NÃO usar `runs/train/a/*.png` de 01/12 como prova: é smoke de 1 época (`epochs:1 batch:2` em `runs/train/a/args.yaml`).
- Para PR/confusão do treino real, usar `runs/detect/val-3/` (validação local do A) e `runs/detect/val-4/` (validação local do A+B): `BoxPR_curve.png`, `BoxP_curve.png`, `BoxR_curve.png`, `BoxF1_curve.png`, `confusion_matrix.png`, `val_batch*_pred.jpg`.
- Foto do rebanho: `validation/video-3_f00040.png` (nadir denso, melhor ponto +5%).
- Plano B já existe em `reports/*_anotado.mp4` + `*_relatorio.pdf`; levar em pendrive, fora do git.

## 2. Como começamos e como desenrolou
- 02/11: troca COCO `yolov8n` por `models/yolo11ft.pt` YOLOv11 gado aéreo; denso 2,3→18,9 det/frame.
- 04/11: gargalo era tracker, não detector; `MINIMUM_MATCHING_THRESHOLD` 0,70→0,90, frag 3,30→1,42 no denso.
- 05/11: validação com `--end-frame`, trava anti-salto e vinheta documentadas.
- 18/11: GT humana `validation/ground_truth.json` + `conf` 0,25→0,15 + filtro objeto fixo 10px/100f.
- 27/11: fine-tune A no Colab T4, 30 épocas, `freeze=10`; mAP50 0,061→0,652 no teste, mas −100% no vídeo.
- 28/11: A+B com 362 pseudo-caixas de 22 frames; +29%/−60%/−45% nos vídeos; decisão manter base; GT `video-3.mp4` 85 fecha faixa −25% a +29%.
- 01/12: review aprova plano B em `reports/`; `unittest` 22/22.

## 3. Treino COLAB explicado (para falar)
Fluxo `notebooks/treino_colab.ipynb`: clona repo → baixa `yolo11ft.pt` → `pip install ultralytics supervision opencv-python tqdm datasets pillow` → `python download_dataset.py` (`Francesco/aerial-cows`, 1084/299/340, CC BY 4.0) → `yolo val model=yolo11ft.pt ... split=test` (linha antes) → `python train.py --data ... --name a` (30 épocas, imgsz 640, batch 16, `freeze=10` congela backbone, `patience=10`, `seed=0`) → `yolo val model=runs/train/a/weights/best.pt ...` (linha depois). A+B repete com `pseudo_label.py` (conf≥0,5, separado por vídeo) + `--pseudodata data/aerial-cows-ab.yaml`. Traz `best.pt` para `models/best_a.pt` e `results.png` para `validation/`.

## 4. Como ler os gráficos (bom vs ruim)
- `results.png`: `box_loss/cls_loss/dfl_loss` descem = aprende; `precision/recall/mAP50/mAP50-95` sobem e estabilizam = bom; subida e queda ou platô baixo = ruim/overfit.
- `BoxPR_curve.png`: perto do canto superior-direito = bom nos dois; curva que desaba = escolhe entre precisão ou recall.
- `BoxP_curve.png` / `BoxR_curve.png` / `BoxF1_curve.png`: mostram o ponto de `conf` ideal; F1 alto e largo = robusto.
- `confusion_matrix.png`: diagonal forte em `cow` = acerta; fundo confundido com `cow` = falso positivo.
- `labels.jpg` + `val_batch*_pred.jpg`: confere se caixa cobre 1 boi e se grade de tamanhos faz sentido.
- Regra do projeto: gráfico bom no dataset público NÃO basta; A tinha mAP50 0,65 e zerou no vídeo. Quem decide é `tune.py --model` com erro vs GT 100/20/85.

## 5. Passo a passo para demonstrar
1. `run.sh` ou `python main.py --input gado.webm --output resultado.mp4 --show` (espaço pausa, F cheia, Q sai; 1º quadro demora, ~5 FPS na CPU é normal).
2. Aponta HUD: NO QUADRO agora, TOTAL CONFIRMADO após 15 quadros consecutivos, frag por ID em `validate.py report`.
3. `python -m unittest test_pipeline -v` → 22/22.
4. `python tune.py --input gado.webm --end-frame 644 --matchings 0.90` → 129/184/1,43 +29%; `video-1.mp4 --end-frame 468` → 15/26/1,73 −25%; `video-3.mp4 --end-frame 282` → 89/96/1,08 +5%.
5. Se a sala falhar, abre `reports/*_anotado.mp4` + PDF prontos no Chrome; não faz upload ao vivo como plano principal.
