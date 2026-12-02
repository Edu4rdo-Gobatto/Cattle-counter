# Roteiro Treino Emergencial p/ Defesa (Engenheiro)

Objetivo: reproduzir 1 fine-tuning defensável até amanhã. Só opção A (dataset público já anotado). A+B fica como ablação opcional.

## 0. Pré-condição (local, 10 min)
- `.venv` com `ultralytics 8.4.220`, `torch 2.15.0+cpu` (sem CUDA nesta máquina).
- Dataset já em `data/datasets/aerial-cows/` (146M, train/valid/test + `data.yaml`).
- Base em `models/yolo11ft.pt`. Não trocar `config.MODEL_WEIGHTS` sem Etapa 5.
- Smoke CPU só valida env, não conta como treino:
` .venv/bin/python train.py --smoke` (1 época, batch 2, imgsz 640)

## 1. Colab T4 gratuito (60-90 min) — usar `notebooks/treino_colab.ipynb`
1. `git clone https://github.com/Edu4rdo-Gobatto/Cattle-counter.git`
2. `curl -L -o models/yolo11ft.pt https://raw.githubusercontent.com/xxilytoo/cattle_graze_model/main/yolo11ft.pt`
3. `pip install -q ultralytics supervision opencv-python tqdm datasets pillow`
4. `python download_dataset.py` (fonte `Francesco/aerial-cows`, espelho RF100 aerial-cows, CC BY 4.0, 1084/299/340, 640x640)
5. Linha base (antes): `yolo val model=models/yolo11ft.pt data=data/datasets/aerial-cows/data.yaml split=test imgsz=640` — anotar P/R/mAP50/mAP50-95 (esperado base ~0.21/0.14/0.061/0.019).
6. Treino A: `python train.py --data data/datasets/aerial-cows/data.yaml --name a-repro` (usa `config.py`: epochs 30, imgsz 640, batch 16, freeze 10, patience 10, seed 0)
7. Baixar p/ local: `runs/train/a-repro/weights/best.pt` -> `models/best_a_repro.pt` + `runs/train/a-repro/results.png` -> `validation/results-a-repro-training.png`

Se cair sessão: retomar com `--resume` ou reduzir p/ 15 épocas (`--epochs 15`) e declarar no relatório.

## 2. Avaliação local, mesmo protocolo (30 min)
1. Teste público: `yolo val model=models/best_a_repro.pt data=data/datasets/aerial-cows/data.yaml split=test imgsz=640`
2. Vídeo (conf 0.15, iou 0.60, matching 0.90, tol 0):
`python tune.py --input gado.webm --end-frame 644 --matchings 0.70,0.80,0.90 --model models/best_a_repro.pt`
`python tune.py --input video-1.mp4 --end-frame 468 --matchings 0.90 --model models/best_a_repro.pt`
`python tune.py --input video-3.mp4 --end-frame 282 --matchings 0.90 --model models/best_a_repro.pt`
3. Comparar com `validation/ground_truth.json` (totais: gado.webm 100, video-1.mp4 20, video-3.mp4 85). Não misturar caches: tune gera sufixo `_m<modelo>`.
4. Histórico p/ tabela antes×depois: base 129/184/1.43 +29% (gado), 15/26/1.73 -25% (v1), 89/96/1.08 +5% (v3); A anterior 0/-100%, 2/-90%, 5/-94%.

## 3. Decisão e fala p/ banca
- Manter `MODEL_WEIGHTS=models/yolo11ft.pt` salvo se repro vencer no teste E no erro de contagem (Etapa 5 de `docs/PLANO-TREINAMENTO.md`).
- Frases prontas: "fine-tuning com backbone congelado (freeze=10), não do zero p/ evitar overfitting"; "pseudo-rótulo só no treino, nunca na avaliação"; "resultado negativo medido é resultado — mAP público não garantiu transferência p/ denso".
- Crédito obrigatório: "aerial-cows from Roboflow 100 (Roboflow Universe), CC BY 4.0".

Não fazer: desenhar caixa à mão, treinar do zero, caçar modelo novo, trocar MODEL_WEIGHTS sem tabela.
