# Roteiro Treino Manual Mínimo p/ Defesa (Engenheiro) — Dataset C

Contexto: professor espera caixa circulada à mão. Colab T4 automático (A e A+B) já feito. Por ordem do dono em 01/12, regras antigas (regra 1 do CLAUDE.md) suspensas para este treino — manual + imagens da internet liberados. Nada muda no pipeline.

## Decisão registrada (para falar na banca)
- Regra 1 proíbe caixa manual; PLANO-TREINAMENTO.md §5 lista manual como fora de escopo.
- Professor exige manual → vale como exceção autorizada pelo dono, só para demonstração do ciclo rotular→treinar→avaliar.
- Mantém transfer learning: base `models/yolo11ft.pt` + `freeze=10`, senão 200 caixas overfitam.

## Escopo mínimo viável até amanhã — misto próprio + internet
- Base própria: 15 frames de `video-1.mp4` (esparso, GT 12-13/frame, total 20) — `python validate.py frames --input video-1.mp4 --limit 468 --pick-best 15` ou reutilizar `validation/video-1_f*.png`.
- Extra internet (variedade p/ banca): 20-30 frames extraídos dos `pexels-10895825.mp4` e `pexels-18039174.mp4` já na raiz (`python pseudo_label.py` NÃO — extrair com `cv2` ou `ffmpeg` sem rótulo, rotular à mão) + se der tempo 10 imgs do Roboflow Universe "aerial cows". Total alvo 40-45 imgs, ~400-500 caixas, ~3h rotulando.
- Não usar `gado.webm` cheio (38-47/frame) nem `video-3.mp4` (84-85/frame) como base manual — só na avaliação final.

## Rotulagem (sem instalar nada, formato YOLO)
1. Subir os 15 JPGs no https://www.makesense.ai (grátis) ou Roboflow Annotate.
2. Uma classe só: `cow`. Caixa justa no corpo, sem incluir sombra; animal cortado na borda só se >50% visível; dúvida → não rotula e anota.
3. Exportar como YOLO (txt `0 cx cy w h` normalizado, um txt por imagem).
4. Salvar em `data/datasets/manual-cattle/train/images|labels` (32 imgs: 12 próprias + 20 web) + `valid/images|labels` (8 imgs mistas). Criar `data/datasets/manual-cattle/data.yaml` com `path`, `train`, `val`, `nc: 1`, `names: ['cow']`.
5. Registrar quem rotulou, data, nº frames/caixas no README do dataset.

## Treino + avaliação (mesmo protocolo)
1. Smoke local: `python train.py --data data/datasets/manual-cattle/data.yaml --name c-smoke --smoke`
2. Colab T4: `python train.py --data data/datasets/manual-cattle/data.yaml --name c` (30 épocas, freeze 10, patience 10, seed 0 via config). Baixar `runs/train/c/weights/best.pt` → `models/best_c.pt` + `results.png`.
3. Local: `yolo val model=models/best_c.pt data=data/datasets/manual-cattle/data.yaml split=val imgsz=640` + `python tune.py --input video-1.mp4 --end-frame 468 --matchings 0.90 --model models/best_c.pt` vs GT total 20. Opcional: `gado.webm` para mostrar que não generaliza.
4. Tabela antes×depois: base vs C no val manual + erro de contagem. Esperar overfit parcial — resultado negativo medido ainda vale como ciclo completo.

Não fazer: rotular `gado.webm` inteiro, corrigir pseudo-rótulo à mão e chamar de manual, trocar `MODEL_WEIGHTS` sem tabela, apagar A/B.
