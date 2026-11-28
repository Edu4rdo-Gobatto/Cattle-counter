# Plano de Treinamento Mínimo (fine-tuning sem rotulagem manual)

**Objetivo acadêmico:** mostrar ao professor que o projeto domina o ciclo completo de visão computacional, com dados, treino, avaliação e comparação, sem desenhar uma única caixa à mão (regra 1 do `CLAUDE.md`).

**Entrega mínima que sustenta a nota:** uma tabela "antes × depois" com o mesmo protocolo de avaliação, os gráficos do Ultralytics (`results.png`, curva PR, matriz de confusão) e um parágrafo explicando o porquê do resultado, **mesmo que o ganho seja pequeno ou nulo**. O que reprova é não medir.

---

## 1. Estratégia

Faremos **fine-tuning (transfer learning)** do `models/yolo11ft.pt`, que já detecta gado aéreo, em vez de treinar do zero.

| Opção | Dados | Rotulagem | Papel no projeto |
|---|---|---|---|
| **A (obrigatória)** | Dataset público **já anotado** em formato YOLO (aerial cows/cattle) | Nenhuma: vem pronta | Treino e **avaliação honesta** (split de teste independente) |
| **B (complemento)** | Frames dos nossos vídeos rotulados **automaticamente** pelo próprio `yolo11ft` (pseudo-rótulos, conf ≥ 0,5) | Nenhuma: gerada pelo modelo | Adaptação ao domínio (Nelore branco, câmera oblíqua) |

A opção B nunca é usada para avaliar: o modelo seria julgado pelos próprios rótulos, ou seja, por viés de confirmação. Ela só entra no treino. A avaliação no vídeo é feita pela **contagem** (número), com a referência humana da Fase 2 da validação.

### Fontes de dados (opção A), em ordem de preferência

1. **Roboflow Universe:** "aerial cows" (Roboflow 100). O `README.md` registra mAP@50 de 86,2% para o modelo de referência. Baixar no formato **YOLOv8/YOLO11** (Download Dataset → YOLOv8), que traz `train/`, `valid/`, `test/` e `data.yaml`. Requer conta gratuita e `ROBOFLOW_API_KEY` em variável de ambiente, nunca no código.
2. **ICAERUS UC3 Livestock Monitoring:** o mesmo grupo dos `cow_weight_v*.pt`. Vista nadir; útil para variedade.
3. Qualquer outro dataset do Universe com o selo de anotações prontas e licença que permita uso acadêmico (CC BY 4.0 é o comum). **Registrar licença e versão** no relatório.

Destino local: `data/datasets/<nome>/`, já ignorado pelo `.gitignore` (regra da arquitetura alvo).

---

## 2. Ambiente

| Onde | Tempo estimado | Quando usar |
|---|---|---|
| **Google Colab (GPU T4 gratuita)** | ~1–2 min/época para ~1–3 mil imagens a 640 px | **Recomendado** para o treino principal |
| CPU local (Ryzen 7 5700U) | Dezenas de minutos por época; inviável para 30+ épocas | Só para o *smoke test* (1 época, poucas imagens) e para a inferência |

As estimativas acima são ordens de grandeza, não medidas. Medir no smoke test e corrigir aqui.

---

## 3. Passo a passo

### Etapa 0: preparação (código, ~1 dia)

1. Criar `train.py` na raiz, como wrapper fino do `ultralytics.YOLO(...).train()`, com todos os parâmetros vindos do `config.py` (regra 6):
   `TRAIN_DATA_YAML`, `TRAIN_EPOCHS=30`, `TRAIN_IMGSZ=640`, `TRAIN_BATCH=16`, `TRAIN_FREEZE=10`, `TRAIN_PATIENCE=10`, `TRAIN_PROJECT="runs/train"`, `TRAIN_SEED=0`.
2. Criar `pseudo_label.py` (opção B):
   - extrai 1 frame a cada N dos vídeos;
   - roda o `CattleDetector` com conf ≥ 0,5;
   - grava `images/` + `labels/*.txt` no formato YOLO;
   - **separa por vídeo** para não vazar frames quase idênticos entre treino e validação.
3. Adicionar `runs/` e `data/` ao `.gitignore`.
4. Escrever o notebook `notebooks/treino_colab.ipynb` com as células: instalar requirements → baixar dataset → `train.py` → `val` → baixar `best.pt`.

### Etapa 1: linha de base (antes de treinar)

```bash
yolo val model=models/yolo11ft.pt data=data/datasets/<nome>/data.yaml split=test imgsz=640
```

Anotar P, R, mAP@50 e mAP@50-95 do `yolo11ft` **no split de teste do dataset público**. Esta é a linha "antes".

### Etapa 2: treino (opção A)

```bash
python train.py   # yolo11ft.pt -> runs/train/a/weights/best.pt
```

- `freeze=10` congela o backbone. Isso é transfer learning de fato: menos épocas, menos overfitting, argumento forte para a banca.
- `patience=10` para o treino se o mAP de validação estagnar.
- Seed fixa para o resultado ser reproduzível.

### Etapa 3: treino (opção A + B, ablação)

Mesmo comando, com o `data.yaml` combinando o dataset público e os pseudo-rótulos. Gera `runs/train/ab/`.

```bash
python pseudo_label.py --input gado.webm --output data/pseudo
python train.py --name ab --pseudodata data/aerial-cows-ab.yaml
```

### Etapa 4: avaliação (mesmo protocolo para os 3 modelos)

| Métrica | Onde | Ferramenta |
|---|---|---|
| P / R / mAP@50 / mAP@50-95 | split **test** do dataset público | `yolo val` |
| Detecções/frame | `gado.webm [0:644]`, vídeo de desenvolvimento | `tune.py --model <pesos>` |
| Confirmados / IDs / frag | `gado.webm [0:644]`, `matching=0.90`, `tol=0` | `tune.py --model <pesos>` |
| **Erro de contagem** | mesma faixa da referência humana, total 100 | `validation/ground_truth.json` |

O `tune.py` e o `validate.py` aceitam `--model`; caches, relatórios e imagens recebem o nome do modelo para não misturar execuções. O cache sem sufixo continua reservado ao modelo padrão.

`video-gado.mp4` não está mais disponível. A comparação de vídeo abaixo usa `gado.webm` (total 100) e `video-1.mp4` (total 20), com o mesmo limiar de detecção (conf 0,15, IoU 0,60, imgsz 640).

| Modelo | P (teste) | R (teste) | mAP@50 | mAP@50-95 | det/frame | Confirmados / IDs / frag | Erro vs. 100 |
|---|---|---|---|---|---|---|---|
| `yolo11ft` (base) | 0,216 | 0,143 | 0,061 | 0,019 | 19,7 | 129 / 184 / 1,43 | +29% |
| Fine-tune A (`best_a.pt`) | 0,760 | 0,607 | 0,652 | 0,282 | 3,0 | 0 / 12 / não definido | −100% |
| Fine-tune A+B (`best_ab.pt`) | 0,731 | 0,613 | 0,637 | 0,278 | 23,3 | 129 / 178 / 1,38 | +29% |

O `best_a.pt` foi validado no split test localmente. Na avaliação de vídeo, o pico foi 31 caixas em um frame, mas o tracker chegou a apenas 3 ativos simultâneos; no matching 0,90, nenhum ID confirmou e 12 IDs foram criados. O grid de matching produziu 0 confirmados / 16 IDs em 0,70, 1 / 15 em 0,80 e 0 / 12 em 0,90. A fragmentação de A em 0,90 não é definida porque não houve IDs confirmados. A avaliação está registrada em `validation/tune_gado_f0_644_c0.15_mbest_a.csv` e usa o cache `cache/gado_f0_644_c0.15_i0.60_s640_mbest_a.npz`.

O aumento de mAP no dataset público não se transferiu para o vídeo de desenvolvimento. O fine-tune A não substitui o modelo padrão.

### Avaliação em `video-1.mp4` (com referência humana)

Vídeo 576x1024 vertical, 468 frames a 30 FPS. Mesmo protocolo (conf 0,15, IoU 0,60, matching 0,90, tol 0). Referência humana em `validation/ground_truth.json`: frames 27→13, 121→12, 438→12; total distinto 20 em [0:468].

| Modelo | det/frame | Confirmados / IDs / frag | Pico tracker | Erro vs. 20 |
|---|---|---|---|---|
| `yolo11ft` (base) | 4,6 | 15 / 26 / 1,73 | 5 | −25% |
| Fine-tune A (`best_a.pt`) | 1,4 | 2 / 8 / 4,00 | 2 | −90% |
| Fine-tune A+B (`best_ab.pt`) | 3,8 | 8 / 32 / 4,00 | 5 | −60% |

Grid completo em `validation/tune_video-1_f0_468_c0.15.csv` (base: 0,70 → 12/40/3,33/−40%; 0,80 → 16/30/1,88/−20%; 0,90 → 15/26/1,73/−25%), `validation/tune_video-1_f0_468_c0.15_mbest_a.csv` (A: 0,70 → 1/10/10,00/−95%; 0,80 → 2/10/5,00/−90%; 0,90 → 2/8/4,00/−90%) e `validation/tune_video-1_f0_468_c0.15_mbest_ab.csv` (A+B: 0,70 → 8/49/6,12/−60%; 0,80 → 9/39/4,33/−55%; 0,90 → 8/32/4,00/−60%). Frames de referência: `validation/video-1_f00027.png`, `f00121.png`, `f00438.png`.

O treino A+B (30 épocas, T4, `freeze=10`) foi concluído no Colab: `models/best_ab.pt` (19 MB) e `validation/results-ab-training.png`. No `gado.webm`, A+B detecta 23,3/frame (pico tracker 40) e confirma 129 / 178 / 1,38 no matching 0,90 — mesmo erro da base (+29%), fragmentação marginalmente melhor (1,38 vs 1,43). No grid: 0,70 → 140/380/2,71/+40%; 0,80 → 140/231/1,65/+40%. Os pseudo-rótulos (só no treino) recuperaram o vídeo frente ao A (0/−100% → 129/+29%), mas não superaram a base. Avaliação em `validation/tune_gado_f0_644_c0.15_mbest_ab.csv` (cache `_mbest_ab`).

### Avaliação em `video-3.mp4` (com referência humana)

Vídeo 2160x3840 vertical, 282 frames a 30 FPS (9s, nadir denso). Mesmo protocolo (conf 0,15, IoU 0,60, matching 0,90, tol 0). Referência humana em `validation/ground_truth.json`: frames 40→84, 87→84, 252→85; total distinto 85 em [0:282].

| Modelo | det/frame | Confirmados / IDs / frag | Pico tracker | Erro vs. 85 |
|---|---|---|---|---|
| `yolo11ft` (base) | 88,6 | 89 / 96 / 1,08 | 86 | +5% |
| Fine-tune A (`best_a.pt`) | 6,9 | 5 / 8 / 1,60 | 3 | −94% |
| Fine-tune A+B (`best_ab.pt`) | 38,0 | 47 / 55 / 1,17 | 32 | −45% |

Grid completo em `validation/tune_video-3_f0_282_c0.15.csv` (base: 0,70 → 88/103/1,17/+4%; 0,80 → 88/97/1,10/+4%; 0,90 → 89/96/1,08/+5%), `validation/tune_video-3_f0_282_c0.15_mbest_a.csv` (A: 5/−94% nos três) e `validation/tune_video-3_f0_282_c0.15_mbest_ab.csv` (A+B: 0,70 → 39/65/1,67/−54%; 0,80 → 48/57/1,19/−44%; 0,90 → 47/55/1,17/−45%). A base descarta 2 IDs fixos na tela (brutos 91); A+B descarta 1. Frames de referência: `validation/video-3_f00040.png`, `f00087.png`, `f00252.png`. Melhor ponto da faixa da base (+5%, frag 1,08).

Para A+B, foram gerados pseudo-rótulos de 22 frames de `gado.webm` com `PSEUDO_CONF=0.5`: 362 caixas em 20 frames não vazios. O treino A+B (30 épocas, GPU T4 no Colab, `freeze=10`, `patience=10`) foi concluído: `models/best_ab.pt` e `validation/results-ab-training.png`. No split test: P 0,731 / R 0,613 / mAP50 0,637 / mAP50-95 0,278 (base 0,061; A 0,652). Os pseudo-rótulos são usados apenas no treino; a avaliação continua no split test público e contra as referências humanas (`gado.webm` 100, `video-1.mp4` 20).

Crédito do dataset: "aerial-cows from Roboflow 100 (Roboflow Universe), CC BY 4.0."

As curvas PR e a matriz de confusão da validação local de A estão em `runs/detect/val-3/` e são regeneráveis. A curva de treino A trazida do Colab está em `validation/results-a-training.png`.

### Etapa 5: decisão

- A: manter `MODEL_WEIGHTS=models/yolo11ft.pt`. A ganhou no mAP do dataset público (0,652 vs 0,061), mas teve erro de −100% no `gado.webm` e −90% no `video-1.mp4`.
- A+B: manter `MODEL_WEIGHTS=models/yolo11ft.pt`. No teste, 0,637 (acima da base, um fio abaixo do A); no `gado.webm`, 129/+29% igual à base (frag 1,38 vs 1,43); no `video-1.mp4`, 8/−60% pior que a base (15/−25%). Não vence nos dois critérios.
- Leitura: os pseudo-rótulos recuperaram o vídeo frente ao A (gado 0→129, v1 2→8), mas não superaram a base. Resultado negativo medido é resultado: mAP público não garante transferência para o domínio denso.
- Curva de treino A+B em `validation/results-ab-training.png`; validação local do A+B em `runs/detect/val-4/` (regenerável).

---

## 4. Cronograma sugerido

| Dia | Atividade | Entregável |
|---|---|---|
| 1 | `train.py`, `pseudo_label.py`, `config.py` (TRAIN_*), smoke test 1 época em CPU | Script rodando |
| 2 | Baixar dataset A, linha de base `yolo val`, contagem humana dos 3 frames | Linha "antes" + `ground_truth.json` |
| 3 | Treinos A e A+B no Colab | `best.pt` ×2 + `results.png` |
| 4 | Avaliação nos vídeos e tabela final | Tabela da Etapa 4 |
| 5 | Slides: "por que fine-tuning e não do zero", gráficos, limitações | Seção nova na `APRESENTACAO.md` |

---

## 5. Riscos e como responder ao professor

| Pergunta provável | Resposta apoiada em dados |
|---|---|
| "Vocês treinaram algo?" | Sim: fine-tuning do YOLOv11 com backbone congelado, em dataset público anotado, com mAP antes/depois no mesmo split de teste. |
| "Por que não treinar do zero?" | Poucas imagens + domínio específico = overfitting. O transfer learning reaproveita features genéricas. Mostrar a curva de validação. |
| "Pseudo-rótulo não é trapaça?" | Só entra no treino. A avaliação é em dados anotados por terceiros e em contagem humana. Mostrar a ablação A × A+B. |
| "E se piorou?" | Resultado negativo medido é resultado. Mostrar onde o gargalo realmente está (fragmentação/saltos de ID). |
| Licença dos dados | Registrar fonte, versão e licença do dataset no relatório. |

**Fora do escopo (proibido pela regra 1):** desenhar ou corrigir caixas à mão, ou montar um dataset próprio anotado manualmente.
