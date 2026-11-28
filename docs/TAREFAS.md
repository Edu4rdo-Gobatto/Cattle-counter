# Tarefas para fechar o projeto

Base: validação de 05/11/2026 (`validation/RELATORIO-VALIDACAO.md`). Em cada tarefa, **Critério** define quando ela está pronta.

Legenda de prioridade:
- **P0:** bloqueia a credibilidade da apresentação;
- **P1:** melhora a contagem;
- **P2:** manutenção;
- **P3:** acabamento.

## Feito em 05/11/2026

- [x] Validação completa do commit `ba494f5`: reprodução exata dos números publicados.
- [x] `--end-frame` / `config.END_FRAME`: corta a vinheta do TikTok. `video-gado.mp4 --end-frame 491` dá **56 confirmados / 89 IDs / frag 1,59** (antes 59 / 103 / 1,75, com ≥3 falsos positivos no logo).
- [x] `tune.py`: a coluna `IDs` agora é impressa (antes as colunas saíam deslocadas).
- [x] `.gitignore`: removida a linha solta `aa`.
- [x] Limpeza: vídeos gerados, `cache/`, `__pycache__/` e `saida.mp4` apagados; mantidos `video-gado.mp4` e `gado.webm`.

## Feito em 18/11/2026

- [x] **T1. Referência humana.** Contados os 3 frames (`15 → 40`, `98 → 44`, `149 → 35`) e estimado o total distinto (**≈70**, 69–70) assistindo até o frame 491. Gravado em `validation/ground_truth.json` (`--total 70 --end 491`).
- [x] **T4. Métrica de acerto.** `validate.py gt --total/--end/--note`; `load_ground_truth(kind="total")`; `tune.py` usa o total distinto quando a execução cobre a mesma faixa (senão avisa) e ganhou `--end-frame`.
- [x] **Filtro de marca d'água** (não estava nas tarefas): o watermark do TikTok confirmava como animal. `counter.static_track_ids()` descarta ID com centro variando ≤ 10 px em ≥ 100 frames. `conf 0.25 → 0.15` reduziu o erro de **−20% para −6%** (66 confirmados para 70).

## Feito em 27/11/2026

- [x] **T2, fine-tune A.** Modelo `best_a.pt` validado localmente no split test: P 0,760 / R 0,607 / mAP50 0,652 / mAP50-95 0,282. No vídeo de desenvolvimento, 3,0 detecções/frame e 0 confirmados em matching 0,90. Não foi adotado.
- [x] **T2, referência do `gado.webm`.** Frames 18→38, 67→12, 147→47; total distinto estimado 100 em [0:644]. Registrado em `validation/ground_truth.json`.
- [x] **T2, pseudo-rótulos A+B gerados.** 22 frames amostrados, 362 caixas em 20 frames não vazios.
- [x] **T3.** `APRESENTACAO.md` e `README.md` atualizados com o fine-tune A, a queda no vídeo de desenvolvimento e a decisão de manter `yolo11ft.pt`.
- [x] **T2, curva de treino A guardada.** `validation/results-a-training.png` trazido do Colab (exceção no `.gitignore`; demais PNGs de validação continuam ignorados).
- [x] **T2, avaliação em `video-1.mp4` (com referência humana).** 576x1024, 468 frames. Base: 15 confirmados / 26 IDs / frag 1,73, pico 5, erro −25% vs total 20. A: 2 / 8 / 4,00, pico 2, erro −90%. Referência registrada: frames 27→13, 121→12, 438→12; total distinto 20 em [0:468].
- [x] **Demo sem `video-gado.mp4`.** `run.bat`/`run.sh` agora aceitam `gado.webm` como reserva (o `.mp4` não está na pasta).
- [x] **`.gitignore`.** Adicionado `runs/` (pesos gerados do treino).

## Feito em 27/11/2026 (2ª parte — sem vídeo oficial, execução autônoma)

- [x] **Validação `gado.webm [0:150]` (sem humano ainda).** `report`: 12,9/frame, pico 31, 41 confirmados / 66 IDs / frag 1,61. Grid: 0.70 → 3,94; 0.80 → 2,12; **0.90 → 1,61** (confirma o padrão). Cache em `cache/gado_f0_150_c0.15_i0.60_s640.npz`, CSV em `validation/tune_gado_f0_150_c0.15.csv`.
- [x] **Frames p/ referência humana do `gado.webm`.** Gerados `validation/gado_f00018.png`, `f00067.png`, `f00147.png`; contagens e total distinto registrados no `ground_truth.json`.
- [x] **Dataset sem API key.** `Francesco/aerial-cows` (CC BY 4.0, 1084/299/340) baixado e convertido para YOLO.
- [x] **Linha base e fine-tune A.** Avaliados no split test público. A teve mAP50 maior, mas erro −100% no vídeo, então o modelo padrão não mudou.
- [x] **A+B treinado no Colab (T4, 30 épocas) e avaliado.** `models/best_ab.pt` (19 MB): teste P 0,731/R 0,613/mAP50 0,637; `gado.webm` 129/178/1,38 +29% (igual à base); `video-1.mp4` 8/32/4,00 −60% (pior que a base). Decisão Etapa 5: manter `yolo11ft.pt`.
- [x] **App web + núcleo compartilhado (28/11, reconciliado).** `pipeline.py` (laço + HUD), `main.py` virou CLI fino (reexporta `draw_hud`, flags intactas), `app.py` (Streamlit) + `report.py` (quartis Q1–Q4, PDF/CSV/JSON). Suíte 22/22 OK (2 testes novos de quartis, 4 da trava, 2 de cache/vinheta).
- [x] **Terceiro vídeo com GT (28/11).** `video-3.mp4` (2160x3840, 282 frames, 9s, nadir denso): frames 40→84, 87→84, 252→85; total distinto 85 em [0:282]. Base 89/96/1,08 +5% (melhor ponto da faixa); A 5/8/1,60 −94%; A+B 47/55/1,17 −45%. Faixa da base com 3 vídeos: −25% a +29%.

## P0: credibilidade

- [x] **T1. Referência humana.** `validation/ground_truth.json` contém as contagens do `gado.webm` (frames 18, 67 e 147) e o total distinto estimado 100 em [0:644]. O vídeo oblíquo antigo não está mais disponível.
- [x] **T2. Plano de treinamento mínimo** (`docs/PLANO-TREINAMENTO.md`): A e A+B terminados e avaliados em teste público, `gado.webm`, `video-1.mp4` e `video-3.mp4`; referências humanas prontas (100, 20 e 85). Decisão: manter a base.
- [x] **T3. Atualizar apresentação e README.** Resultados atuais, limitações do teste de transferência e decisão da Etapa 5 documentados.
- [x] **T4. Métrica de acerto em `validate.py`.**
  - Hoje `load_ground_truth()` usa o `max()` entre frames (o pico). Adicionar uma referência de **total distinto por vídeo** (chave separada no JSON) e fazer o `tune.py` reportar o erro contra ela.
  - Mexe na lógica de validação; combinar antes.
  - *Critério:* `tune.py` mostra o erro % contra o total distinto. — **Feito.**

## P1: qualidade da contagem

- [x] **T5. Bloquear saltos de track (28/11).** Medição prévia: deslocamento máximo em 36 mil associações nos 3 vídeos foi 0,79× a caixa (p99 ≤ 0,38) — teto em `TRACK_JUMP_MAX_SHIFT=1.0` nunca divide track real. Implementada camada de remapeamento em `tracker.py` (salto consecutivo → ID negativo novo; reativação após gap não divide; `0.0` desliga). 4 testes novos, suíte 22/22. Re-medição com a guarda ligada: números idênticos nos 3 vídeos (frag delta 0, dentro do critério +0,1). As 6 inspeções originais não são verificáveis (`video-gado.mp4` fora do checkout) — registrado.
- [ ] **T6. CMC — ESTACIONADO em 28/11.** Motivo: frag já está em 1,08–1,73, zero saltos medidos em 36 mil associações e o erro restante é do detector (caixa fundida, recall), não do tracker — CMC não cria detecção. Reabrir só se a fragmentação voltar a ser o gargalo.
  - Ideia arquivada: homografia ORB + RANSAC entre frames consecutivos, aplicada às caixas preditas antes do matching.
- [x] **T7. Recall em rebanho denso (28/11, medido nos 3 frames de referência do `gado.webm`, conf 0,15).** Humano 38/12/47 vs `imgsz 640`: 27/13/42 vs `imgsz 960`: 26/12/52 vs SAHI-640: 43/46/124. 960 não vence o 640 (empate no erro absoluto, ~2x mais lento); SAHI duplica caixas no denso (falta NMS entre fatias — follow-up, não default). Decisão: manter `imgsz 640` e `USE_SLICING=False`.
- [x] **T8. `STREAK_GAP_TOLERANCE` por erro (28/11).** Grid tol 0,1,2 × matching 0,70/0,80/0,90 nos 2 vídeos (cache replay). `gado.webm`: em 0,90, 129→130→132 (+29→+30→+32%); em 0,70, +38→+59%. `video-1.mp4`: em 0,90, 15/15/15 (−25% fixo); em 0,70, −40→−30%, ainda pior que o 0,90. A tolerância só soma confirmações — com a base já supercontando o denso, a direção é errada. Decisão: manter `0`.

## P2: manutenção

- [ ] **T9. Migrar o tracker — ESTACIONADO em 28/11** (só reabrir ao atualizar a `supervision` para 0.31+, pois o `sv.ByteTrack` será removido). Candidatos: pacote `trackers` ou ByteTrack/BoT-SORT do Ultralytics (BoT-SORT já tem CMC embutido e resolveria o T6 junto).
  - *Critério (quando reabrir):* mesma reprodução de 56 / 89 ± 2 com o novo tracker, ou diferença explicada.
- [x] **T10. Testes.** `--end-frame`, borda com limiar real 15, regressão de `tune.evaluate()`, quartis, trava anti-salto, nome de cache e vinheta. Suíte atual: 22/22 OK.
- [x] **T11. `gado.webm` declara 645 frames e decodifica 644 (28/11).** `detect_frames` devolve e grava o total DECODIFICADO sempre que a leitura bate no EOF (`start + lidos`); o nome do cache usa `decoded_window_limit` (frames lidos, nunca o declarado). `report`/`tune.py` já exibiam `len(detections)` e não mudaram. Teste `test_cache_name_uses_decoded_frame_count`. Suíte 22/22.
- [x] **T12. Device automático (28/11):** `cuda` → `mps` → `cpu` em `config.py` (antes fixo em `cpu`; nesta máquina resolve para `cpu`).

## P3: acabamento

- [x] **T13. Migração para `src/` (28/11).** `config.py`, `detector.py`, `tracker.py` e `counter.py` movidos para `src/` (`git mv`, lógica de persistência intacta); `config.BASE_DIR` passa a `parent.parent`; todos os imports viraram `from src import ...`; `src/__init__.py` criado. `main.py` segue na raiz (CLI fino). Suíte 22/22 OK após corrigir 5 imports inline nos testes.
- [x] **T14. README (28/11):** verificado — sem texto de "squad/agentes" e já cita `CPU_NUM_THREADS` (metade de `os.cpu_count()`).
- [x] **T15. Recorte automático de vinheta (28/11, opt-in).** `frame_is_pasture` (ExG + brilho), `trailing_pasture_cut` e `suggest_end_frame` (1 amostra a cada 30) em `validate.py`; `--auto-end-frame` em `main.py` (default desligado, `--end-frame` explícito tem prioridade) + 5 parâmetros `VIGNETTE_*` em `config.py`. Teste `test_vignette_detection_on_synthetic_frames` (preto/branco/verde). Suíte 22/22.

## Ordem sugerida

T1 → T3 → T2 (em paralelo com T9) → T4 → T5/T6 → T7/T8 → P2/P3.
