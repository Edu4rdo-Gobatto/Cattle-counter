# QA Review — Cattle-counter (UI/UX + funcionamento para apresentação)

Data: 2026-12-01 | Escopo: `app.py`, `pipeline.py`, `report.py`, `slides.html`, `src/config.py` | Objetivo: demo rápida em sala amanhã
Veredito geral: interface crua, risco real de travar ao vivo. Não usar o upload ao vivo como plano principal.

## BLOQUEANTE: o que quebra, vaza ou corrompe

1. `app.py:54-63` — `arquivo.getvalue()` carrega vídeo inteiro na RAM + `TEMP_DIR / arquivo.name` sem sanitizar.
   Correção sugerida: sanitizar stem (só `[a-z0-9_-]`), prefixar com uuid curto, escrever em chunks, impor teto real e limpar `temp/` após gerar relatório.
2. `app.py:97-112` — loop `for evento in stream_pipeline` sem `try/except`, sem cancelar, com `slot_video.image()` a cada frame.
   Correção sugerida: `try` em volta do pipeline com mensagem amigável (sem stack), preview a cada N frames (ex.: 5), `st.progress` com ETA por FPS médio móvel, botão Cancelar.
3. `app.py:153-160` — `Path(...).read_bytes()` no `download_button` carrega vídeo anotado inteiro na RAM.
   Correção sugerida: não carregar tudo de uma vez; manter arquivos em `reports/`, oferecer link/caminho e botão "Limpar temporários".
4. `pipeline.py:186` — `VideoWriter(... "mp4v" ...)` salvo como `_anotado.mp4`.
   Correção sugerida: garantir H.264/avc1 ou etapa de conversão; testar abertura no Chrome antes da aula, senão o plano B falha.
5. `app.py:72-74` — invalidação de cache só por `arquivo.name`.
   Correção sugerida: chavear `session_state` por hash (nome+tamanho+sha parcial), não só nome; evita relatório trocado com dois vídeos de mesmo nome.
6. `report.py:138-142` — `FPDF Helvetica` sem fonte Unicode.
   Correção sugerida: trocar por DejaVu ou sanitizar acentos; hoje `ç/ã/é` no nome do vídeo podem quebrar o PDF na hora da banca.

## AVISO: dívida, fragilidade, teste ausente

7. `app.py:33-46` — sem onboarding: uploader fora da sidebar, sem passos 1-2-3, sem vídeo exemplo.
   Correção: wizard "1 Enviar > 2 Ajustar > 3 Processar > 4 Relatório" + card de estado vazio + link para `gado.webm` curto.
8. `app.py:81,135-150` — `columns([3,2])` e `columns(4)` espremem em projetor/mobile; preview sem altura fixa pula layout.
   Correção: container com altura fixa, `use_container_width`, colapsar painel em telas <900px.
9. `app.py:108-111` — `slot_graf.line_chart(serie_ativos)` refeito a cada 10 frames com lista crescente.
   Correção: atualizar a cada 30 frames ou só no fim; mostrar FPS médio móvel, não `proc_fps` instantâneo.
10. `app.py:135-143` — métricas `Total confirmado / IDs / Fragmentação / FPS` sem explicação.
    Correção: adicionar caption "Estimativa, faixa medida −25% a +29% em 3 vídeos" + tooltip do que é fragmentação; professor vai perguntar.
11. `pipeline.py:255-259` — em `stride>1` (Modo Rápido) o HUD repete última contagem mas `history` registra igual.
    Correção: marcar frames pulados no gráfico/CSV ou documentar; senão o gráfico mente.
12. `slides.html:15,190` — `body{overflow:hidden}` + `click em .deck avança`.
    Correção: remover avanço por clique, manter só setas/espaço, permitir scroll, `onerror` com fallback nas `img validation/*`, adicionar notas do apresentador e timer.
13. `pipeline.py:26-98` — `draw_hud` cobre o topo do frame, título sem acento "AEREO", cores BGR/HEX misturadas.
    Correção: HUD menor, retrátil via flag, acento correto, testar em vídeo vertical 1080x1920.
14. Teste ausente: nenhum teste cobre `app.py`/`report.py` (só `test_pipeline.py` cobre núcleo).
    Correção: pelo menos 3 testes: quartis vazios, PDF com acento, nome de upload malicioso.

## APROVADO: não

Motivo: risco de OOM/trava ao vivo + PDF/codec incertos + UI sem guia para demo de 5 min. Usar vídeo anotado pronto como plano principal até corrigir os BLOQUEANTES.

---
Evidência antes de opinião. Lido: `app.py` (162 linhas), `pipeline.py` (305), `report.py` (197), `slides.html` (195), `src/config.py`, `src/counter.py`, `main.py`, `APRESENTACAO.md`, `CLAUDE.md`.
Não verificado: execução ao vivo (sem rodar Streamlit/CUDA aqui), abertura do mp4v no Chrome da sala, PDF com acento, tempo real de `gado.webm` no PC da sala. Nada foi alterado no código-fonte; só este arquivo foi criado.

---

# PROMPT DE MELHORIA — copiar e colar para o agente executor

> Título: Polir demo web + slides do Cattle-counter para apresentação de 5 min (só UI/UX, sem mudar contagem)
>
> Contexto: projeto em `~/Área de trabalho/Projetos/Cattle-counter`. Entrada: vídeo de drone. Stack: Streamlit (`app.py`), OpenCV + YOLO + ByteTrack (`pipeline.py`, `src/*`), PDF em quartis (`report.py`), slides em `slides.html`. Referência de funcionamento em `APRESENTACAO.md` e `CLAUDE.md`. Achados completos no `UIUX_review.md` acima.
>
> Restrições duras:
> 1. NÃO mude lógica de detecção/tracking/contagem (`src/detector.py`, `src/tracker.py`, `src/counter.py`, thresholds em `src/config.py`). Só UI, HUD, relatório, slides.
> 2. NÃO espalhe caminhos/thresholds fora de `src/config.py`. Commits em português, sem `Co-Authored-By`.
> 3. Zero rotulagem manual.
>
> Tarefas (nesta ordem):
> 1. `app.py`: sanitizar nome de upload (uuid+stem seguro), escrita em chunks, chave de `session_state` por hash, `try/except` amigável no pipeline, preview a cada 5 frames com altura fixa, progresso com ETA por FPS médio, botão Cancelar/Limpar temporários, downloads sem `read_bytes` integral.
> 2. `app.py`: wizard em 4 passos + estado vazio com vídeo exemplo curto + cards explicando Total/IDs/Fragmentação e faixa "estimativa −25% a +29% (3 vídeos com GT)".
> 3. `report.py`: fonte Unicode (DejaVu) para acentos, tabela de quartis com unidades, gráfico com divisórias legendadas.
> 4. `pipeline.py draw_hud`: HUD compacto/retrátil, acento correto, testar vertical 1080x1920 sem cobrir bois; garantir saída H.264 que abra no Chrome.
> 5. `slides.html`: remover avanço por clique, permitir scroll, fallback se `validation/*.png` faltar, notas do apresentador + timer de 5 min, `F` fullscreen e `P` print mantidos.
> 6. Gerar `resultado_demo.mp4` curto (30-60s de `gado.webm`) + PDF exemplo em `reports/` como plano B offline.
>
> Aceite:
> - `streamlit run app.py` abre em <5s, upload de 200MB não trava, erro de vídeo corrompido mostra msg curta sem stack.
> - Demo de 5 min funciona só com Next/Back + 1 clique em Processar; layout não quebra em 1366x768 nem em vertical.
> - PDF abre com acentos, vídeo anotado abre no Chrome, slides navegam sem pulo acidental.
> - `python -m unittest test_pipeline -v` continua 22/22; nenhum threshold alterado.
>
> Entrega: diff só em `app.py`, `report.py`, `pipeline.py` (HUD/codec), `slides.html`, `src/config.py` (só chaves de UI se preciso) + demo em `reports/`. Resuma no fim em 5 linhas: o que mudou, risco restante, como apresentar.

---

## Verificação executada em 01/12 (testes completos, sem meia medida)

- `unittest`: **22/22 OK** em 2,8s.
- Pipeline real CPU, `PipelineParams` padrão: `gado.webm` 644f → **129/184/frag 1,43** a 8,7 FPS; `video-1.mp4` 468f → **15/26/1,73**; `video-3.mp4` 282f → **89/96/1,08**. Iguais ao `APRESENTACAO.md`. Saídas reabrem no cv2.
- Codec: `ffprobe` = `mpeg4` (MPEG-4 Part 2), **não H.264** → BLOQUEANTE #4 confirmado: cv2 abre, mas `<video>` do Chrome/Streamlit tende a não tocar. Converter para H.264 antes da aula.
- PDF com acento `vídeo-çãé-teste.mp4`: **OK** (25 KB, sem exceção) → item 6 rebaixado para AVISO (testar mesmo assim no PC da sala).
- Traversal confirmado: `temp / "../../tmp_evil.mp4"` escapa para fora → BLOQUEANTE #1 mantido.
- `import app` fora do `streamlit run` quebra (`getvalue` em `None`) — esperado, mas confirma que `app.py` executa tudo no import; qualquer erro no pipeline derruba a página sem mensagem amigável → BLOQUEANTE #2 mantido.
- Assets do `slides.html` existem: `results-a-training.png`, `results-ab-training.png`, `video-3_f00040.png`.
- Artefatos desta verificação em `/tmp/opencode/qa_*` (3 mp4 + pdf + png); nenhum código-fonte alterado.
