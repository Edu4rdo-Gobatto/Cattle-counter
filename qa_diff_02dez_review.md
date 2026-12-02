# QA diff — Cattle-counter (02dez, diff HEAD vs base)

Escopo lido: `git diff HEAD -- app.py pipeline.py report.py slides.html src/config.py` (558 inserções), `app.py:53-391`, `report.py:148-217`, `config:172-211`, `docs/GUIA-SLIDE-TREINO-DEMO.md`. Testes: `python -m unittest test_pipeline` 22/22 OK (~3s), `py_compile` OK.

## Veredito

- Diff atual: NÃO quebra contagem. Só UI/embalagem + robustez demo.
- Pedido original: NÃO entrou (sem 70%/50vh, sem "Como ler", só `Downloads` genérico em `app.py:372`, PDF segue raso em `report.py:148-217`).
- Testabilidade: unittest OK; `./run_app.sh` sobe mas NÃO na porta 3000 (detalhe abaixo).

## BLOQUEANTE

Nenhum. Nenhum achado que quebre contagem, vaze arquivo ou corrompa relatório.

## AVISO

1. Pedido original ausente — `app.py:55-74,372`, `report.py:148-217`
   - Evidência: grep não acha `70%`/`50vh`/`Como ler` no diff; CSS tem `.preview-fixo {min-height:480px}` em `app.py:63` mas a classe nunca é usada; `st.subheader("Downloads")` em `app.py:372` é seção única, não botões laterais; `save_pdf` continua só totais + tabela + gráfico + miniaturas, sem seção "como ler".
   - Risco: demo segue com vídeo pequeno/estourado e banca sem explicação dos gráficos no PDF (só no `docs/GUIA-SLIDE-TREINO-DEMO.md:22-28` e expander `app.py:347-353`).
   - Correção: novo diff com wrapper `width:70%; height:50vh` no preview, seção "Como ler este gráfico" no PDF (2–3 linhas: linha cheia = no quadro, tracejada = acumulado, pontilhadas = Q2–Q4) e espelhar no expander.

2. Porta da demo divergente — `run_app.sh:10`, `src/config.py:173`
   - Evidência: `APP_PORT = 3000` definido mas nunca usado; `run_app.sh` roda `streamlit run app.py` (padrão 8501).
   - Risco: instrução `./run_app.sh :3000` falha/confunde na sala.
   - Correção: `streamlit run app.py --server.port "$APP_PORT"` ou documentar 8501.

3. Download carrega arquivo inteiro na RAM — `app.py:380-382,386-391`
   - Evidência: `vf.read()` do vídeo + `Path(...).read_bytes()` de PDF/CSV/JSON.
   - Risco: com limite de 500 MB (`config:174`), 2 cópias (player + botão) estouram RAM em máquina fraca; acima de 100 MB já há aviso mas ainda lê tudo abaixo disso.
   - Correção: servir por caminho/Streaming (`st.download_button` com file handle ou link para `reports/`) ou limitar botão a <100 MB e indicar caminho em disco.

4. Chave de cache fraca + teto de 3 arquivos — `app.py:37-42,147-190`
   - Evidência: `file_key = sha1(nome|tamanho)[:12]`; colisão se mesmo nome+tamanho com conteúdo distinto reutiliza `entrada` errada.
   - Risco: baixo, mas real em regravações da demo.
   - Correção: incluir `mtime` ou hash dos primeiros bytes na chave.

5. Legenda do gráfico verbosa — `report.py:81-83`
   - Evidência: cada `axvline` ganha label próprio (`Q2/Q3/Q4 inicia no frame N`), 3 entradas na legenda `fontsize 7`.
   - Risco: só visual; em vídeo curto polui o gráfico e o PDF.
   - Correção: uma entrada única "Início de quartil (Q2–Q4)" ou anotar fora da legenda.

6. `APP_PREVIEW_HEIGHT` morto — `src/config.py:192`, `app.py:63`
   - Evidência: `APP_PREVIEW_HEIGHT = 480` nunca referenciado; caption em `app.py:~237` fala em "altura fixa" sem aplicar.
   - Risco: só dívida; layout pode pular durante preview (`APP_PREVIEW_EVERY=5`).
   - Correção: usar o valor no CSS (ex. `.preview-fixo{height:480px}`) ou remover o config.

## Compatibilidade contagem (por que não quebra)

- `pipeline.py:316-327`: `history` ganha `skipped`, mas `report.py:122` usa `extrasaction="ignore"` e `build_quartiles/build_summary` só leem `frame/active/confirmed`. CSV mantém cabeçalho `frame,active,confirmed`.
- `pipeline.py:70-78,314`: `show_hud/hud_compact` só desviam desenho (`return frame`); tracker/counter intocados. `convert_to_h264` só reembala (avc1 + faststart), com fallback `h264_ok=False` + aviso em `app.py:305-307`.
- `src/config.py:189-203`: novos configs só UI/embalagem (`APP_PREVIEW_EVERY/CHUNK`, `HUD_*`, `VIDEO_H264_*`, fontes DejaVu com fallback Helvetica em `report.py:134-145`).
- `slides.html`: só `notes/timer/onerror`; sem JS de contagem.

## APROVADO

APROVADO: sim (diff atual, sem quebra de contagem; pedido original segue pendente, ver AVISO 1).
