# CotaVis PI-I — pipeline operacional V2.6

Recebe uma foto inédita (JPEG/PNG/WebP), roda YOLO11n + YOLO11s + YOLO26n com fusão WBF, geometria da régua e PaddleOCR, e devolve **candidatos não validados**. Não treina, não detecta linha d'água e **não calcula cota** (`cota_cm` é sempre `null`).

## Novidade da V2.6: número de metro
Leitura do identificador de metro por OCR + classificador leve (política de acordo) e cota absoluta quando aceito. Detalhes e números em `CHANGELOG.md`. Ambiente do YOLO: `pip install scikit-learn scikit-image joblib` (mesma versão do treino).

## Novidade da V2.5: linha d'água e nível
A borda inferior da régua detectada (corrigida de um viés de 6% da largura) é a linha d'água; o nível sai por interpolação entre as marcas contadas, atravessando lances de 1 m. A cota absoluta exige um identificador de metro **lido** (senão `cota_cm` = `null`). Erro medido da linha: mediana ~2 px, p90 ~7 px (3 lotes do CVAT; pesos possivelmente vistos no treino). Para medir no seu ambiente: `python ferramentas\avaliar_linha_agua.py --xml annotations.xml --imagens PASTA --peso modelos\YOLO11s.pt`. Tudo `NAO_VALIDADO`.

## Novidade da V2.4: contagem aritmética (2 cm por marca)
Com uma marcação confirmada por OCR, as vizinhas são numeradas por contagem (±2 cm por marca impressa), usando o passo em pixels medido na própria foto, então vale para qualquer distância da câmera. Para se houver conflito forte de OCR, traço faltando ou fim da faixa 0–98. Resultado em `marcacoes_inferidas` (status `NAO_VALIDADO`, método `CONTAGEM_ARITMETICA_2CM`); são valores inferidos, não lidos. Detalhes no CHANGELOG.

## O que mudou da V2.2 para a V2.3
Veja `CHANGELOG.md`. Resumo: detector de traços com reserva espectral (régua grande deixava de ser analisada), fusão de caixas de régua duplicadas, `pipeline.py`/`worker.py` reescritos sem *monkey patches*, tempos por etapa, orçamento de OCR, modelos OCR configuráveis, teste de integração corrigido, API assíncrona com chave, persistência e limpeza.

## Instalação (sobre a pasta V2.2 já configurada)
1. Extraia esta pasta ao lado de `CotaVis_PI1_pipeline_operacional_V22` (a V22 não é alterada).
2. Copie os três pesos `YOLO11n.pt`, `YOLO11s.pt`, `YOLO26n.pt` da `modelos\` da V22 para a `modelos\` da V23 (os pesos não vêm no pacote).
3. Ambientes: `.venv` (torch, ultralytics, ensemble_boxes) e `.venv_paddleocr` (paddle, paddleocr 3.3.0, opencv, scipy, pillow), como antes.

## Testes (sem pesos, sem Paddle)
```powershell
cd C:\CotaVis\CotaVis_V3\CotaVis_PI1_pipeline_operacional_V23
.\.venv_paddleocr\Scripts\python.exe teste_integracao.py
.\.venv_paddleocr\Scripts\python.exe testes\test_v23.py   # a parte da API precisa de: pip install fastapi httpx python-multipart
```
Os testes cobrem geometria/OCR simulados, fusão de réguas e periodicidade com a foto real `foto_nova_02` (fixtures), e a API com um pipeline falso. **Não medem acurácia.**

## Uso direto (linha de comando)
```powershell
.\.venv_paddleocr\Scripts\python.exe pipeline.py C:\CotaVis\foto_nova_02.jpg --python-yolo C:\CotaVis\.venv\Scripts\python.exe --python-ocr .\.venv_paddleocr\Scripts\python.exe --device auto --timeout 7200
```

## API para o app (Osmar)
```powershell
pip install fastapi uvicorn python-multipart pillow
$env:COTAVIS_API_KEY="troque-esta-chave"
$env:COTAVIS_PYTHON_YOLO="C:\CotaVis\.venv\Scripts\python.exe"
$env:COTAVIS_PYTHON_OCR="C:\CotaVis\CotaVis_V3\.venv_paddleocr\Scripts\python.exe"
uvicorn api:app --host 0.0.0.0 --port 8000     # UM único processo (não use --workers > 1)
```
Contrato completo, códigos de erro e exemplo de consumo: **`CONTRATO_API.md`**.

Variáveis: `COTAVIS_API_KEY`, `COTAVIS_PYTHON_YOLO`, `COTAVIS_PYTHON_OCR`, `COTAVIS_MODELOS`, `COTAVIS_SAIDA`, `COTAVIS_DEVICE` (auto|cpu), `COTAVIS_TIMEOUT` (s por etapa, padrão 3600), `COTAVIS_RETENCAO_H` (padrão 24), `COTAVIS_FILA_MAX` (padrão 2), `COTAVIS_OCR_THREADS` (padrão 4), `COTAVIS_OCR_DET` / `COTAVIS_OCR_REC` (padrão `PP-OCRv5_server_det/rec`).

## Desempenho (importante para o app)
Na V2.2, uma foto levou **989 s** em CPU (YOLO 7 s; ~672 s no OCR da V2.1, 128 chamadas de detecção a ~4 s; ~310 s na V2.2). A V2.3 **não** reduz isso por padrão: ela mede cada etapa (`tempos.ocr_v21_s`, `tempos.ocr_v22_s`) e limita os recortes de OCR por régua (`max_recortes_rec_grupo`, padrão 150 desde a V2.4). Como a régua grande agora é analisada, o tempo da V2.3 pode ser parecido ou maior até que se escolha uma das saídas:
- testar os modelos *mobile*: `COTAVIS_OCR_DET=PP-OCRv5_mobile_det` e `COTAVIS_OCR_REC=PP-OCRv5_mobile_rec` — **a acurácia precisa ser reavaliada**;
- reduzir `max_recortes_rec_grupo` em `nucleo/qualidade_v22.py`;
- rodar o Paddle em GPU (hoje o `Paddle` em `nucleo/ocr2742.py` usa `device='cpu'`).
O app deve tratar a análise como tarefa de **minutos**: envie, consulte o status a cada 5–10 s.

## Limitações conhecidas
- Validado só com uma foto real (`foto_nova_02`) e com simulações; falta rodar o conjunto de teste com gabarito.
- Em `foto_nova_02`, a régua grande só teve 8 marcações em cm lidas (80–98). A V2.3 passa a analisá-la fisicamente, mas o ganho de leitura **não foi medido** (o Paddle não pôde ser executado aqui).
- A régua grande está no barranco; sem linha d'água e sem cota.
- O critério de periodicidade por lacunas (V2.2, mantido) aceita ruído aleatório como periódico quando o passo mínimo é pequeno; os traços continuam "candidatos".
- `nucleo/qualidade_v2.py` e `qualidade_v21.py` ainda contêm instaladores e *patches* internos; não foram alterados por falta de testes de regressão.
