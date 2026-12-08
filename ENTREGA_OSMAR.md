# Entrega para o Osmar (app / API) — CotaVis V2.6

1. Leia `CONTRATO_API.md` (campos, status, exemplo) e `README.md` (instalação).
2. Dois ambientes Python: `.venv` (YOLO + scikit-learn/scikit-image/joblib) e `.venv_paddleocr` (PaddleOCR 3.3.0). Variáveis: `COTAVIS_PYTHON_YOLO`, `COTAVIS_PYTHON_OCR`, `COTAVIS_MODELOS` (3 pesos .pt: YOLO11n, YOLO11s, YOLO26n — não vão no zip), `COTAVIS_API_KEY`, `COTAVIS_SAIDA`. Rodar com **um único worker** do uvicorn (fila interna, CPU).
3. Modelos leves em `modelos/metro/` (já incluídos).
4. Teste: `python -m pytest testes` (sem pesos) e `teste_integracao.py` com uma foto real.
5. O que NÃO está validado: tudo sai `NAO_VALIDADO`. Linha d'água e cota são hipóteses (borda inferior da régua pode ser fim físico/oclusão). Só uma foto real foi validada de ponta a ponta; o metro foi medido offline em 284 números do gabarito.
6. Enviar a foto em resolução cheia (1280×960 ou maior); números de metro < 14 px de altura leem mal.
7. Tempo: CPU, dezenas de segundos por foto (o OCR do metro soma ~10–30 s).
8. Foto grande: o pipeline reduz para 1600 px (variável `COTAVIS_LADO_MAX`); coordenadas do resultado estão na imagem processada (use `imagem.escala_processamento`).
9. Métricas e como medir: `METRICAS.md`.
10. Ligação com o app: ver `ponte_cotavis.py` (baixa as fotos da API do Render, processa e gera relatório). Para devolver o resultado ao app falta uma rota na API do Osmar que receba o resumo (campos em `resumir()`): cota_cm, status_metro, linha_dagua_detectada, alertas, validacao.
