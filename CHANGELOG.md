# V2.6.7 (01/12/2026)
- **Foto sem régua não passa pelo OCR**: se o YOLO não acha nenhuma régua com confiança ≥ 0,35 (`COTAVIS_CONF_MIN_REGUA`), o pipeline devolve `tem_regua=false`, `cota_cm=null` e `erros_parciais: OCR_DISPENSADO_SEM_REGUA_CONFIAVEL`, em segundos. Motivo: as fotos 7, 8 e 9 do app eram fotos de teste (mesa, teclado, sala), e as fotos 8 e 9 derrubavam o OCR (0xC0000005) depois de ~15 min.
- `ponte_cotavis.py`: coluna/flag `regua_detectada`.

# V2.6.6 (01/12/2026)
- Se o worker do OCR (Paddle) cair no Windows (`0xC0000005`, código 3221225477), o pipeline reinicia só o OCR com 2 threads e repete a etapa uma vez (o resultado do YOLO é reaproveitado). O log da repetição fica em `sessao_*/ocr_retry.log`. Motivo: 2 de 3 fotos do app falharam assim na ponte; a terceira passou.

# V2.6.5 (01/12/2026) — CORREÇÃO IMPORTANTE
- **A placa de 1 dígito é o LIMITE SUPERIOR do trecho de régua** (ex.: placa 3 = trecho 2,00–3,00 m). A V2.6.3/2.6.4 somava o metro da placa ao nível no trecho (356,56 cm, errado em 1 m). Agora `cota = metro*100 + (nível − 100*(lance+1))`: foto_nova_02 → **256,56 cm**; o observador confirmou **256 cm** no app. O texto "356,56" de entradas anteriores deste arquivo está errado: leia 256,56.
- `ponte_cotavis.py` traz `cota_confirmada`/`cota_sugerida` do app, calcula o erro do pipeline e grava `referencia_cota.csv` (pronto para o relatório de métricas).

# V2.6.4 (01/12/2026)
- `ponte_cotavis.py`: baixa as fotos que o app enviou à API do Osmar (Render), roda o pipeline em cada uma e gera `resumos.json`, `resumos.csv` e `relatorio_demo.html` (para a demonstração). Opção `--enviar-url` devolve o resumo à API quando existir a rota.
- `CONTRATO_API.md`: removidas as frases antigas "cota sempre null".

# V2.6.3 (29/11/2026)
- **Cota calculada na foto real**: placa de 1 dígito = metro do trecho de régua a que pertence (`regra_ligacao: PLACA_DO_TRECHO_DA_REGUA`; lance da marca mais próxima); `cota = metro*100 + cm no trecho`. foto_nova_02: placa 3, nível 56,56 cm no trecho → **cota 256,56 cm** (leitura de campo: 56–58 cm).
- Extrapolação além da última marca numerada até 4 passos (antes 1), com alerta `EXTRAPOLADO_ALEM_DA_ULTIMA_MARCA`, `passos_extrapolados` e incerteza maior (+0,5 cm por passo).
- Resultado da V2.6.2 na foto real: tempo 2204 s → 928 s com a redução para 1600 px; metro da placa 3 confirmado por OCR (4 votos) + classificador, e conferido pelo usuário.
- Teste com a foto real (`resultado_v262_foto_nova_02_1600.json`).

# V2.6.2 (28/11/2026)
- **Tempo**: a foto é reduzida para no máximo 1600 px no lado maior antes de tudo (`COTAVIS_LADO_MAX`, 0 desliga). Motivo: foto 3264×2448 levou 2220 s (2030 s no OCR dos centímetros; recortes de ~1700 px de altura). 1280–1600 px é o regime em que YOLO, OCR e metro foram medidos. Verificado aqui só o YOLO (régua/suporte/números e a borda inferior ≈ iguais a 1600 px); o ganho de tempo e a qualidade do OCR **devem ser confirmados rodando a sua foto**. Coordenadas do resultado ficam na imagem processada: `imagem.largura_original/altura_original/escala_processamento` convertem para a original (dividir por `escala_processamento`).
- **Métricas**: `ferramentas/metricas_cotavis.py` + `METRICAS.md` (precisão, recall, F1, AP50, mAP50-95, erro da linha d'água, métricas do metro, consistência dos centímetros e erro da cota quando houver referência).

# V2.6.1 (28/11/2026)
- Corrigido `KeyError: matriz_imagem_para_painel` no cálculo do nível quando uma régua fica sem retificação (`RETIFICACAO_INDETERMINADA`): a linha d'água continua saindo (em pixels da imagem; `y_painel` null) e o motivo `GXXX:SEM_RETIFICACAO_DO_PAINEL` é registrado. Achado na 1ª rodada real da V2.6.

# V2.6 (28/11/2026) — alterações sobre a V2.5

## Novo: identificador de metro (o "número métrico") lido e usado na cota
- `nucleo/metro_v26.py`. Cada `numero_regua` detectado (até 6 por foto) é lido de duas formas independentes:
  1. **OCR com votação** (worker do Paddle, REC): 7 versões do recorte (original, CLAHE, binarizada invertida, fechada, só-vermelho, "larga", CLAHE larga); caixa alta gira 0/270, caixa larga só 0; só valem leituras que existem nas réguas (1–9, N00, N50). Exige ≥ 2 leituras concordantes e confiança ≥ 0,6.
  2. **Classificador leve HOG+SVM** (worker do YOLO), modelos em `modelos/metro/*.joblib` (treinados com o gabarito do usuário): lê o dígito 1–9 (placa: recorte inteiro; pintado: 1º dígito).
- **Política de acordo**: o metro só é ACEITO (`valor_cm_metro`) se OCR e classificador leem o mesmo dígito. 150/250 (régua cortada em 50): vale o OCR sozinho (o classificador não cobre). Divergência → `METRO_DIVERGENTE_REVISAR`; só classificador → hipótese (`hipotese_cm_metro`); nada disso gera cota.
- Medido offline em 284 números do gabarito (caixas do CVAT, não do YOLO): **aceitou 200 (70,4%), 0 erros**; OCR sozinho: cobertura 81,0%, precisão 97,0% (7 erros). Ressalvas: política escolhida nos mesmos 284 números; validação cruzada do classificador é otimista (fotos da mesma estação); classes 6–8 têm 1–2 amostras; números pequenos (< 14 px de altura) leem mal — o app deve enviar a foto em resolução cheia.
- Novos campos em `identificadores_metricos_v22[*]`: `status_metro`, `valor_cm_metro`, `hipotese_cm_metro`, `evidencia_metro`; `texto` só quando aceito. `metro_v26` (aceitos, avisos). `tempos.ocr_metro_s`.
- **Cota**: `nivel_v25._identificador_ligado` liga o metro à marca de valor `valor_cm_metro % 100` (00 para N00, 50 para N50): `cota_cm = valor_cm_metro + (nível − (valor_da_marca + 100*lance_da_marca))`.
- Falha de import/versão do scikit-learn/joblib não derruba o worker: o classificador fica indisponível (aviso em `metro_v26.avisos`) e o metro cai em `METRO_OCR_SEM_CONFIRMACAO_REVISAR` (sem cota).
- Variável opcional `COTAVIS_MODELOS_METRO` (padrão `<modelos>/metro`). O ambiente do YOLO (`.venv`) precisa de `scikit-learn`, `scikit-image` e `joblib` (a mesma versão que treinou os modelos).

# V2.5 (28/11/2026) — alterações sobre a V2.4

## Novo: linha d'água e nível na régua
- `nucleo/nivel_v25.py`. Medido nos 3 lotes do CVAT (255 pares régua+`linha_agua`): a borda inferior da caixa `regua` do YOLO11s fica a **mediana de 3,1 px** da linha anotada (MAE 4,6 px); corrigindo o viés sistemático (a caixa fica ~6% da largura da régua abaixo da água) cai para **MAE ~3,0 px, mediana 2 px, p90 ~7 px**. A mediana dos 3 modelos empata com o YOLO11s; inferência a 1280 px foi pior. Um refinador por contraste (aprendido, validação cruzada) chegou a MAE 2,7 px; ganho pequeno, **não incluído**. Atenção: os pesos podem ter visto essas imagens no treino (divisão desconhecida); o erro em imagens novas pode ser maior.
- Saída: `linha_agua[]` (y na imagem e no painel, incerteza p90 em px, alertas), `niveis_na_regua[]` (`nivel_cm_relativo`, `lance_relativo`, `cm_no_lance`, `incerteza_cm_aprox_p90`, marcas de referência), `cota_cm`, `motivos_sem_cota_v25`.
- A borda inferior da régua **pode ser o fim físico da régua ou uma oclusão**, e não a água: o alerta `BORDA_INFERIOR_PODE_SER_FIM_FISICO_OU_OCLUSAO` vai em todas as saídas.
- **Cota absoluta só com identificador de metro lido**: o número de metro (`numero_regua` com texto) é ligado à marca `00` mais próxima; `cota_cm = metro*100 + (nível − 100*lance da marca 00)`. Sem leitura, `cota_cm` fica `null` (hoje o OCR do metro ainda não lê na foto_nova_02).
- Sem depender do app: o nº de lances da estação é deduzido pela contagem (cada `00` seguido de `98` é a fronteira de 1 m).

## Alterado
- `propagar_aritmetica` agora **atravessa o lance** (depois de 00 vem 98 do metro abaixo, e 00 do metro acima depois de 98), até `aritmetica_max_lances` (3), e usa uma **rede ajustada por mínimos quadrados** aos últimos 12 pontos casados (robusta ao ruído de ±2 px dos traços). Tolerância 0,30 → 0,50 do passo; máx. passos 60 → 160. `lance_relativo` em cada marcador e em `marcacoes_inferidas`.
- Na foto_nova_02, o painel inteiro (100 traços) passa a ser numerado (antes parava no 00); as dezenas vermelhas do 2º lance caem a ≤ 4 px das posições vistas na imagem.
- `ferramentas/avaliar_linha_agua.py`: mede o erro da linha d'água contra o `annotations.xml` do CVAT (ambiente do YOLO).

# V2.4 (27/11/2026) — alterações sobre a V2.3

## Novo: contagem aritmética de 2 em 2 cm (ideia do usuário)
Depois que uma marcação é confirmada por OCR (âncora), as vizinhas recebem o valor por contagem: cada marca impressa acima tem +2 cm e abaixo −2 cm (respeitando o `sentido` da régua). Independe da escala: o espaçamento em pixels (passo) é estimado **em cada foto** pelas próprias âncoras e atualizado passo a passo (limite de 15% por passo, perspectiva).
- `qualidade_v22.propagar_aritmetica` (chamada logo após `reconstruir`). Parâmetros `aritmetica_*` em `CONFIG` (tolerância 30% do passo, 1 falta seguida tolerada, máx. 60 passos, faixa 0–98).
- Paradas de segurança: OCR forte divergente (`CONFLITO_OCR_REVISAR`), traço ausente na posição esperada, fim da faixa 0–98.
- Status `VALOR_INFERIDO_ARITMETICA`: o valor fica em `hipotese` (nunca em `valor_cm`); leitura de OCR que concorda (conf ≥ 0,75) vira `OCR_CONFIRMADO_CONTAGEM`.
- Auditoria em `sequencias[].aritmetica` (inferidos, conflitos, paradas, `alinhamento_dezenas`: as dezenas vermelhas devem cair em traços mais fortes).
- Saída da API: `marcacoes_inferidas` (metodo `CONTAGEM_ARITMETICA_2CM`, validacao `NAO_VALIDADO`), `resumo.marcacoes_inferidas`, `diagnostico_v22.valores_inferidos_aritmetica`.
- Valores inferidos são contados, não lidos: não geram cota por si; a cota continua exigindo identificador métrico e linha d'água.

## Alterado
- `max_recortes_rec_grupo` 700 → 150 (a V2.3 real mostrou que mais recortes aumentaram o tempo sem novas leituras).
- `VERSAO` 2.4.

## Testes
`testes/test_v23.py`: foto real (G001: ≥35 inferidos, 98→00, decrescente de 2 em 2), invariância de escala (×0,6 e ×3), parada por conflito e por falta de traço.

# V2.3 (26/11/2026) — alterações sobre a V2.2

## Corrigido
- **Régua grande sem traços** (`G001`, `SEM_PERIODICIDADE_CONFIAVEL`): `estimar_periodicidade` por lacunas falhava com mistura de espaçamentos (4, 6 e 8 px). Nova reserva `estimar_periodicidade_espectral` (janelas FFT, exige coerência em ≥60% das janelas) + `afinar_picos`. Na imagem real: 100 traços, passo 7,8 px, `ESPECTRAL_V23`. O painel de `G002` e `G003` continua igual (método antigo tem prioridade). Ruído e perfil constante não passam na reserva.
- **Régua contada duas vezes** (R001 e R002 no mesmo suporte): `nucleo/consolidacao_v23.py` funde caixas de régua com interseção ≥50% da menor, mantém o id de maior confiança, usa a união das caixas e reescreve `id_regua`, `ids_reguas`, `reguas_pendentes` etc. Registro em `reguas_fundidas` e `ids_fundidos`.
- **`teste_integracao.py` quebrado** desde a V2 (`FakeYOLO` sem `IMGSZ`): agora substitui só `detectar_avancado`.
- **Worker travado reutilizado**: o `Worker.run` apaga o JSON anterior e o `Pipeline` se fecha em qualquer falha de worker; a API recria o pipeline na próxima análise.

## Alterado
- `pipeline.py` e `worker.py` reescritos em arquivos únicos (sem `_processar_v21 = ...` nem blocos anexados). Mesmos campos de saída, mais `resumo`, `reguas_fundidas`, `tempos.ocr_v21_s`, `tempos.ocr_v22_s`.
- `qualidade_v22.py`: removido o instalador (inclusive um bloco `__main__` duplicado); `VERSAO` 2.3; `CONFIG` com `espectral_*` e `max_recortes_rec_grupo`; `orcamento_ocr_v23` em cada região.
- `ocr2742.py`: modelos DET/REC por variável de ambiente (padrão inalterado).
- `api.py` (substitui `api_exemplo.py`): chave `X-API-Key`, validação da imagem no envio (400), persistência do status em disco, limpeza por retenção, `DELETE`, ids validados contra *path traversal*, mensagens de erro sem detalhes internos.

## Não alterado
`deteccao25.py`, `geometria26.py`, `ocr2742.py` (exceto modelos), `qualidade_v2.py`, `qualidade_v21.py`, parâmetros de YOLO/WBF.
