# Métricas do CotaVis — o que medir, por quê, e como rodar

Ferramenta única: `ferramentas/metricas_cotavis.py` (subcomandos `deteccao`, `metro`, `resultados`).
Regra de ouro: **métrica só vale em foto que o modelo não viu no treino**. Se os pesos foram treinados com as fotos anotadas (não sabemos a divisão), os números abaixo são **otimistas**. Use `--lista-teste lista.txt` (um nome de foto por linha) para medir só nas fotos separadas para teste.

## 1. Conceitos (para leigo)
- **IoU** (interseção sobre união): quanto a caixa prevista cobre a caixa anotada, de 0 (nada) a 1 (idêntica). Uma previsão é **acerto (TP)** se IoU ≥ limiar (0,5 = "mais ou menos no lugar certo"; 0,9 = "quase exata").
- **TP / FP / FN**: acerto / falso alarme (caixa onde não há objeto) / objeto que o modelo não achou.
- **Precisão** = TP/(TP+FP): "das caixas que o modelo desenhou, quantas estavam certas". Baixa = muitos falsos alarmes. Importa porque um falso alarme pode virar régua ou metro inventado.
- **Recall** = TP/(TP+FN): "dos objetos que existem, quantos o modelo achou". Baixo = o sistema "não vê" réguas/números e devolve nada.
- **F1** = média harmônica de precisão e recall; um número só que cai se qualquer um dos dois cair.
- **AP50** = área sob a curva precisão×recall com IoU 0,5, variando o limiar de confiança. Resume o modelo **sem depender de um limiar de confiança escolhido**. Mede "achou e classificou bem".
- **mAP50-95** = média do AP em 10 limiares de IoU (0,50 a 0,95) e nas classes. Mede também **o quão justa é a caixa**. É a mais exigente e a que importa para a linha d'água, que depende da borda inferior da caixa.
- **MAE / RMSE / viés** (erros de medida, em px ou cm): MAE = erro médio absoluto; RMSE pune erros grandes; viés = erro médio com sinal (sistemático para cima/baixo); p90 = "em 90% dos casos o erro é menor que isto".
- **Cobertura** = fração em que o sistema se atreve a responder; **precisão entre os lidos** = acerto quando responde. No metro e na cota, **é melhor deixar em branco do que errar**: cobertura baixa é aceitável, precisão baixa não.

## 2. O que medir em cada etapa
| Etapa | Métricas | Por quê | Gabarito |
|---|---|---|---|
| Suporte, régua, número métrico (YOLO) | precisão, recall, F1, AP50, mAP50-95 por classe | achar o objeto certo; sem régua não há nada | caixas do CVAT ✔ |
| Linha d'água | MAE, RMSE, viés, mediana, p90 em px; % dentro de 5/10 px; erro/largura da régua | 1 px na foto ≈ alguns mm na régua; o viés mostra erro sistemático | polilinha `linha_agua` do CVAT ✔ |
| Número métrico (OCR + leve) | cobertura, precisão entre os lidos, recall e F1 por valor (100, 200, 150…), confusões | o metro erra a cota em 1 m inteiro | `gabarito_metro.py` ✔ |
| Números centimétricos | **só consistência interna** (âncoras lidas, inferidas por contagem, conflitos, traços) | não existe gabarito por marca no CVAT; sem ele não há acurácia real | ✘ (precisa de gabarito, ver §5) |
| Cota do rio | MAE, RMSE, viés, % dentro de ±1/±2/±5 cm, cobertura | é o número entregue ao usuário | leitura de referência por foto ✘ (ver §5) |

## 3. Medidas hoje (nos seus 3 lotes: 880 fotos, 271 anotadas; pesos a 640 px)
Atenção: ~2/3 das fotos não têm anotação **mas têm régua** (verificado: 470 delas têm "régua" prevista com confiança ≥ 0,7). Por isso a ferramenta calcula as métricas **só nas 271 fotos anotadas**; contar as outras como "sem objeto" derruba a precisão para ~0,25 por engano.

| Peso | Classe | Precisão | Recall | F1 | AP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| YOLO11s | suporte_regua | 0,856 | 0,969 | 0,909 | 0,968 | 0,651 |
| YOLO11s | régua | 0,907 | 0,934 | 0,920 | 0,947 | 0,589 |
| YOLO11s | número_régua | 0,866 | 0,872 | 0,869 | 0,887 | 0,592 |
| YOLO11n | média 3 classes | 0,877 | 0,892 | 0,883 | 0,913 | 0,594 |
| YOLO11s | média 3 classes | 0,876 | 0,925 | 0,899 | 0,934 | 0,611 |
| YOLO26n | média 3 classes | 0,878 | 0,903 | 0,889 | 0,917 | 0,607 |

Leitura: achar o objeto é bom (AP50 ≈ 0,93); a precisão das **caixas justas** é bem menor (mAP50-95 ≈ 0,61), e é aí que a linha d'água sofre. O YOLO11s é o melhor dos três isolados.
- **Linha d'água** (YOLO11s, 246 pares): viés −0,01 px, MAE 3,35 px, RMSE 4,95 px, mediana 2,15 px, p90 7,7 px, 79% dentro de 5 px, 94% dentro de 10 px; 9 régua sem detecção.
- **Número métrico** (OCR sozinho, 284 números): cobertura 81,0%, precisão entre os lidos 97,0%, F1 macro 0,873. Com a política de acordo (OCR + leve): 70,4% aceitos, 0 erros.
- **Ressalvas**: possível treino/teste misturados; caixas a 640 px (o pipeline usa o conjunto dos 3 pesos + WBF, não medido aqui); a foto do metro real pode ser muito pior que o gabarito (p.ex. tinta descascada).

## 4. Relatório único (todas as métricas dos 5 itens)
`ferramentas/metricas_cotavis.py relatorio --deteccao-json metricas_deteccao\metricas_deteccao.json --metro-csv ...\por_numero.csv --pasta resultados [--referencia referencia_cota.csv]` gera `metricas_relatorio\relatorio_metricas.md` com: precisão, recall, F1, IoU médio, AP50, mAP50-95 (suporte, régua, número métrico); viés, MAE, RMSE, mediana, p90 (linha d'água e cota); cobertura e precisão entre os lidos (metro e cota). Também escreve `referencia_cota_modelo.csv` para você preencher.

## 4b. Como rodar (PowerShell, na pasta do pacote)
```powershell
# Detecção + linha d'água (ambiente do YOLO), um peso de cada vez a 640 px
C:\CotaVis\.venv\Scripts\python.exe ferramentas\metricas_cotavis.py deteccao --modo pesos --imgsz 640 ^
  --pesos modelos\YOLO11n.pt modelos\YOLO11s.pt modelos\YOLO26n.pt ^
  --lote C:\CotaVis\dados_metro\01_dados_corrigidos\lote_01\anotacoes\annotations.xml C:\CotaVis\dados_metro\01_dados_corrigidos\lote_01\imagens_originais ^
  --lote ...lote_02... --lote ...lote_03... --saida metricas_deteccao

# O conjunto real do pipeline (3 pesos + WBF), mais lento (~15 s/foto): use --limite
C:\CotaVis\.venv\Scripts\python.exe ferramentas\metricas_cotavis.py deteccao --modo ensemble --limite 60 --lote ... --saida metricas_ensemble

# Metro (saída do avaliar_ocr_metro.py)
C:\CotaVis\CotaVis_V3\.venv_paddleocr\Scripts\python.exe ferramentas\metricas_cotavis.py metro --csv resultados_ocr_metro_completo\por_numero.csv

# Resultados da API (+ cota, se houver referência)
C:\CotaVis\CotaVis_V3\.venv_paddleocr\Scripts\python.exe ferramentas\metricas_cotavis.py resultados --pasta resultados --referencia referencia_cota.csv
```

## 5. O que falta para medir centímetros e cota de verdade
- **Centímetros**: um gabarito por foto, mesmo pequeno (20–30 fotos): `imagem; valor lido na marca X; posição aproximada`. Mais simples: anotar no CVAT 3 números por régua (um no topo, um no meio, um embaixo) com o valor. Dá para medir acerto por dígito.
- **Cota**: `referencia_cota.csv` com `id,cota_cm_referencia` (id = nome da pasta de resultado; valor = leitura de campo do observador/limnígrafo no mesmo horário da foto). Sem isso a cota **não tem acurácia calculável** — só cobertura. Com 30–50 pares já dá MAE/RMSE úteis.
- Metas sugeridas (a discutir): linha d'água p90 ≤ 5 px; metro precisão ≥ 99% entre os aceitos; cota ±2 cm em ≥ 80% das fotos com cota emitida.
