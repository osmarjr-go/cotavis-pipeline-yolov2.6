# Contrato da API CotaVis V2.6 (para o app)

Base: `http://<servidor>:8000`. Cabeçalho `X-API-Key: <chave>` em tudo, exceto `/health`.
Toda análise é **assíncrona** e leva minutos em CPU. `cota_cm` (a partir da V2.6) pode vir preenchida, mas é **sempre hipótese NÃO VALIDADA** para revisão humana; vem `null` quando o metro não é lido com segurança.

| Método e rota | Função | Respostas |
|---|---|---|
| `GET /health` | estado do serviço | 200 `{status, versao, motores_prontos, analises_ativas}` |
| `POST /v1/analises` | envia a foto (`multipart`, campo `imagem`) | **202** `{id, status:"NA_FILA", consulta}`; 400 imagem inválida; 401 chave; 413 >20 MiB; 429 fila cheia |
| `GET /v1/analises/{id}` | status e resultado | 200; 404 |
| `GET /v1/analises/{id}/imagem/{tipo}` | PNG; `tipo`: `original`, `deteccoes`, `ocr`, `consolidado`, `v22` | 200; 404 |
| `DELETE /v1/analises/{id}` | apaga análise e arquivos | 204; 409 em andamento; 404 |

## Status
`NA_FILA` → `PROCESSANDO` (traz `decorrido_s`) → `CONCLUIDO` (traz `resultado`) | `FALHA` (traz `erro`) | `INTERROMPIDO` (servidor reiniciou). Consulte a cada 5–10 s; use um limite de espera de pelo menos 30 min. Em 429, tente de novo depois.

## `resultado` (principais campos)
- `status`: `PROCESSADA_NAO_VALIDADA` (normal) ou `FALHA_TOTAL`. `validacao`: sempre `NAO_VALIDADO`. `cota_cm`/`linha_agua`: `null` se não calculáveis (ver acréscimos V2.5/V2.6).
- `imagem`: `{largura, altura}`. **Todas as caixas** estão em pixels dessa imagem já orientada (EXIF), origem no canto superior esquerdo, formato `[x1, y1, x2, y2]`. Use a imagem `original` da API como fundo, não a foto do celular.
- `deteccoes[]`: `{id_objeto, classe: suporte_regua|regua|numero_regua, confianca, box, id_suporte, id_regua}`. Réguas sobrepostas já vêm fundidas (`ids_fundidos`; lista em `reguas_fundidas`).
- `marcacoes_centimetricas[]`: leituras de graduação (`texto`, `confianca_maxima`, `box_imagem`, `id_regua`, `alertas`). Se `texto_ocr_original` difere de `texto`, o valor veio de correção por contexto: mostre como "revisar".
- `identificadores_metricos[]`: numeral do metro (quando lido).
- `sequencias_centimetricas[]`, `hipoteses_contextuais[]`: sequência de graduações e valores interpolados (hipóteses).
- `reguas_creditadas` / `reguas_pendentes`: réguas com/sem âncora métrica.
- `resumo`: `{reguas_distintas, deteccoes_por_classe, marcacoes_centimetricas, cota_disponivel, motivos_sem_cota}` — use para a tela.
- `tempos`: `yolo_s`, `ocr_v21_s`, `ocr_v22_s`, `total_s`. `erros_parciais`: lista de falhas não fatais.

## Exemplo
```python
import requests, time
H = {"X-API-Key": "chave"}
j = requests.post(URL+"/v1/analises", headers=H, files={"imagem": open("foto.jpg","rb")}).json()
while (s := requests.get(URL+j["consulta"], headers=H).json())["status"] in ("NA_FILA","PROCESSANDO"):
    time.sleep(8)
print(s["status"], s.get("resultado", {}).get("resumo"))
```
Os resultados ficam no servidor por `COTAVIS_RETENCAO_H` horas (padrão 24). A API não tem HTTPS nem limite por usuário: coloque atrás de um proxy reverso para uso fora da rede local.


## Acréscimos da V2.4
- `resultado.marcacoes_inferidas[]`: `id_marcador`, `texto` (valor em cm inferido), `box_imagem`, `poligono_imagem`, `id_regua`, `id_sequencia`, `passos_da_ancora`, `ancoras`, `leitura_ocr_concorda`, `metodo` = `CONTAGEM_ARITMETICA_2CM`, `validacao` = `NAO_VALIDADO`, `alertas`.
- `resultado.resumo.marcacoes_inferidas`: contagem.
- `diagnostico_v22.valores_inferidos_aritmetica`.
- O app deve tratar `marcacoes_inferidas` como hipótese (não lida por OCR); a cota continua `null` sem identificador métrico e linha d'água.


## Acréscimos da V2.5
- `resultado.linha_agua[]` (ou `null`): `id_grupo`, `ids_reguas`, `metodo` = `BORDA_INFERIOR_DA_REGUA_CORRIGIDA`, `x_imagem`, `y_imagem`, `y_painel`, `incerteza_px_p90` (7), `alertas`, `validacao`.
- `resultado.niveis_na_regua[]`: `id_grupo`, `nivel_cm_relativo` (cm relativos ao 00 do lance das âncoras), `lance_relativo`, `cm_no_lance`, `incerteza_cm_aprox_p90`, `metodo`, `marcas_de_referencia`, `depende_de_valores_inferidos`, `cota_cm`, `identificador_metrico` (quando ligado), `validacao`.
- `resultado.cota_cm`: número (cm) só quando um identificador de metro foi lido e ligado a uma marca 00; caso contrário `null`, com motivos em `resumo.motivos_sem_cota`.
- `marcacoes_inferidas[].lance_relativo`: 0 no lance das âncoras, −1 no metro abaixo, +1 no metro acima.
- O app deve tratar `linha_agua` e `niveis_na_regua` como hipóteses: a borda inferior da régua pode ser o fim físico dela ou uma oclusão.

## Acréscimos da V2.6
- `identificadores_metricos_v22[*]`: `status_metro` (`METRO_LIDO_CONFIRMADO`, `METRO_LIDO_OCR_SOZINHO_MEIO_METRO`, `METRO_OCR_SEM_CONFIRMACAO_REVISAR`, `METRO_DIVERGENTE_REVISAR`, `METRO_HIPOTESE_SO_CLASSIFICADOR`, `METRO_NAO_LIDO`), `valor_cm_metro` (200, 150… só se aceito, senão `null`), `hipotese_cm_metro`, `evidencia_metro`.
- `cota_cm` só existe com metro aceito; continua `validacao: NAO_VALIDADO` e deve ser tratada como hipótese a confirmar pelo observador. `niveis_na_regua[*].identificador_metrico`: `valor_cm_metro`, `marca_ligada`, `valor_marca_cm`, `lance_da_marca`.
- `metro_v26`: `{aceitos, avisos}`; `tempos.ocr_metro_s`; `resumo.identificadores_metricos_lidos` conta os aceitos.
- O app deve enviar a foto em resolução cheia (números de metro pequenos leem mal).
