# ============================================================
# COTAVIS OPERACIONAL V2.1
# Uniao geometrica e reconstrucao por multiplas ancoras
# ============================================================

from pathlib import Path
from collections import defaultdict
from statistics import median, linear_regression
from itertools import combinations
import argparse
import copy
import json
import math
import shutil
import sys
import uuid

VERSAO = "PI1-operacional-2.1"

CM = "MARCACAO_CENTIMETRICA_CANDIDATA"
IND = "INDETERMINADO"

LIMITES = {
    0: 0.25,
    1: 0.25,
    2: 0.15
}


# ============================================================
# 1. OPERACOES GEOMETRICAS
# ============================================================

def area(b):
    return (
        max(0, b[2] - b[0])
        * max(0, b[3] - b[1])
    )


def inter(a, b):
    return (
        max(0, min(a[2], b[2]) - max(a[0], b[0]))
        * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    )


def cobertura(a, b):
    return inter(a, b) / max(area(a), 1e-9)


def iou(a, b):
    i = inter(a, b)
    return i / max(area(a) + area(b) - i, 1e-9)


def centro(b):
    return (
        (b[0] + b[2]) / 2,
        (b[1] + b[3]) / 2
    )


def uniao(a, b):
    return [
        min(a[0], b[0]),
        min(a[1], b[1]),
        max(a[2], b[2]),
        max(a[3], b[3])
    ]


def sobreposicao_eixo(a, b, eixo):
    tamanho = min(
        a[eixo + 2] - a[eixo],
        b[eixo + 2] - b[eixo]
    )

    comum = max(
        0,
        min(a[eixo + 2], b[eixo + 2])
        - max(a[eixo], b[eixo])
    )

    return comum / max(tamanho, 1e-9)


# ============================================================
# 2. VERIFICAR COMPATIBILIDADE ENTRE CAIXAS
# ============================================================

def caixas_compativeis(a, b, classe):

    if area(a) <= 0 or area(b) <= 0:
        return False

    # Numeros metricos nao devem ser unidos
    # apenas por estarem proximos.

    if classe == 2:
        return iou(a, b) >= 0.65

    if iou(a, b) >= 0.75:
        return True

    eixo = 1 if (
        a[3] - a[1] >= a[2] - a[0]
    ) else 0

    lateral = 1 - eixo

    menor = min(area(a), area(b))
    maior = max(area(a), area(b))

    ios = inter(a, b) / max(menor, 1e-9)

    return (
        ios >= 0.82
        and sobreposicao_eixo(a, b, eixo) >= 0.85
        and sobreposicao_eixo(a, b, lateral) >= 0.85
        and menor / maior <= 0.80
    )


# ============================================================
# 3. CONSOLIDACAO POR UNIAO GEOMETRICA
# ============================================================

def consolidar_v21(dets, limites):

    validas = [
        copy.deepcopy(d)
        for d in dets
        if (
            area(d["box"]) > 0
            and d["confianca"] >= limites[d["classe_id"]]
        )
    ]

    # Priorizar a deteccao BASE.
    # Dentro da BASE, priorizar caixas completas.

    validas.sort(
        key=lambda d: (
            d.get("vista") == "BASE",
            area(d["box"])
            if d.get("vista") == "BASE"
            else d["confianca"]
        ),
        reverse=True
    )

    grupos = []

    for d in validas:

        grupo = next(
            (
                g for g in grupos
                if (
                    g["ancora"]["classe_id"]
                    == d["classe_id"]
                    and caixas_compativeis(
                        g["ancora"]["box"],
                        d["box"],
                        d["classe_id"]
                    )
                )
            ),
            None
        )

        if grupo is None:

            grupos.append({
                "ancora": d,
                "box": list(d["box"]),
                "evidencias": [d]
            })

        else:

            grupo["box"] = uniao(
                grupo["box"],
                d["box"]
            )

            grupo["evidencias"].append(d)

    finais = []

    for g in grupos:

        ev = g["evidencias"]

        por_vista = {}

        for d in ev:

            vista = d.get("vista", "BASE")

            if (
                vista not in por_vista
                or d["confianca"]
                > por_vista[vista]["confianca"]
            ):
                por_vista[vista] = d

        melhor = max(
            ev,
            key=lambda d: d["confianca"]
        )

        classe = melhor["classe_id"]

        tem_base = any(
            d.get("vista") == "BASE"
            for d in ev
        )

        if not tem_base:

            if (
                len(por_vista) < 2
                and melhor["confianca"]
                < limites[classe] + 0.10
            ):
                continue

        d = copy.deepcopy(melhor)

        # Preservar identificador BASE,
        # quando disponivel.

        if g["ancora"].get("id_objeto"):
            d["id_objeto"] = (
                g["ancora"]["id_objeto"]
            )

        d["box"] = [
            float(x) for x in g["box"]
        ]

        d["box_ancora"] = list(
            g["ancora"]["box"]
        )

        d["vistas_confirmadoras"] = list(
            por_vista
        )

        d["quantidade_vistas"] = len(
            por_vista
        )

        d["evidencias_multiescala"] = ev

        d["metodo_consolidacao"] = (
            "UNIAO_GEOMETRICA_V21_NAO_VALIDADA"
        )

        finais.append(d)

    return finais


def tratar_contencao_v21(dets):

    # A consolidacao anterior ja realizou
    # a uniao das caixas compativeis.
    # Preservar evidencias para auditoria.

    auditoria = []

    for d in dets:

        evidencias = d.get(
            "evidencias_multiescala", []
        )

        if len(evidencias) > 1:

            auditoria.append({
                "classe_id": d["classe_id"],
                "box_final": d["box"],
                "box_ancora": d["box_ancora"],
                "caixas_originais": [
                    e["box"] for e in evidencias
                ],
                "motivo": (
                    "UNIAO_GEOMETRICA_DE_EVIDENCIAS"
                ),
                "validacao": "NAO_VALIDADO"
            })

    return dets, auditoria


# ============================================================
# 4. EVIDENCIAS OCR POR ORIENTACAO
# ============================================================

def evidencias_por_orientacao(ponto, angulo):

    grupos = {}

    for leitura in ponto["leituras"]:

        if leitura.get("orientacao") != angulo:
            continue

        texto = leitura.get("texto_numerico")

        if not isinstance(texto, str):
            continue

        if (
            len(texto) != 2
            or not texto.isascii()
            or not texto.isdigit()
        ):
            continue

        valor = int(texto)

        # Convencao das escalas de 2 em 2 cm.

        if valor < 0 or valor > 98 or valor % 2:
            continue

        conf = float(
            leitura.get("confianca") or 0
        )

        if conf < 0.65:
            continue

        g = grupos.setdefault(
            valor,
            {
                "texto": texto,
                "valor": valor,
                "hashes": set(),
                "confianca": 0.0
            }
        )

        g["confianca"] = max(
            g["confianca"],
            conf
        )

        # Nao contabilizar o mesmo recorte
        # repetido como nova evidencia.

        if conf >= 0.85:

            identidade = leitura.get(
                "hash_recorte"
            ) or leitura["id_leitura"]

            g["hashes"].add(identidade)

    saida = []

    for g in grupos.values():

        saida.append({
            "texto": g["texto"],
            "valor": g["valor"],
            "votos": len(g["hashes"]),
            "confianca": g["confianca"]
        })

    return sorted(
        saida,
        key=lambda a: (
            a["votos"],
            a["confianca"]
        ),
        reverse=True
    )


# ============================================================
# 5. PROJECAO DAS MARCACOES NO EIXO DA REGUA
# ============================================================

def preparar_pontos(registro, regua, candidatos, leituras):

    rid = regua["id_objeto"]

    eixo = registro.get(
        "eixos", {}
    ).get(rid, {})

    if (
        eixo.get("status") != "EIXO_CANDIDATO"
        or eixo.get("angulo") is None
    ):
        return []

    angulo = math.radians(
        eixo["angulo"]
    )

    u = (
        math.cos(angulo),
        math.sin(angulo)
    )

    v = (
        -u[1],
        u[0]
    )

    origem = centro(regua["box"])

    idx = {
        l["id_leitura"]: l
        for l in leituras
    }

    pontos = []

    for c in candidatos:

        # Utilizar somente localizacoes
        # textuais geometricamente delimitadas.

        if (
            c.get("precisao_espacial")
            != "POLIGONO_DETECTADO_PADDLE"
        ):
            continue

        if c.get("roi_multiplos_textos"):
            continue

        # Proteger regioes de identificadores
        # metricos contra classificacao cm.

        if c.get("ids_numeros_yolo"):
            continue

        b = c["box_imagem"]

        if cobertura(b, regua["box"]) < 0.65:
            continue

        x, y = centro(b)

        dx = x - origem[0]
        dy = y - origem[1]

        p = dx * u[0] + dy * u[1]
        l = dx * v[0] + dy * v[1]

        altura = (
            abs(u[0]) * (b[2] - b[0])
            + abs(u[1]) * (b[3] - b[1])
        )

        pontos.append({
            "id": c["id_candidato"],
            "p": float(p),
            "l": float(l),
            "h": float(altura),
            "box": b,
            "leituras": [
                idx[i]
                for i in c.get("ids_leituras", [])
                if i in idx
            ]
        })

    return pontos


# ============================================================
# 6. IDENTIFICACAO DE ANCORAS CONFIAVEIS
# ============================================================

def obter_ancoras(pontos, angulo):

    ancoras = []

    for p in pontos:

        alternativas = evidencias_por_orientacao(
            p, angulo
        )

        if not alternativas:
            continue

        melhor = alternativas[0]

        if (
            melhor["votos"] < 2
            or melhor["confianca"] < 0.90
        ):
            continue

        # Se duas leituras da mesma orientacao
        # possuem evidencias equivalentes,
        # nao utilizar como ancora.

        if (
            len(alternativas) > 1
            and melhor["votos"]
            <= alternativas[1]["votos"]
        ):
            continue

        ancoras.append({
            **p,
            **melhor,
            "origem": "ANCORA_OCR"
        })

    return ancoras


# ============================================================
# 7. ESTIMATIVA DO ESPACAMENTO ENTRE MARCACOES
# ============================================================

def estimar_passo(ancoras, altura):

    passos = []

    ordenadas = sorted(
        ancoras,
        key=lambda p: p["p"]
    )

    for a, b in combinations(ordenadas, 2):

        dv = abs(
            b["valor"] - a["valor"]
        )

        if not 2 <= dv <= 8:
            continue

        if abs(a["l"] - b["l"]) > 0.65 * altura:
            continue

        dx = b["p"] - a["p"]

        passo = dx / (dv / 2)

        if 0.55 * altura <= passo <= 2.5 * altura:

            passos.append(passo)

    if len(passos) < 3:
        return None

    return float(median(passos))


# ============================================================
# 8. PROGRAMACAO DINAMICA ENTRE ANCORAS
# ============================================================

def caminho_ancoras(ancoras, passo, altura, sentido):

    nos = sorted(
        ancoras,
        key=lambda p: p["p"]
    )

    if not nos:
        return []

    def peso(n):
        return (
            1.0
            + 0.1 * min(n["votos"], 5) / 5
        )

    dp = [peso(n) for n in nos]

    anterior = [-1] * len(nos)

    for j in range(len(nos)):

        b = nos[j]

        for i in range(j):

            a = nos[i]

            dv = (
                b["valor"] - a["valor"]
            ) * sentido

            if not 2 <= dv <= 12:
                continue

            if abs(a["l"] - b["l"]) > 0.65 * altura:
                continue

            dx = b["p"] - a["p"]

            passo_local = dx / (dv / 2)

            # A perspectiva pode modificar
            # gradualmente o espacamento.

            if not (
                0.65 * passo
                <= passo_local
                <= 1.40 * passo
            ):
                continue

            penalidade = (
                0.03 * (dv / 2 - 1)
            )

            score = (
                dp[i] + peso(b) - penalidade
            )

            if score > dp[j]:

                dp[j] = score

                anterior[j] = i

    j = max(
        range(len(dp)),
        key=dp.__getitem__
    )

    caminho = []

    while j >= 0:

        caminho.append(nos[j])

        j = anterior[j]

    return caminho[::-1]


# ============================================================
# 9. DETERMINAR A MELHOR ORIENTACAO
# ============================================================

def selecionar_sequencia(pontos):

    resultados = []

    for angulo in (0, 90, 180, 270):

        ancoras = obter_ancoras(
            pontos, angulo
        )

        if len(ancoras) < 5:
            continue

        altura = float(
            median(a["h"] for a in ancoras)
        )

        # Eliminar fragmentos muito pequenos
        # e caixas que abrangem varios numeros.

        ancoras = [
            a for a in ancoras
            if (
                0.50 * altura
                <= a["h"]
                <= 1.65 * altura
            )
        ]

        passo = estimar_passo(
            ancoras, altura
        )

        if passo is None:
            continue

        for sentido in (-1, 1):

            caminho = caminho_ancoras(
                ancoras,
                passo,
                altura,
                sentido
            )

            if len(caminho) < 5:
                continue

            resultados.append({
                "orientacao": angulo,
                "sentido": sentido,
                "altura": altura,
                "passo": passo,
                "ancoras": caminho
            })

    if not resultados:
        return None

    resultados.sort(
        key=lambda r: (
            len(r["ancoras"]),
            sum(
                min(a["votos"], 5)
                for a in r["ancoras"]
            )
        ),
        reverse=True
    )

    melhor = resultados[0]

    # Abster-se quando duas orientacoes
    # quase equivalentes atribuem valores
    # diferentes as mesmas regioes.

    principal = {
        a["id"]: a["valor"]
        for a in melhor["ancoras"]
    }

    for outra in resultados[1:]:

        if (
            len(outra["ancoras"])
            < len(melhor["ancoras"]) - 1
        ):
            continue

        concorrente = {
            a["id"]: a["valor"]
            for a in outra["ancoras"]
        }

        comuns = (
            set(principal)
            & set(concorrente)
        )

        if (
            len(comuns) >= 3
            and any(
                principal[i] != concorrente[i]
                for i in comuns
            )
        ):
            return None

    return melhor


# ============================================================
# 10. CONTAGEM MATEMATICA BIDIRECIONAL
# ============================================================

def reconstruir_intervalos(pontos, modelo):

    ancoras = modelo["ancoras"]

    sentido = modelo["sentido"]

    angulo = modelo["orientacao"]

    altura = modelo["altura"]

    ocupados = {
        a["id"] for a in ancoras
    }

    escolhidos = [
        dict(a) for a in ancoras
    ]

    hipoteses = []

    def procurar(valor, posicao, lateral, passo, refs,
                 permitir_hipotese):

        if not 0 <= valor <= 98:
            return

        candidatos = []

        for p in pontos:

            if p["id"] in ocupados:
                continue

            if not (
                0.50 * altura
                <= p["h"]
                <= 1.65 * altura
            ):
                continue

            erro = abs(
                p["p"] - posicao
            )

            if erro > max(2, 0.40 * passo):
                continue

            if abs(p["l"] - lateral) > 0.65 * altura:
                continue

            ev = evidencias_por_orientacao(
                p, angulo
            )

            esperado = next(
                (
                    a for a in ev
                    if a["valor"] == valor
                ),
                None
            )

            candidatos.append(
                (
                    p,
                    esperado,
                    erro
                )
            )

        com_ocr = [
            x for x in candidatos
            if (
                x[1] is not None
                and x[1]["confianca"] >= 0.75
            )
        ]

        if com_ocr:

            p, ev, erro = max(
                com_ocr,
                key=lambda x: (
                    x[1]["votos"],
                    x[1]["confianca"],
                    -x[2]
                )
            )

            escolhidos.append({
                **p,
                **ev,
                "origem": "OCR_CONFIRMADO_POR_CONTAGEM",
                "ancoras": refs
            })

            ocupados.add(p["id"])

        elif permitir_hipotese and candidatos:

            # Sem texto correspondente,
            # somente propor uma hipotese.
            # Nao criar uma leitura OCR ficticia.

            p, _, erro = min(
                candidatos,
                key=lambda x: x[2]
            )

            hipoteses.append({
                "id_candidato": p["id"],
                "hipotese": f"{valor:02d}",
                "ancoras": refs,
                "status": (
                    "HIPOTESE_INTERPOLACAO_REVISAR"
                ),
                "metodo": (
                    "CONTAGEM_ENTRE_ANCORAS_V21"
                )
            })

            ocupados.add(p["id"])

    # --------------------------------------------------------
    # Contar entre duas ancoras reais.
    # --------------------------------------------------------

    for a, b in zip(ancoras, ancoras[1:]):

        quantidade = (
            abs(b["valor"] - a["valor"]) // 2
        )

        if quantidade <= 1:
            continue

        passo = (
            b["p"] - a["p"]
        ) / quantidade

        for k in range(1, quantidade):

            fracao = k / quantidade

            valor = (
                a["valor"] + sentido * 2 * k
            )

            posicao = (
                a["p"]
                + fracao * (b["p"] - a["p"])
            )

            lateral = (
                a["l"]
                + fracao * (b["l"] - a["l"])
            )

            procurar(
                valor,
                posicao,
                lateral,
                passo,
                [a["id"], b["id"]],
                True
            )

    # --------------------------------------------------------
    # Extensao acima da primeira ancora.
    # Somente com evidencia OCR correspondente.
    # --------------------------------------------------------

    a, b = ancoras[:2]

    passo = (
        b["p"] - a["p"]
    ) / (
        abs(b["valor"] - a["valor"]) / 2
    )

    procurar(
        a["valor"] - sentido * 2,
        a["p"] - passo,
        a["l"],
        passo,
        [a["id"], b["id"]],
        False
    )

    # --------------------------------------------------------
    # Extensao abaixo da ultima ancora.
    # Somente com evidencia OCR correspondente.
    # --------------------------------------------------------

    a, b = ancoras[-2:]

    passo = (
        b["p"] - a["p"]
    ) / (
        abs(b["valor"] - a["valor"]) / 2
    )

    procurar(
        b["valor"] + sentido * 2,
        b["p"] + passo,
        b["l"],
        passo,
        [a["id"], b["id"]],
        False
    )

    escolhidos.sort(
        key=lambda p: p["p"]
    )

    return escolhidos, hipoteses


# ============================================================
# 11. RECONSTRUCAO DE TODAS AS REGUAS
# ============================================================

def reconstruir_v21(registro, candidatos, resultado, ocr=None):

    antigas = resultado.get(
        "sequencias_centimetricas", []
    )

    leituras = resultado.get(
        "leituras", []
    )

    planos = []

    for regua in registro["deteccoes_script25"]:

        if regua["classe_id"] != 1:
            continue

        rid = regua["id_objeto"]

        pontos = preparar_pontos(
            registro,
            regua,
            candidatos,
            leituras
        )

        restantes = pontos[:]

        ordem = 0

        # Permitir mais de uma sequencia,
        # sem atravessar reinicios de escala.

        while len(restantes) >= 5:

            modelo = selecionar_sequencia(
                restantes
            )

            if modelo is None:
                break

            escolhidos, hipoteses = (
                reconstruir_intervalos(
                    restantes,
                    modelo
                )
            )

            ordem += 1

            sid = f"{rid}_V21_SEQ{ordem:02d}"

            valores = [
                n["valor"]
                for n in escolhidos
            ]

            posicoes = [
                n["p"]
                for n in escolhidos
            ]

            ajuste = linear_regression(
                valores, posicoes
            )

            sequencia = {
                "id_sequencia": sid,
                "id_regua": rid,
                "ids_candidatos": [
                    n["id"] for n in escolhidos
                ],
                "valores": valores,
                "posicoes_axiais": posicoes,
                "posicoes_laterais": [
                    n["l"] for n in escolhidos
                ],
                "sentido": (
                    "CRESCENTE_NO_EIXO"
                    if ajuste.slope > 0
                    else "DECRESCENTE_NO_EIXO"
                ),
                "ajuste_px_por_unidade_exploratorio": (
                    float(ajuste.slope)
                ),
                "intercepto_exploratorio": (
                    float(ajuste.intercept)
                ),
                "status": (
                    "SEQUENCIA_CANDIDATA_NAO_CALIBRADA"
                ),
                "orientacao_ocr": modelo["orientacao"],
                "quantidade_ancoras": len(
                    modelo["ancoras"]
                ),
                "ancoras": [
                    a["id"]
                    for a in modelo["ancoras"]
                ],
                "metodo_v21": (
                    "CONTAGEM_MULTIPLAS_ANCORAS"
                )
            }

            for h in hipoteses:

                h["id_regua"] = rid

                h["id_sequencia"] = sid

                c = next(
                    c for c in candidatos
                    if c["id_candidato"] == h["id_candidato"]
                )

                h["texto_bruto"] = c.get("texto")

            planos.append({
                "sequencia": sequencia,
                "escolhidos": escolhidos,
                "hipoteses": hipoteses
            })

            # Remover a faixa ja interpretada.
            # Preservar outras colunas e segmentos.

            usados = {
                n["id"] for n in escolhidos
            }

            lateral = median(
                n["l"] for n in escolhidos
            )

            pmin = min(posicoes)
            pmax = max(posicoes)

            restantes = [
                p for p in restantes
                if (
                    p["id"] not in usados
                    and not (
                        pmin - modelo["passo"] * 0.4
                        <= p["p"]
                        <= pmax + modelo["passo"] * 0.4
                        and abs(p["l"] - lateral)
                        <= modelo["altura"] * 0.65
                    )
                )
            ]

    # --------------------------------------------------------
    # Verificar conflitos entre sequencias.
    # --------------------------------------------------------

    valores_por_id = defaultdict(set)

    for plano in planos:

        for n in plano["escolhidos"]:

            valores_por_id[n["id"]].add(
                n["valor"]
            )

    conflitos = {
        i for i, valores in valores_por_id.items()
        if len(valores) > 1
    }

    planos = [
        p for p in planos
        if not any(
            n["id"] in conflitos
            for n in p["escolhidos"]
        )
    ]

    sequencias = []

    decisoes = {}

    hipoteses = []

    idx = {
        c["id_candidato"]: c
        for c in candidatos
    }

    reguas_reconstruidas = set()

    for plano in planos:

        s = plano["sequencia"]

        rid = s["id_regua"]

        reguas_reconstruidas.add(rid)

        sequencias.append(s)

        hipoteses.extend(
            plano["hipoteses"]
        )

        for n in plano["escolhidos"]:

            c = idx[n["id"]]

            if n["id"] not in decisoes:

                c["texto_ocr_original"] = c.get(
                    "texto_ocr_original"
                ) or c.get("texto")

                c["confianca_ocr_original"] = (
                    c.get("confianca_ocr_original")
                    or c.get("confianca_maxima")
                )

                c["divergencia_original"] = (
                    c.get("divergencia")
                )

            c["texto"] = n["texto"]

            c["confianca_maxima"] = float(
                n["confianca"]
            )

            c["divergencia"] = False

            c["metodo_decisao"] = n["origem"]

            c["origem_v21"] = n["origem"]

            decisoes[n["id"]] = {
                "id": n["id"],
                "valor": n["valor"],
                "texto": n["texto"],
                "confianca": n["confianca"],
                "origem": n["origem"],
                "ancoras": n.get("ancoras", []),
                "votos": n["votos"],
                "id_regua": rid,
                "id_sequencia": s["id_sequencia"],
                "orientacao": s["orientacao_ocr"],
                "posicao": n["p"],
                "lateral": n["l"]
            }

    # Preservar sequencias anteriores quando
    # nao houver reconstrucao nova confiavel.

    # Preservar somente sequencias de reguas
    # que continuam existindo apos a consolidacao.

    reguas_validas = {
        d["id_objeto"]
        for d in registro["deteccoes_script25"]
        if d["classe_id"] == 1
    }

    for s in antigas:

        # Descartar sequencias de caixas eliminadas
        # ou incorporadas pela uniao geometrica.

        if s["id_regua"] not in reguas_validas:
            continue

        # Nao duplicar sequencias reconstruidas.

        if s["id_regua"] in reguas_reconstruidas:
            continue
     

        conflito = any(
            cid in decisoes
            and decisoes[cid]["valor"] != valor
            for cid, valor in zip(
                s["ids_candidatos"],
                s["valores"]
            )
        )

        if not conflito:
            sequencias.append(s)

    return sequencias, decisoes, hipoteses


# ============================================================
# 12. ELIMINAR DUPLICIDADES CENTIMETRICAS
# ============================================================

def finalizar_v21(candidatos, decisoes, hipoteses):

    principais = [
        c for c in candidatos
        if (
            c["id_candidato"] in decisoes
            and c["categoria"] == CM
        )
    ]

    for c in candidatos:

        if c["id_candidato"] in decisoes:
            continue

        if c["categoria"] != CM:
            continue

        a = c["box_imagem"]

        for principal in principais:

            b = principal["box_imagem"]

            ios = (
                inter(a, b)
                / max(min(area(a), area(b)), 1e-9)
            )

            if ios < 0.50:
                continue

            ca = centro(a)
            cb = centro(b)

            distancia = math.hypot(
                ca[0] - cb[0],
                ca[1] - cb[1]
            )

            tamanho = max(
                b[2] - b[0],
                b[3] - b[1]
            )

            if distancia > tamanho:
                continue

            if (
                c.get("id_regua")
                and principal.get("id_regua")
                and c["id_regua"] != principal["id_regua"]
            ):
                continue

            c["categoria"] = IND

            c["alertas"].append(
                "PROVAVEL_DUPLICIDADE_CENTIMETRICA_V21"
            )

            c["duplicado_de"] = (
                principal["id_candidato"]
            )

            break

    idx = {
        c["id_candidato"]: c
        for c in candidatos
    }

    por_id = defaultdict(set)

    for h in hipoteses:

        por_id[h["id_candidato"]].add(
            h["hipotese"]
        )

    for cid, valores in por_id.items():

        if len(valores) == 1 and cid not in decisoes:

            idx[cid]["hipotese_contextual"] = (
                next(iter(valores))
            )


# ============================================================
# 13. AUDITORIA SEM EXECUTAR YOLO OU PADDLEOCR
# ============================================================

def auditar(pasta):

    pasta = Path(pasta).resolve()

    yolo = json.loads(
        (pasta / "yolo.json").read_text(
            encoding="utf-8"
        )
    )["resultado"]

    ocr = json.loads(
        (pasta / "ocr.json").read_text(
            encoding="utf-8"
        )
    )["resultado"]

    dets = []

    # Recuperar as deteccoes BASE preservadas.

    for d in yolo["deteccoes_finais"]:

        dets.extend(
            e for e in d.get(
                "evidencias_multiescala", []
            )
            if e.get("vista") == "BASE"
        )

    if not dets:

        dets = [
            dict(d, vista="BASE")
            for d in yolo["deteccoes_finais"]
        ]

    # Recuperar as inferencias adicionais.

    for vista, grupo in yolo[
        "deteccoes_wbf_brutas"
    ].items():

        if vista in (
            "P00",
            "SUPRESSOES_GEOMETRICAS"
        ):
            continue

        dets.extend(
            dict(d, vista=vista)
            for d in grupo
            if "classe_id" in d
        )

    novas = consolidar_v21(
        dets, LIMITES
    )

    prefixos = {
        0: "S",
        1: "R",
        2: "N"
    }

    existentes = {
        d["id_objeto"]
        for d in novas
        if d.get("id_objeto")
    }

    for d in novas:

        if d.get("id_objeto"):
            continue

        contador = 1

        while True:

            identificador = (
                f"{prefixos[d['classe_id']]}"
                f"{contador:03d}"
            )

            if identificador not in existentes:
                break

            contador += 1

        d["id_objeto"] = identificador

        existentes.add(identificador)

    registro = {
        "deteccoes_script25": novas,
        "eixos": ocr["eixos"]
    }

    sequencias, decisoes, hipoteses = (
        reconstruir_v21(
            registro,
            ocr["candidatos"],
            ocr
        )
    )

    raiz = Path(__file__).resolve().parent

    saida = (
        raiz / "auditoria_v21"
        / (pasta.name + "_" + uuid.uuid4().hex[:8])
    )

    saida.mkdir(
        parents=True,
        exist_ok=False
    )

    relatorio = {
        "versao": VERSAO,
        "modo": "AUDITORIA_SEM_NOVA_INFERENCIA",
        "deteccoes_anteriores": len(
            yolo["deteccoes_finais"]
        ),
        "deteccoes_consolidadas": len(novas),
        "deteccoes": novas,
        "ancoras_ocr": sum(
            d["origem"] == "ANCORA_OCR"
            for d in decisoes.values()
        ),
        "ocr_confirmado_por_contagem": sum(
            d["origem"] == "OCR_CONFIRMADO_POR_CONTAGEM"
            for d in decisoes.values()
        ),
        "decisoes": list(decisoes.values()),
        "sequencias": sequencias,
        "hipoteses": hipoteses,
        "inferencias_yolo": 0,
        "inferencias_paddleocr": 0,
        "validacao": "NAO_VALIDADO"
    }

    (saida / "auditoria.json").write_text(
        json.dumps(
            relatorio,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    # Criar previa visual, sem alterar
    # nenhuma imagem da execucao original.

    from PIL import Image, ImageDraw

    idx = {
        c["id_candidato"]: c
        for c in ocr["candidatos"]
    }

    with Image.open(pasta / "entrada.png") as original:

        im = original.convert("RGB")

        draw = ImageDraw.Draw(im)

        cores = {
            0: "#2288ff",
            1: "#00aa55",
            2: "#ff9900"
        }

        for d in novas:

            b = d["box"]

            cor = cores[d["classe_id"]]

            draw.rectangle(
                b,
                outline=cor,
                width=2
            )

            draw.text(
                (b[0], max(0, b[1] - 14)),
                d["id_objeto"],
                fill=cor
            )

        for cid, decisao in decisoes.items():

            b = idx[cid]["box_imagem"]

            cor = (
                "#00cc55"
                if decisao["origem"] == "ANCORA_OCR"
                else "#0088ff"
            )

            draw.rectangle(
                b,
                outline=cor,
                width=2
            )

            draw.text(
                (b[2] + 5, b[1]),
                decisao["texto"],
                fill=cor,
                stroke_width=1,
                stroke_fill="black"
            )

        for h in hipoteses:

            b = idx[
                h["id_candidato"]
            ]["box_imagem"]

            draw.rectangle(
                b,
                outline="#ffbb00",
                width=2
            )

            draw.text(
                (b[2] + 5, b[1]),
                h["hipotese"] + "?",
                fill="#ffbb00",
                stroke_width=1,
                stroke_fill="black"
            )

        im.save(
            saida / "previa_v21.png"
        )

    resumo = {
        "deteccoes_anteriores": (
            relatorio["deteccoes_anteriores"]
        ),
        "deteccoes_consolidadas": len(novas),
        "ancoras_ocr": relatorio["ancoras_ocr"],
        "ocr_confirmado_por_contagem": (
            relatorio["ocr_confirmado_por_contagem"]
        ),
        "hipoteses": len(hipoteses),
        "sequencias": [
            s["valores"] for s in sequencias
        ],
        "inferencias_yolo": 0,
        "inferencias_paddleocr": 0,
        "saida": str(saida)
    }

    print(
        json.dumps(
            resumo,
            ensure_ascii=False,
            indent=2
        )
    )


# ============================================================
# 14. AUTOTESTES
# ============================================================

def autoteste():

    a = [10, 10, 100, 500]

    b = [20, 420, 99, 510]

    assert uniao(a, b) == [
        10, 10, 100, 510
    ]

    assert caixas_compativeis(a, b, 1)

    # Duas reguas distintas nao devem
    # ser automaticamente unidas.

    assert not caixas_compativeis(
        [10, 10, 100, 500],
        [10, 505, 100, 1000],
        1
    )

    assert not caixas_compativeis(
        [10, 10, 100, 500],
        [150, 10, 240, 500],
        1
    )

    # Testar evidencias fracas e fortes.

    dets = [
        {
            "classe_id": 1,
            "box": a,
            "confianca": 0.80,
            "vista": "BASE"
        },
        {
            "classe_id": 1,
            "box": b,
            "confianca": 0.30,
            "vista": "960"
        },
        {
            "classe_id": 1,
            "box": [1, 1, 120, 600],
            "confianca": 0.001,
            "vista": "1280"
        }
    ]

    resultado = consolidar_v21(
        dets, LIMITES
    )

    assert len(resultado) == 1

    assert resultado[0]["box"] == [
        10, 10, 100, 510
    ]

    assert resultado[0]["quantidade_vistas"] == 2

    # Testar a sequencia de dois em dois.

    pontos = []

    for i, n in enumerate(
        [98, 96, 94, 92, 90, 88]
    ):

        pontos.append({
            "id": f"P{i}",
            "p": i * 20.0,
            "l": 10.0,
            "h": 18.0,
            "box": [0, i * 20, 15, i * 20 + 18],
            "leituras": [
                {
                    "id_leitura": f"L{i}_{j}",
                    "hash_recorte": f"H{i}_{j}",
                    "texto_numerico": str(n),
                    "orientacao": 0,
                    "confianca": 0.99
                }
                for j in range(3)
            ]
        })

    modelo = selecionar_sequencia(
        pontos
    )

    assert modelo is not None

    assert modelo["orientacao"] == 0

    assert [
        a["valor"]
        for a in modelo["ancoras"]
    ] == [
        98, 96, 94, 92, 90, 88
    ]

    print(
        "AUTOTESTES V2.1 OK: "
        "uniao geometrica, separacao de reguas, "
        "limiares e sequencia de ancoras."
    )


# ============================================================
# 15. INSTALAR V2.1 SEM ALTERAR V2.0
# ============================================================

def substituir(texto, antigo, novo):

    if antigo not in texto:

        raise RuntimeError(
            "Codigo V2 diferente do esperado: "
            + antigo[:120]
        )

    return texto.replace(
        antigo, novo, 1
    )


def instalar():

    raiz = Path(__file__).resolve().parent

    origem = (
        raiz / "CotaVis_PI1_pipeline_operacional_V2"
    )

    destino = (
        raiz / "CotaVis_PI1_pipeline_operacional_V21"
    )

    temporario = (
        raiz / (destino.name + "_instalacao")
    )

    obrigatorios = [
        "pipeline.py",
        "worker.py",
        "api_exemplo.py",
        "nucleo/qualidade_v2.py",
        "nucleo/ocr2742.py",
        "nucleo/deteccao25.py",
        "nucleo/geometria26.py",
        "modelos/YOLO11n.pt",
        "modelos/YOLO11s.pt",
        "modelos/YOLO26n.pt"
    ]

    for nome in obrigatorios:

        if not (origem / nome).is_file():

            raise FileNotFoundError(
                origem / nome
            )

    if destino.exists() or temporario.exists():

        raise FileExistsError(
            "A V2.1 ou sua instalacao temporaria "
            "ja existe. Nenhuma pasta foi alterada."
        )

    autoteste()

    shutil.copytree(
        origem,
        temporario,
        ignore=shutil.ignore_patterns(
            "resultados",
            "__pycache__",
            "*.pyc",
            ".venv",
            ".venv_paddleocr"
        )
    )

    try:

        shutil.copy2(
            Path(__file__),
            temporario / "nucleo" / "qualidade_v21.py"
        )

        p = (
            temporario / "nucleo" / "qualidade_v2.py"
        )

        texto = p.read_text(
            encoding="utf-8-sig"
        )

        texto = substituir(
            texto,
            "aceitas = decodificar_sequencias(\n"
            "        g, cs, ss, ocr\n"
            "    )",

            "ss, aceitas, hip_v21 = reconstruir_v21(\n"
            "        g, cs, resultado, ocr\n"
            "    )\n"
            "    if not aceitas:\n"
            "        aceitas = decodificar_sequencias("
            "g, cs, ss, ocr)"
        )

        texto = substituir(
            texto,
            "    ocr.classify(g, cs, ss)\n",

            "    ocr.classify(g, cs, ss)\n"
            "    finalizar_v21(cs, aceitas, hip_v21)\n"
        )

        texto = substituir(
            texto,
            "    hh, tt = ocr.contextual(\n"
            "        g, cs, ss\n"
            "    )",

            "    hh, tt = ocr.contextual(\n"
            "        g, cs, ss\n"
            "    )\n"
            "    hh.extend(hip_v21)"
        )

        texto = texto.replace(
            "PI1-operacional-2.0",
            VERSAO
        )

        # Redirecionar a consolidacao anterior
        # para as novas funcoes.

        texto += (
            "\n\n"
            "from nucleo.qualidade_v21 import (\n"
            "    consolidar_v21,\n"
            "    tratar_contencao_v21,\n"
            "    reconstruir_v21,\n"
            "    finalizar_v21\n"
            ")\n"
            "consolidar_deteccoes = consolidar_v21\n"
            "tratar_contencao = tratar_contencao_v21\n"
        )

        p.write_text(
            texto,
            encoding="utf-8"
        )

        # Atualizar identificacao da versao
        # e preservar o contrato da API.

        p = temporario / "pipeline.py"

        texto = p.read_text(
            encoding="utf-8-sig"
        )

        texto = substituir(
            texto,
            "PI1-operacional-2.0",
            VERSAO
        )

        p.write_text(
            texto,
            encoding="utf-8"
        )

        p = temporario / "api_exemplo.py"

        texto = p.read_text(
            encoding="utf-8-sig"
        )

        texto = texto.replace(
            "version='2.0'",
            "version='2.1'"
        )

        p.write_text(
            texto,
            encoding="utf-8"
        )

        # Validar a sintaxe dos scripts.

        for p in temporario.rglob("*.py"):

            compile(
                p.read_text(
                    encoding="utf-8-sig"
                ),
                str(p),
                "exec"
            )

        (temporario / "LEIA_V21.txt").write_text(
            "COTAVIS OPERACIONAL V2.1\n\n"
            "Uniao geometrica de caixas compativeis.\n"
            "Reconstrucao centimetrica por ancoras.\n"
            "Separacao das orientacoes OCR.\n"
            "Contagem bidirecional de dois em dois.\n"
            "Hipoteses matematicas separadas do OCR.\n"
            "Modelos treinados preservados.\n"
            "Endpoints da API preservados.\n"
            "Sem identificacao da linha d'agua.\n"
            "Sem calculo da cota.\n"
            "Resultados experimentais nao validados.\n",
            encoding="utf-8"
        )

        temporario.rename(destino)

    except Exception:

        # Preservar a versao original e a
        # instalacao incompleta para diagnostico.

        print(
            "Instalacao interrompida. "
            "A V2 original permanece intacta."
        )

        raise

    print()
    print("=" * 60)
    print("COTAVIS V2.1 INSTALADO")
    print("=" * 60)
    print(destino)
    print("Pesos e versoes anteriores preservados.")
    print("Autotestes internos aprovados.")
    print("Inferencia integrada ainda a validar.")


# ============================================================
# 16. EXECUCAO
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--autoteste",
        action="store_true"
    )

    parser.add_argument(
        "--auditar",
        type=Path
    )

    args = parser.parse_args()

    if args.autoteste:

        autoteste()

    elif args.auditar:

        autoteste()

        auditar(args.auditar)

    else:

        instalar()
