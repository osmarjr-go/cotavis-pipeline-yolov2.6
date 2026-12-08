# ============================================================
# COTAVIS - PROJETO INTEGRADOR I
# ATUALIZADOR OPERACIONAL V2.0
# Prioridade: qualidade do reconhecimento
# ============================================================

from pathlib import Path
from collections import defaultdict
from itertools import combinations
import copy
import math
import shutil
import subprocess
import sys

VERSAO = "PI1-operacional-2.1"


# ============================================================
# 1. GEOMETRIA DAS DETECCOES
# ============================================================

def area(b):
    return max(0, b[2]-b[0]) * max(0, b[3]-b[1])


def inter(a, b):
    return (
        max(0, min(a[2], b[2])-max(a[0], b[0]))
        * max(0, min(a[3], b[3])-max(a[1], b[1]))
    )


def iou(a, b):
    return inter(a, b) / max(area(a)+area(b)-inter(a,b), 1e-9)


def cobertura(a, b):
    return inter(a, b) / max(area(a), 1e-9)


def centro(b):
    return ((b[0]+b[2])/2, (b[1]+b[3])/2)


def expandir(b, w, h, margem=0.20):
    dx = (b[2]-b[0])*margem
    dy = (b[3]-b[1])*margem

    return [
        max(0, math.floor(b[0]-dx)),
        max(0, math.floor(b[1]-dy)),
        min(w, math.ceil(b[2]+dx)),
        min(h, math.ceil(b[3]+dy))
    ]


# ============================================================
# 2. CONSOLIDACAO DE DETECCOES MULTIESCALA
# ============================================================

def consolidar_deteccoes(dets, limites):

    import numpy as np

    grupos = []

    ordenadas = sorted(
        dets,
        key=lambda d: d["confianca"],
        reverse=True
    )

    for d in ordenadas:

        if area(d["box"]) <= 0:
            continue

        opcoes = []

        for i, grupo in enumerate(grupos):

            a = grupo[0]

            if a["classe_id"] != d["classe_id"]:
                continue

            sobreposicao = iou(a["box"], d["box"])

            if sobreposicao >= 0.55:
                opcoes.append((sobreposicao, i))

        if opcoes:
            grupos[max(opcoes)[1]].append(d)
        else:
            grupos.append([d])

    saida = []

    for grupo in grupos:

        # Uma evidencia por vista.
        # Variantes da mesma fotografia nao sao independentes.

        por_vista = {}

        for d in grupo:

            vista = d.get("vista", "BASE")

            if (
                vista not in por_vista
                or d["confianca"] > por_vista[vista]["confianca"]
            ):
                por_vista[vista] = d

        evidencias = list(por_vista.values())

        melhor = max(
            evidencias,
            key=lambda d: d["confianca"]
        )

        classe = melhor["classe_id"]

        tem_base = any(
            d.get("vista") == "BASE"
            for d in grupo
        )

        minimo = limites[classe]

        # Preservar a cobertura original.
        # Candidatos novos isolados exigem mais evidencia.

        if not tem_base:

            if melhor["confianca"] < minimo:
                continue

            if (
                len(evidencias) == 1
                and melhor["confianca"] < minimo + 0.10
            ):
                continue

        pesos = [
            max(0.001, d["confianca"])**2
            for d in evidencias
        ]

        caixas = [
            d["box"] for d in evidencias
        ]

        caixa = np.average(
            caixas,
            axis=0,
            weights=pesos
        ).tolist()

        final = dict(melhor)

        final["box"] = [
            float(x) for x in caixa
        ]

        final["vistas_confirmadoras"] = list(
            por_vista
        )

        final["quantidade_vistas"] = len(
            por_vista
        )

        final["evidencias_multiescala"] = copy.deepcopy(
            evidencias
        )

        final["confianca"] = float(
            melhor["confianca"]
        )

        saida.append(final)

    return saida


# ============================================================
# 3. SUPRESSAO CONSERVADORA DE CAIXAS CONTIDAS
# ============================================================

def tratar_contencao(dets):

    mantidas = []
    suprimidas = []

    for d in dets:

        # A regra atua somente nas caixas de regua.

        if d["classe_id"] != 1:
            mantidas.append(d)
            continue

        duplicada = False

        for maior in dets:

            if maior is d:
                continue

            if maior["classe_id"] != 1:
                continue

            a = d["box"]
            b = maior["box"]

            if area(b) <= area(a):
                continue

            proporcao = area(a)/max(area(b), 1)

            mesma_orientacao = (
                (a[3]-a[1] >= a[2]-a[0])
                ==
                (b[3]-b[1] >= b[2]-b[0])
            )

            horizontal = (
                b[2]-b[0] > b[3]-b[1]
            )

            eixo = 0 if horizontal else 1

            ca = centro(a)
            cb = centro(b)

            comprimento = max(
                b[eixo+2]-b[eixo], 1
            )

            perto_extremidade = (
                abs(ca[eixo]-cb[eixo])
                / comprimento >= 0.30
            )

            # Um identificador proprio pode indicar
            # que o trecho menor seja um segmento real.

            numero_local = any(
                n["classe_id"] == 2
                and cobertura(n["box"], a) >= 0.50
                for n in dets
            )

            if (
                cobertura(a, b) >= 0.90
                and proporcao <= 0.30
                and mesma_orientacao
                and perto_extremidade
                and not numero_local
                and d["confianca"] <= (
                    maior["confianca"]*0.65
                )
                and d.get("quantidade_vistas", 1) <= 2
            ):

                suprimidas.append({
                    "deteccao": copy.deepcopy(d),
                    "referencia": copy.deepcopy(maior),
                    "motivo": "PROVAVEL_FRAGMENTO_CONTIDO",
                    "validacao": "NAO_VALIDADO"
                })

                duplicada = True
                break

        if not duplicada:
            mantidas.append(d)

    return mantidas, suprimidas


# ============================================================
# 4. YOLO MULTIESCALA + TTA + RECORTES
# ============================================================

def detectar_avancado(mod, modelos, imagem):

    import cv2

    h, w = imagem.shape[:2]

    original = mod.detectar_imagem(
        modelos,
        imagem
    )

    base, tratamentos, inicial, _, raw = original

    brutas = dict(raw)

    dets = [
        dict(d, vista="BASE")
        for d in base
    ]

    tamanho_anterior = mod.IMGSZ

    def executar(
        recorte,
        vista,
        tamanho,
        origem=(0, 0),
        espelhada=False,
        tratamento="P00",
        localizada=False
    ):

        if recorte.size == 0:
            return

        mod.IMGSZ = tamanho

        rh, rw = recorte.shape[:2]

        img = (
            cv2.flip(recorte, 1)
            if espelhada else recorte
        )

        resultado = mod.executar_wbf(
            modelos,
            img,
            tratamento
        )

        registradas = []

        for d in resultado:

            d = dict(d)

            x1, y1, x2, y2 = d["box"]

            if espelhada:

                x1, x2 = rw-x2, rw-x1

            # Evitar detecoes de objetos cortados
            # pelos limites artificiais do recorte.

            if localizada:

                borda = (
                    (x1 <= 3 and origem[0] > 0)
                    or (y1 <= 3 and origem[1] > 0)
                    or (
                        x2 >= rw-3
                        and origem[0]+rw < w
                    )
                    or (
                        y2 >= rh-3
                        and origem[1]+rh < h
                    )
                )

                if borda:
                    continue

            d["box"] = [
                float(x1+origem[0]),
                float(y1+origem[1]),
                float(x2+origem[0]),
                float(y2+origem[1])
            ]

            d["vista"] = vista

            registradas.append(d)

            dets.append(d)

        brutas[vista] = registradas

        tratamentos.append(vista)

    try:

        # Inferencia em resolucoes superiores.

        executar(
            imagem,
            "MULTIESCALA_960",
            960
        )

        executar(
            imagem,
            "MULTIESCALA_1280",
            1280
        )

        # TTA manual: espelhamento horizontal
        # com remapeamento das coordenadas.

        executar(
            imagem,
            "TTA_ESPELHADA_960",
            960,
            espelhada=True
        )

        # Tratamentos anteriores, aplicados tambem
        # em uma resolucao maior.

        executar(
            imagem,
            "GAUSSIANO_960",
            960,
            tratamento="P01"
        )

        executar(
            imagem,
            "BILATERAL_960",
            960,
            tratamento="P08"
        )

        # Localizar regioes promissoras antes
        # da busca em recortes.

        preliminares = consolidar_deteccoes(
            dets,
            mod.CONF_MINIMA
        )

        regioes = []

        for d in preliminares:

            if d["classe_id"] not in (0, 1):
                continue

            b = expandir(
                d["box"], w, h, 0.30
            )

            if area(b) >= 0.90*w*h:
                continue

            if any(
                iou(b, anterior) >= 0.80
                for anterior in regioes
            ):
                continue

            regioes.append(b)

        # Busca localizada nos suportes e reguas.

        for i, b in enumerate(regioes, 1):

            x, y, X, Y = b

            recorte = imagem[y:Y, x:X]

            executar(
                recorte,
                f"LOCAL_{i:03d}_960",
                960,
                origem=(x, y),
                localizada=True
            )

            executar(
                recorte,
                f"LOCAL_{i:03d}_1280",
                1280,
                origem=(x, y),
                localizada=True
            )

        # Busca complementar por quadrantes
        # sobrepostos quando nao foi encontrada
        # alguma das classes fisicas.

        classes = {
            d["classe_id"]
            for d in preliminares
        }

        if classes != {0, 1, 2}:

            for iy, fy in enumerate((0.0, 0.35)):
                for ix, fx in enumerate((0.0, 0.35)):

                    x = int(w*fx)
                    y = int(h*fy)

                    X = min(w, x+math.ceil(w*0.65))
                    Y = min(h, y+math.ceil(h*0.65))

                    executar(
                        imagem[y:Y, x:X],
                        f"QUADRANTE_{iy}_{ix}",
                        960,
                        origem=(x, y),
                        localizada=True
                    )

    finally:

        mod.IMGSZ = tamanho_anterior

    finais = consolidar_deteccoes(
        dets,
        mod.CONF_MINIMA
    )

    finais, suprimidas = tratar_contencao(
        finais
    )

    brutas["SUPRESSOES_GEOMETRICAS"] = (
        suprimidas
    )

    finais = mod.preparar_associacoes(
        finais,
        w,
        h
    )

    motivos = mod.motivos_insuficiencia(
        finais
    )

    return (
        finais,
        tratamentos,
        inicial,
        motivos,
        brutas
    )


# ============================================================
# 5. AJUSTE ROBUSTO POR CONSENSO
# ============================================================

def ajuste_robusto(x, y):

    import numpy as np

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 4:
        return None

    melhor = None

    # Consenso deterministico por pares.
    # Evita depender de uma unica amostragem aleatoria.

    for i, j in combinations(range(len(x)), 2):

        dx = x[j]-x[i]

        if abs(dx) < 4:
            continue

        a = (y[j]-y[i])/dx

        if abs(a) < 0.25:
            continue

        b = y[i]-a*x[i]

        residuos = np.abs(
            y-(a*x+b)
        )

        tolerancia = max(
            2.0, abs(a)*2*0.30
        )

        inliers = residuos <= tolerancia

        quantidade = int(
            inliers.sum()
        )

        if quantidade < 4:
            continue

        qualidade = (
            quantidade,
            -float(
                residuos[inliers].mean()
            )
        )

        if melhor is None or qualidade > melhor[0]:

            melhor = (
                qualidade,
                inliers
            )

    if melhor is None:
        return None

    inliers = melhor[1]

    a, b = np.polyfit(
        x[inliers],
        y[inliers],
        1
    )

    if abs(a) < 0.25:
        return None

    return float(a), float(b)


# ============================================================
# 6. ALTERNATIVAS REAIS DE RECONHECIMENTO
# ============================================================

def alternativas_centimetricas(c):

    alternativas = {}

    entradas = list(
        c.get("alternativas", [])
    )

    entradas.append({
        "texto": c.get("texto"),
        "confianca_maxima": c.get(
            "confianca_maxima", 0
        ),
        "variantes_fortes": 0
    })

    for a in entradas:

        texto = a.get("texto")

        if not isinstance(texto, str):
            continue

        if (
            len(texto) != 2
            or not texto.isascii()
            or not texto.isdigit()
        ):
            continue

        valor = int(texto)

        if valor < 0 or valor > 98:
            continue

        if valor % 2 != 0:
            continue

        conf = float(
            a.get("confianca_maxima", 0)
        )

        if conf < 0.55:
            continue

        fortes = int(
            a.get("variantes_fortes", 0)
        )

        # Pontuacao experimental, nao probabilidade.
        # O bonus e limitado porque os tratamentos
        # nao constituem evidencias independentes.

        score = (
            conf
            + 0.04*min(fortes, 5)
        )

        anterior = alternativas.get(valor)

        if anterior is None or score > anterior["score"]:

            alternativas[valor] = {
                "texto": texto,
                "valor": valor,
                "confianca": conf,
                "score": score
            }

    return list(
        alternativas.values()
    )


# ============================================================
# 7. PROGRAMACAO DINAMICA - SEQUENCIA GLOBAL
# ============================================================

def melhor_caminho(nos, inclinacao):

    if not nos:
        return []

    nos = sorted(
        nos,
        key=lambda n: n["posicao"]
    )

    dp = [
        n["score"] for n in nos
    ]

    anterior = [-1]*len(nos)

    passo = abs(inclinacao)*2

    for j in range(len(nos)):

        b = nos[j]

        for i in range(j):

            a = nos[i]

            if a["id"] == b["id"]:
                continue

            dv = b["valor"]-a["valor"]

            dx = (
                b["posicao"]
                - a["posicao"]
            )

            if dx <= max(1, passo*0.30):
                continue

            # Cada sequencia segue uma direcao.
            # Nao permite atravessar 02 -> 98.

            if dv*inclinacao <= 0:
                continue

            if abs(dv) > 24:
                continue

            esperado = inclinacao*dv

            erro = abs(dx-esperado)

            limite = max(
                3.0,
                passo*0.55,
                abs(esperado)*0.15
            )

            if erro > limite:
                continue

            penalidade = (
                0.30*erro/limite
                + 0.025*max(0, abs(dv)/2-1)
            )

            score = (
                dp[i]
                + b["score"]
                - penalidade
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
# 8. DECODIFICACAO CONTEXTUAL DA ESCALA
# ============================================================

def decodificar_sequencias(r, cs, sequencias, ocr):

    import numpy as np

    idx = {
        c["id_candidato"]: c
        for c in cs
    }

    reguas = {
        d["id_objeto"]: d
        for d in ocr.rulers(r)
    }

    propostas = defaultdict(list)

    caminhos = {}

    for s in sequencias:

        rid = s["id_regua"]

        if rid not in reguas:
            continue

        d = reguas[rid]

        u, v, confiavel = ocr.axis(r, d)

        if not confiavel:
            continue

        origem = ocr.center(d["box"])

        ajuste = ajuste_robusto(
            s["valores"],
            s["posicoes_axiais"]
        )

        if ajuste is None:
            continue

        a, b = ajuste

        ancoras = dict(
            zip(
                s["ids_candidatos"],
                s["valores"]
            )
        )

        if len(ancoras) < 4:
            continue

        lateral = float(
            np.median(
                s["posicoes_laterais"]
            )
        )

        largura = max(
            1.0,
            abs(v[0])*(d["box"][2]-d["box"][0])
            + abs(v[1])*(d["box"][3]-d["box"][1])
        )

        tolerancia_lateral = max(
            3.0,
            largura*0.22
        )

        passo = abs(a)*2

        # Extensao limitada da sequencia.
        # Nao inferir marcacoes distantes sem ancora.

        minimo = max(
            0, min(s["valores"])-4
        )

        maximo = min(
            98, max(s["valores"])+4
        )

        nos = []

        for c in cs:

            cid = c["id_candidato"]

            if (
                c.get("precisao_espacial")
                == "ROI_INTEIRA"
            ):
                continue

            caixa = c["box_imagem"]

            if cobertura(caixa, d["box"]) < 0.60:
                continue

            # Proteger identificadores metricos
            # sustentados por deteccoes proprias.

            if (
                cid not in ancoras
                and c.get("ids_numeros_yolo")
                and c["categoria"] == ocr.MET
            ):
                continue

            delta = (
                ocr.center(caixa)-origem
            )

            p = float(delta@u)
            l = float(delta@v)

            if abs(l-lateral) > tolerancia_lateral:
                continue

            for alt in alternativas_centimetricas(c):

                n = alt["valor"]

                if n < minimo or n > maximo:
                    continue

                if cid in ancoras and n != ancoras[cid]:
                    continue

                # Uma unica marca por valor.
                # Ancoras existentes sao preservadas.

                if (
                    cid not in ancoras
                    and n in ancoras.values()
                ):
                    continue

                esperado = a*n+b

                erro = abs(p-esperado)

                tolerancia = max(
                    2.0, passo*0.38
                )

                if erro > tolerancia:
                    continue

                score = (
                    alt["score"]
                    - 0.35*erro/tolerancia
                )

                if cid in ancoras:
                    score += 4.0

                nos.append({
                    "id": cid,
                    "valor": n,
                    "texto": alt["texto"],
                    "confianca": alt["confianca"],
                    "posicao": p,
                    "lateral": l,
                    "score": score
                })

        caminho = melhor_caminho(
            nos, a
        )

        ids = {
            n["id"] for n in caminho
        }

        # Nunca substituir uma sequencia
        # se o novo ajuste perder ancoras.

        if not set(ancoras).issubset(ids):
            continue

        caminhos[s["id_sequencia"]] = caminho

        for n in caminho:

            if n["id"] in ancoras:
                continue

            propostas[n["id"]].append(
                dict(
                    n,
                    id_regua=rid,
                    id_sequencia=s["id_sequencia"]
                )
            )

    aceitas = {}

    for cid, opcoes in propostas.items():

        # Se sequencias diferentes sugerirem
        # numeros diferentes, manter a incerteza.

        valores = {
            p["valor"]
            for p in opcoes
        }

        if len(valores) != 1:
            continue

        # Proteger candidatos que ja sejam
        # ancoras de outras sequencias.

        valores_anteriores = {
            valor
            for s in sequencias
            for ident, valor in zip(
                s["ids_candidatos"],
                s["valores"]
            )
            if ident == cid
        }

        if (
            valores_anteriores
            and valores_anteriores != valores
        ):
            continue

        melhor = max(
            opcoes,
            key=lambda n: n["score"]
        )

        c = idx[cid]

        c["texto_ocr_original"] = c.get("texto")

        c["confianca_ocr_original"] = (
            c.get("confianca_maxima")
        )

        c["divergencia_original"] = (
            c.get("divergencia")
        )

        c["texto"] = melhor["texto"]

        c["confianca_maxima"] = (
            melhor["confianca"]
        )

        c["divergencia"] = False

        c["metodo_decisao"] = (
            "ALTERNATIVA_OCR_COM_CONTEXTO_GLOBAL"
        )

        c["evidencia_contextual_v2"] = opcoes

        aceitas[cid] = melhor

    for s in sequencias:

        sid = s["id_sequencia"]

        caminho = caminhos.get(sid)

        if not caminho:
            continue

        ancoras = set(
            s["ids_candidatos"]
        )

        selecionados = [
            n for n in caminho
            if n["id"] in ancoras
            or (
                n["id"] in aceitas
                and aceitas[n["id"]]["valor"]
                == n["valor"]
            )
        ]

        s["ids_candidatos"] = [
            n["id"] for n in selecionados
        ]

        s["valores"] = [
            n["valor"] for n in selecionados
        ]

        s["posicoes_axiais"] = [
            n["posicao"] for n in selecionados
        ]

        s["posicoes_laterais"] = [
            n["lateral"] for n in selecionados
        ]

        s["metodo_v2"] = (
            "CONSENSO_ROBUSTO_PROGRAMACAO_DINAMICA"
        )

    return aceitas


# ============================================================
# 9. PRE-PROCESSAMENTO COMPLEMENTAR
# ============================================================

def tratamento_adicional(im, nome):

    import cv2
    import numpy as np

    cinza = cv2.cvtColor(
        im,
        cv2.COLOR_BGR2GRAY
    )

    if nome == "V2_ADAPTATIVO":

        menor = min(cinza.shape)

        bloco = min(31, menor)

        if bloco % 2 == 0:
            bloco -= 1

        if bloco < 3:
            return None

        img = cv2.adaptiveThreshold(
            cinza,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            bloco,
            5
        )

    elif nome == "V2_CANAL_VERDE":

        img = im[:, :, 1]

    elif nome == "V2_CANAL_AZUL":

        img = im[:, :, 0]

    elif nome == "V2_CONTRASTE_LOCAL":

        img = cv2.createCLAHE(
            3.0, (4, 4)
        ).apply(cinza)

    elif nome == "V2_GAMMA_ESCURO":

        tabela = np.array([
            (i/255)**1.4*255
            for i in range(256)
        ], dtype=np.uint8)

        return cv2.LUT(im, tabela)

    else:

        raise ValueError(nome)

    return cv2.cvtColor(
        img,
        cv2.COLOR_GRAY2BGR
    )


# ============================================================
# 10. OCR AVANCADO
# ============================================================

def reconhecer_avancado(
    geo, ocr, engine, record, job
):

    import numpy as np

    g = geo.processar_imagem(
        record,
        job/"geometria",
        "completo"
    )

    ocr.validar_entrada([g])

    im = ocr.ler_imagem(
        record["caminho_imagem"]
    )

    tratamento_original = ocr.treatment

    direct_original = ocr.ImageOCR.direct

    warp_original = ocr.warp_text

    def tratamento(imagem, nome):

        if nome.startswith("V2_"):

            return tratamento_adicional(
                imagem, nome
            )

        return tratamento_original(
            imagem, nome
        )

    def direct(
        self,
        roi,
        variants,
        angles=(0,),
        parents=None
    ):

        variantes = list(variants)

        if (
            roi["tipo"] in ocr.DIRETOS
            and 0 in angles
        ):

            variantes.extend([
                "V2_ADAPTATIVO",
                "V2_CANAL_VERDE",
                "V2_CANAL_AZUL",
                "V2_CONTRASTE_LOCAL",
                "V2_GAMMA_ESCURO"
            ])

        return direct_original(
            self,
            roi,
            tuple(dict.fromkeys(variantes)),
            angles,
            parents
        )

    def warp(imagem, poligono):

        try:

            return warp_original(
                imagem,
                poligono
            )

        except ValueError:

            # Fallback retangular somente quando
            # ainda existe uma area util.

            b = ocr.bbox(poligono)

            if (
                b[2]-b[0] < 3
                or b[3]-b[1] < 3
            ):
                raise

            recorte, _ = ocr.crop(
                imagem, b
            )

            return recorte

    ocr.treatment = tratamento

    ocr.ImageOCR.direct = direct

    ocr.warp_text = warp

    try:

        resultado = ocr.process(
            g,
            im,
            engine,
            job,
            job/"geometria",
            "experimental"
        )

    finally:

        ocr.treatment = tratamento_original

        ocr.ImageOCR.direct = direct_original

        ocr.warp_text = warp_original

    cs = resultado["candidatos"]

    ss = resultado["sequencias_centimetricas"]

    resultado["comparacao_antes_contexto_v2"] = {
        "metricos": sum(
            c["categoria"] == ocr.MET for c in cs
        ),
        "centimetricos": sum(
            c["categoria"] == ocr.CM for c in cs
        ),
        "reguas_creditadas": len(
            resultado["reguas_creditadas"]
        )
    }

    ss, aceitas, hip_v21 = reconstruir_v21(
        g, cs, resultado, ocr
    )
    if not aceitas:
        aceitas = decodificar_sequencias(g, cs, ss, ocr)

    # Reclassificar considerando as sequencias
    # aprimoradas antes da atribuicao global.

    ocr.classify(g, cs, ss)
    finalizar_v21(cs, aceitas, hip_v21)

    for c in cs:

        if c["id_candidato"] in aceitas:

            c["alertas"].append(
                "DECISAO_CONTEXTUAL_V2_NAO_VALIDADA"
            )

    hh, tt = ocr.contextual(
        g, cs, ss
    )
    hh.extend(hip_v21)

    creditos, agregadas, ambiguas = (
        ocr.global_association(
            g, cs, ss, tt
        )
    )

    resultado.update({
        "versao_operacional": VERSAO,

        "candidatos": cs,

        "sequencias_centimetricas": ss,

        "reguas_creditadas": creditos,

        "reguas_pendentes": sorted(
            {
                d["id_objeto"]
                for d in ocr.rulers(g)
            }-set(creditos)
        ),

        "reguas_caixas_agregadas": agregadas,

        "reguas_caixas_sobrepostas_ambiguas": ambiguas,

        "hipoteses_contextuais": (
            ocr.distinct_records(
                hh,
                lambda x: (
                    x["id_candidato"],
                    x["hipotese"],
                    tuple(x["ancoras"])
                )
            )
        ),

        "transicoes": (
            ocr.distinct_records(
                tt,
                lambda x: tuple(x["ancoras"])
            )
        ),

        "decisoes_contextuais_v2": list(
            aceitas.values()
        ),

        "cota_cm": None,

        "linha_agua_detectada": False,

        "validacao": "NAO_VALIDADO"
    })

    ocr.visualize(
        job, resultado, im
    )

    visualizar_consolidado(
        job, im, record, resultado, ocr
    )

    return resultado


# ============================================================
# 11. VISUALIZACAO CONSOLIDADA
# ============================================================

def visualizar_consolidado(
    job, imagem, record, resultado, ocr
):

    import cv2
    import numpy as np

    pic = imagem.copy()

    cores = {
        0: (255, 120, 0),
        1: (0, 190, 0),
        2: (0, 170, 255)
    }

    espessura = max(
        1,
        round(max(pic.shape[:2])/800)
    )

    for d in record["deteccoes_finais"]:

        x, y, X, Y = map(
            int, d["box"]
        )

        cor = cores[d["classe_id"]]

        cv2.rectangle(
            pic, (x, y), (X, Y),
            cor, espessura
        )

    for c in resultado["candidatos"]:

        categoria = c["categoria"]

        if categoria not in (
            ocr.MET, ocr.CM, ocr.HIP
        ):
            continue

        if categoria == ocr.CM:
            cor = (255, 160, 0)
        elif categoria == ocr.MET:
            cor = (0, 220, 0)
        else:
            cor = (0, 180, 255)

        if c.get("metodo_decisao"):
            cor = (0, 210, 255)

        q = np.asarray(
            c["poligono_imagem"],
            dtype=np.int32
        )

        cv2.polylines(
            pic, [q], True,
            cor, espessura
        )

        # Identificadores metricos recebem
        # rotulos explicitos.
        # As marcas cm mantem caixas limpas.

        if categoria != ocr.CM:

            x, y = map(
                int, c["box_imagem"][:2]
            )

            cv2.putText(
                pic,
                str(c.get("texto") or "?"),
                (max(0, x), max(15, y-5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                cor,
                espessura,
                cv2.LINE_AA
            )

    pasta = (
        job/"visualizacoes"/"05_consolidado"
    )

    pasta.mkdir(
        parents=True,
        exist_ok=True
    )

    ocr.salvar_imagem(
        pasta/"entrada.png",
        pic
    )


# ============================================================
# 12. AUTOTESTES
# ============================================================

def autoteste():

    a = [10, 10, 100, 500]
    b = [20, 420, 99, 499]

    assert cobertura(b, a) > 0.99

    assert iou(a, b) < 0.30

    deteccoes = [
        {
            "classe_id": 1,
            "confianca": 0.80,
            "box": a,
            "vista": "BASE"
        },
        {
            "classe_id": 1,
            "confianca": 0.75,
            "box": [11, 10, 101, 500],
            "vista": "960"
        }
    ]

    consolidadas = consolidar_deteccoes(
        deteccoes,
        {0: 0.25, 1: 0.25, 2: 0.15}
    )

    assert len(consolidadas) == 1

    assert (
        consolidadas[0]["quantidade_vistas"]
        == 2
    )

    ajuste = ajuste_robusto(
        [98, 96, 94, 92, 90, 88],
        [10, 20, 30, 40, 50, 600]
    )

    assert ajuste is not None

    assert abs(ajuste[0]+5) < 0.01

    nos = [
        {
            "id": "P1",
            "valor": 94,
            "posicao": 10,
            "score": 5
        },
        {
            "id": "P2",
            "valor": 92,
            "posicao": 20,
            "score": 5
        },
        {
            "id": "P3",
            "valor": 90,
            "posicao": 30,
            "score": 1
        },
        {
            "id": "P3",
            "valor": 0,
            "posicao": 30,
            "score": 1.1
        },
        {
            "id": "P4",
            "valor": 88,
            "posicao": 40,
            "score": 5
        }
    ]

    caminho = melhor_caminho(
        nos, -5
    )

    assert [
        n["valor"] for n in caminho
    ] == [94, 92, 90, 88]

    print(
        "AUTOTESTES V2 OK: "
        "geometria, consolidacao, "
        "consenso robusto e programacao dinamica."
    )


# ============================================================
# 13. INSTALADOR DA V2
# ============================================================

def substituir(texto, antigo, novo):

    if antigo not in texto:

        raise RuntimeError(
            "Codigo original diferente do esperado: "
            + antigo[:100]
        )

    return texto.replace(
        antigo,
        novo,
        1
    )


def instalar():

    raiz = Path(__file__).resolve().parent

    origem = (
        raiz/"CotaVis_PI1_pipeline_operacional"
    )

    destino = (
        raiz/"CotaVis_PI1_pipeline_operacional_V2"
    )

    obrigatorios = [
        "pipeline.py",
        "worker.py",
        "api_exemplo.py",
        "nucleo/deteccao25.py",
        "nucleo/geometria26.py",
        "nucleo/ocr2742.py",
        "modelos/YOLO11n.pt",
        "modelos/YOLO11s.pt",
        "modelos/YOLO26n.pt"
    ]

    for nome in obrigatorios:

        if not (origem/nome).is_file():

            raise FileNotFoundError(
                origem/nome
            )

    if destino.exists():

        raise FileExistsError(
            f"A pasta V2 ja existe: {destino}. "
            "Nenhum arquivo existente foi alterado."
        )

    temporario = raiz/(
        destino.name+"_instalacao"
    )

    if temporario.exists():

        raise FileExistsError(
            temporario
        )

    print(
        "Criando copia independente do pipeline..."
    )

    try:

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

        shutil.copy2(
            Path(__file__),
            temporario/"nucleo"/"qualidade_v2.py"
        )

        # ----------------------------------------------------
        # Corrigir variaveis nao inicializadas no OCR
        # ----------------------------------------------------

        p = temporario/"nucleo"/"ocr2742.py"

        texto = p.read_text(
            encoding="utf-8-sig"
        )

        marcador = (
            "    # Uma uniao sem localizacao DET "
            "continua hipotese, nunca credito automatico."
        )

        texto = substituir(
            texto,
            marcador,
            "    ridmap = {d['id_objeto']: d "
            "for d in rulers(r)}\n"
            "    idx = {c['id_candidato']: c "
            "for c in cs}\n"
            + marcador
        )

        p.write_text(
            texto,
            encoding="utf-8"
        )

        # ----------------------------------------------------
        # Atualizar worker
        # ----------------------------------------------------

        p = temporario/"worker.py"

        texto = p.read_text(
            encoding="utf-8-sig"
        )

        texto = substituir(
            texto,

            "    detections, treatments, initial, "
            "final, raw=mod.detectar_imagem(models,im)",

            "    from nucleo.qualidade_v2 "
            "import detectar_avancado\n"
            "    detections, treatments, initial, "
            "final, raw=detectar_avancado(mod,models,im)"
        )

        inicio = texto.index(
            "def run_ocr("
        )

        fim = texto.index(
            "\ndef main():",
            inicio
        )

        texto = (
            texto[:inicio]
            + "def run_ocr(geo,ocr,engine,record,job):\n"
            + "    from nucleo.qualidade_v2 "
              "import reconhecer_avancado\n"
            + "    return reconhecer_avancado("
              "geo,ocr,engine,record,job)\n"
            + texto[fim:]
        )

        p.write_text(
            texto,
            encoding="utf-8"
        )

        # ----------------------------------------------------
        # Atualizar pipeline
        # ----------------------------------------------------

        p = temporario/"pipeline.py"

        texto = p.read_text(
            encoding="utf-8-sig"
        )

        texto = substituir(
            texto,
            "PI1-operacional-1.0",
            VERSAO
        )

        texto = substituir(
            texto,

            "def default_python(name):\n"
            "    return ROOT/name/"
            "('Scripts/python.exe' if os.name=='nt' "
            "else 'bin/python')",

            "def default_python(name):\n"
            "    executavel = "
            "'Scripts/python.exe' if os.name=='nt' "
            "else 'bin/python'\n"
            "    p = ROOT/name/executavel\n"
            "    if name == '.venv' and not p.is_file():\n"
            "        outro = ROOT.parent/name/executavel\n"
            "        if outro.is_file(): return outro\n"
            "    return p"
        )

        marcador = (
            "            # Imagem de deteccao separada "
            "para o app, sem misturar classes e OCR."
        )

        adicional = (
            "            result['decisoes_contextuais_v2']"
            "=r.get('decisoes_contextuais_v2',[])\n"

            "            result['comparacao_antes_contexto_v2']"
            "=r.get('comparacao_antes_contexto_v2',{})\n"

            "            result['arquivos']['consolidado']"
            "='visualizacoes/05_consolidado/entrada.png'\n"

            "            result['reguas_caixas_agregadas']"
            "=r.get('reguas_caixas_agregadas',[])\n"
        )

        texto = substituir(
            texto,
            marcador,
            adicional+marcador
        )

        texto = substituir(
            texto,
            "'associacao_status','alertas')}",
            "'associacao_status','alertas',"
            "'texto_ocr_original',"
            "'confianca_ocr_original',"
            "'metodo_decisao',"
            "'alternativas')}"
        )

        texto = texto.replace(
            "timeout=1800",
            "timeout=3600"
        )

        texto = texto.replace(
            "type=int,default=1800",
            "type=int,default=3600"
        )

        p.write_text(
            texto,
            encoding="utf-8"
        )

        # ----------------------------------------------------
        # Atualizar API sem alterar os endpoints existentes
        # ----------------------------------------------------

        p = temporario/"api_exemplo.py"

        texto = p.read_text(
            encoding="utf-8-sig"
        )

        texto = substituir(
            texto,
            "version='1.0'",
            "version='2.0'"
        )

        texto = substituir(
            texto,
            "'ocr':'visualizacoes/04_todos/entrada.png'}",
            "'ocr':'visualizacoes/04_todos/entrada.png',"
            "'consolidado':"
            "'visualizacoes/05_consolidado/entrada.png'}"
        )

        p.write_text(
            texto,
            encoding="utf-8"
        )

        # ----------------------------------------------------
        # Documentacao adicional
        # ----------------------------------------------------

        readme = temporario/"LEIA_V2.txt"

        readme.write_text(
            "COTAVIS OPERACIONAL V2.0\n"
            "Prioridade: qualidade de reconhecimento.\n\n"
            "Pesos treinados originais preservados.\n"
            "YOLO multiescala 640, 960 e 1280.\n"
            "TTA manual e busca em recortes.\n"
            "PaddleOCR experimental ampliado.\n"
            "Consenso robusto e programacao dinamica.\n"
            "Associacao global Hungarian.\n\n"
            "Todos os resultados sao experimentais.\n"
            "Nao calcula cota nem linha d'agua.\n"
            "A API continua utilizando os endpoints /v1.\n"
            "Novo tipo de imagem: consolidado.\n"
            "Executar apenas em rede privada confiavel.\n",
            encoding="utf-8"
        )

        # ----------------------------------------------------
        # Validar sintaxe de todos os arquivos
        # ----------------------------------------------------

        for p in temporario.rglob("*.py"):

            compile(
                p.read_text(encoding="utf-8-sig"),
                str(p),
                "exec"
            )

        # Autoteste usando o Python atual.
        # Nao carrega os pesos YOLO ou PaddleOCR.

        subprocess.run(
            [
                sys.executable,
                "-c",
                "from nucleo.qualidade_v2 "
                "import autoteste; autoteste()"
            ],
            cwd=temporario,
            check=True
        )

        temporario.rename(destino)

    except Exception:

        # A instalacao incompleta permanece
        # separada da versao original.

        print(
            "Instalacao interrompida. "
            "A versao original permanece intacta."
        )

        raise

    print()
    print("="*60)
    print("COTAVIS V2 INSTALADO")
    print("="*60)
    print(destino)
    print("Versao original preservada.")
    print("Sintaxe e autotestes internos aprovados.")
    print("Inferencia real integrada ainda a validar.")


if __name__ == "__main__":

    if "--autoteste" in sys.argv:

        autoteste()

    else:

        instalar()


from nucleo.qualidade_v21 import (
    consolidar_v21,
    tratar_contencao_v21,
    reconstruir_v21,
    finalizar_v21
)
consolidar_deteccoes = consolidar_v21
tratar_contencao = tratar_contencao_v21
