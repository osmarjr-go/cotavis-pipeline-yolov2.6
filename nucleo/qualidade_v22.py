# ============================================================
# COTAVIS PI-I - PIPELINE OPERACIONAL V2.2
# ============================================================
# Uniao geometrica com contencao
# Retificacao projetiva da faixa da escala
# Deteccao fisica dos tracos
# Analise de periodicidade
# PaddleOCR direcionado
# Reconstrucao por multiplas ancoras
# Reconhecimento metrico especializado
#
# Preserva V2.1, pesos, API e evidencias anteriores.
# Nao treina. Nao calcula cota. Nao detecta linha d'agua.
# ============================================================

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from collections import defaultdict
from itertools import combinations

import cv2
import numpy as np
from scipy.signal import find_peaks


VERSAO = "PI1-operacional-2.5"

CM = "MARCACAO_CENTIMETRICA_CANDIDATA"
MET = "IDENTIFICADOR_METRICO_CANDIDATO"

CONFIG = {
    "iou_numero": 0.65,
    "contencao_numero": 0.85,
    "centro_numero": 0.40,
    "angulo_maximo_grupo": 7.0,
    "sobreposicao_axial_grupo": 0.50,
    "ancoras_minimas": 3,
    "ocr_ancora": 0.92,
    "ocr_contexto": 0.75,
    "ocr_metrico": 0.90,
    "passo_minimo_pixels": 1.6,
    "regularidade_minima": 0.55,
    "max_marcadores_grupo": 300,
    "max_lacuna_ancoras_cm": 12,
    "batch_rec": 8,
    # V2.3: periodicidade espectral (reserva) e orcamento de OCR.
    "espectral_ativo": True,
    "espectral_janela": 150,
    "espectral_forca_minima": 4.0,
    "espectral_janelas_consistentes": 0.6,
    "espectral_tolerancia_periodo": 0.12,
    "max_recortes_rec_grupo": 150,
    # V2.4: propagacao aritmetica (+-2 cm por intervalo impresso).
    "aritmetica_ativa": True,
    "aritmetica_tolerancia": 0.50, "aritmetica_janela_ajuste": 12,
    "aritmetica_faltas_seguidas": 1,
    "aritmetica_max_passos": 160,
    "aritmetica_atravessar_lances": True, "aritmetica_max_lances": 3,
    "aritmetica_variacao_passo": 0.15
}


# ============================================================
# 01. FUNCOES AUXILIARES
# ============================================================

def area(b):
    return max(0, b[2]-b[0]) * max(0, b[3]-b[1])


def inter(a, b):
    return (
        max(0, min(a[2], b[2])-max(a[0], b[0]))
        * max(0, min(a[3], b[3])-max(a[1], b[1]))
    )


def cobertura(a, b):
    return inter(a, b) / max(area(a), 1e-9)


def iou(a, b):
    i = inter(a, b)
    return i / max(area(a)+area(b)-i, 1e-9)


def centro(b):
    return np.array([
        (b[0]+b[2])/2,
        (b[1]+b[3])/2
    ], dtype=float)


def uniao(boxes):
    return [
        float(min(b[0] for b in boxes)),
        float(min(b[1] for b in boxes)),
        float(max(b[2] for b in boxes)),
        float(max(b[3] for b in boxes))
    ]


def retangulo(b):
    x, y, X, Y = b
    return [
        [x, y], [X-1, y],
        [X-1, Y-1], [x, Y-1]
    ]


def projetar(pontos, matriz):
    p = np.asarray(pontos, dtype=np.float64)
    p = p.reshape(-1, 1, 2)

    q = cv2.perspectiveTransform(
        p, np.asarray(matriz, dtype=np.float64)
    ).reshape(-1, 2)

    if not np.isfinite(q).all():
        raise ValueError("Projecao invalida")

    return q.tolist()


def caixa_poligono(p, largura, altura):
    q = np.asarray(p, dtype=float)

    return [
        float(max(0, q[:, 0].min())),
        float(max(0, q[:, 1].min())),
        float(min(largura, q[:, 0].max()+1)),
        float(min(altura, q[:, 1].max()+1))
    ]


def clip(b, w, h):
    q = [
        max(0, math.floor(b[0])),
        max(0, math.floor(b[1])),
        min(w, math.ceil(b[2])),
        min(h, math.ceil(b[3]))
    ]

    if area(q) <= 0:
        raise ValueError("Recorte vazio")

    return q


def ler_imagem(path):
    im = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if im is None:
        raise ValueError(f"Imagem ilegivel: {path}")

    return im


def salvar_imagem(path, im):
    path = Path(path)

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    ok, dados = cv2.imencode(".png", im)

    if not ok:
        raise RuntimeError("Falha ao salvar imagem")

    dados.tofile(str(path))


def json_default(obj):

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, np.generic):
        return obj.item()

    raise TypeError(type(obj).__name__)


def salvar_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=json_default
        ),
        encoding="utf-8"
    )

    tmp.replace(path)


def numerico(t):
    t = str(t).strip()

    return t if re.fullmatch(
        r"[0-9]{1,6}", t
    ) else None


def valor_cm(t):
    t = numerico(t)

    if t is None or len(t) != 2:
        return None

    n = int(t)

    return n if n <= 98 and n % 2 == 0 else None


# ============================================================
# 02. CONSOLIDACAO DOS IDENTIFICADORES METRICOS
# ============================================================

def numeros_compativeis(a, b):

    if a["classe_id"] != 2 or b["classe_id"] != 2:
        return False

    A, B = a["box"], b["box"]

    if area(A) <= 0 or area(B) <= 0:
        return False

    sa = a.get("id_suporte")
    sb = b.get("id_suporte")

    if sa and sb and sa != sb:
        return False

    if iou(A, B) >= CONFIG["iou_numero"]:
        return True

    # Contencao adicional exige mesmo suporte conhecido.
    if not sa or sa != sb:
        return False

    ios = inter(A, B) / min(area(A), area(B))

    if ios < CONFIG["contencao_numero"]:
        return False

    d = np.abs(centro(A)-centro(B))

    w = max(A[2]-A[0], B[2]-B[0])
    h = max(A[3]-A[1], B[3]-B[1])

    return (
        d[0] <= CONFIG["centro_numero"] * w
        and d[1] <= CONFIG["centro_numero"] * h
    )


def consolidar_numeros(deteccoes):

    outras = [
        copy.deepcopy(d)
        for d in deteccoes
        if d["classe_id"] != 2
    ]

    numeros = sorted(
        [
            copy.deepcopy(d)
            for d in deteccoes
            if d["classe_id"] == 2
        ],
        key=lambda d: d["confianca"],
        reverse=True
    )

    grupos = []

    for d in numeros:

        grupo = next(
            (
                g for g in grupos
                if all(
                    numeros_compativeis(d, x)
                    for x in g
                )
            ),
            None
        )

        if grupo is None:
            grupos.append([d])
        else:
            grupo.append(d)

    auditoria = []

    for g in grupos:

        melhor = copy.deepcopy(g[0])

        melhor["box"] = uniao(
            [d["box"] for d in g]
        )

        ids = [
            d["id_objeto"] for d in g
        ]

        melhor["ids_anteriores_v22"] = ids

        melhor["metodo_consolidacao_v22"] = (
            "UNIAO_IOU_CONTENCAO_CENTROS"
        )

        reguas = {
            d.get("id_regua")
            for d in g
            if d.get("id_regua")
        }

        if len(reguas) > 1:
            melhor["id_regua"] = None
            melhor["status_associacao"] = (
                "AMBIGUA_APOS_UNIAO"
            )

        if len(g) > 1:

            auditoria.append({
                "id_final": melhor["id_objeto"],
                "ids_anteriores": ids,
                "box_final": melhor["box"],
                "caixas_originais": [
                    d["box"] for d in g
                ],
                "deteccoes_originais": g
            })

            ev = []

            for d in g:
                ev.extend(
                    d.get(
                        "evidencias_multiescala", []
                    )
                )

            melhor["evidencias_multiescala"] = ev

        outras.append(melhor)

    return outras, auditoria


# ============================================================
# 03. AGRUPAMENTO DAS REGIOES FISICAS DA ESCALA
# ============================================================

def angulo_dist(a, b):
    return abs((a-b+90) % 180 - 90)


def projetar_box(b, vetor):

    p = np.asarray(retangulo(b), float)

    z = p @ vetor

    return float(z.min()), float(z.max())


def regioes_compativeis(a, b, eixos):

    suporte = a.get("id_suporte")

    if not suporte or suporte != b.get("id_suporte"):
        return False

    ea = eixos.get(a["id_objeto"], {})
    eb = eixos.get(b["id_objeto"], {})

    if (
        ea.get("status") != "EIXO_CANDIDATO"
        or eb.get("status") != "EIXO_CANDIDATO"
    ):
        return False

    aa = ea.get("angulo")
    ab = eb.get("angulo")

    if aa is None or ab is None:
        return False

    if angulo_dist(aa, ab) > CONFIG[
        "angulo_maximo_grupo"
    ]:
        return False

    t = math.radians(aa)

    u = np.array([math.cos(t), math.sin(t)])
    v = np.array([-u[1], u[0]])

    p = projetar_box(a["box"], u)
    q = projetar_box(b["box"], u)

    comum = max(
        0, min(p[1], q[1])-max(p[0], q[0])
    )

    overlap = comum / max(
        min(p[1]-p[0], q[1]-q[0]), 1e-9
    )

    wa = projetar_box(a["box"], v)
    wb = projetar_box(b["box"], v)

    largura = min(
        wa[1]-wa[0], wb[1]-wb[0]
    )

    distancia = abs(float(
        (centro(a["box"])-centro(b["box"])) @ v
    ))

    return (
        overlap >= CONFIG["sobreposicao_axial_grupo"]
        and distancia <= max(3, .35*largura)
    )


def agrupar_regioes(deteccoes, eixos):

    reguas = sorted(
        [
            d for d in deteccoes
            if d["classe_id"] == 1
        ],
        key=lambda d: area(d["box"]),
        reverse=True
    )

    grupos = []

    for d in reguas:

        grupo = next(
            (
                g for g in grupos
                if all(
                    regioes_compativeis(d, x, eixos)
                    for x in g
                )
            ),
            None
        )

        if grupo is None:
            grupos.append([d])
        else:
            grupo.append(d)

    saida = []

    for i, g in enumerate(grupos, 1):

        eixo = eixos.get(g[0]["id_objeto"], {})

        saida.append({
            "id_grupo": f"G{i:03d}",
            "ids_reguas": [
                d["id_objeto"] for d in g
            ],
            "id_suporte": g[0].get("id_suporte"),
            "box": uniao([d["box"] for d in g]),
            "angulo": eixo.get("angulo")
                if eixo.get("status") == "EIXO_CANDIDATO"
                else None,
            "status": (
                "REGIAO_DE_PESQUISA_NAO_SEGMENTO_METRICO"
            )
        })

    return saida


# ============================================================
# 04. OPERACOES GEOMETRICAS
# ============================================================

def intervalos(mask):

    a = np.asarray(mask, dtype=np.int8)

    d = np.diff(
        np.r_[0, a, 0]
    )

    return list(zip(
        np.flatnonzero(d == 1),
        np.flatnonzero(d == -1)
    ))


def alinhar_recorte(im, b, angulo):

    h, w = im.shape[:2]

    margem = max(
        3, round(.15*(b[2]-b[0]))
    )

    x, y, X, Y = clip(
        [
            b[0]-margem, b[1],
            b[2]+margem, b[3]
        ],
        w, h
    )

    crop = im[y:Y, x:X]

    H, W = crop.shape[:2]

    A = cv2.getRotationMatrix2D(
        ((W-1)/2, (H-1)/2),
        float(angulo)-90.0,
        1.0
    )

    cantos = np.array([
        [0, 0], [W-1, 0],
        [W-1, H-1], [0, H-1]
    ], dtype=float)

    q = cantos @ A[:, :2].T + A[:, 2]

    lo = np.floor(q.min(axis=0))
    hi = np.ceil(q.max(axis=0))

    A[:, 2] -= lo

    tamanho = tuple(
        (hi-lo+1).astype(int)
    )

    rec = cv2.warpAffine(
        crop,
        A,
        tamanho,
        flags=cv2.INTER_LINEAR
    )

    validos = cv2.warpAffine(
        np.ones((H, W), np.uint8),
        A,
        tamanho,
        flags=cv2.INTER_NEAREST
    )

    T = np.array([
        [1, 0, -x],
        [0, 1, -y],
        [0, 0, 1]
    ], float)

    M = np.vstack([
        A, [0, 0, 1]
    ]) @ T

    return rec, validos, M


# ============================================================
# 05. LOCALIZAR FAIXA CLARA DA REGUA
# ============================================================

def ajustar_bordas(im, validos):

    H, W = im.shape[:2]

    if W < 8 or H < 30:
        return None

    cinza = cv2.cvtColor(
        im, cv2.COLOR_BGR2GRAY
    )

    hsv = cv2.cvtColor(
        im, cv2.COLOR_BGR2HSV
    )

    pixels = cinza[validos > 0]

    if len(pixels) == 0:
        return None

    limite = max(
        105.0,
        float(np.percentile(pixels, 55))*.80
    )

    mask = (
        (cinza >= limite)
        & (hsv[:, :, 1] <= 120)
        & (validos > 0)
    ).astype(np.uint8)

    k = max(3, min(7, round(W*.05)))

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((3, k), np.uint8)
    )

    mask[validos == 0] = 0

    amostras = []

    salto = max(1, H//180)

    for y in range(0, H, salto):

        for x, X in intervalos(mask[y]):

            largura = X-x

            if not (
                max(4, .06*W)
                <= largura
                <= .85*W
            ):
                continue

            if (
                x < 1 or X >= W
                or not validos[y, x-1]
                or not validos[y, X]
            ):
                continue

            amostras.append([
                float(y),
                float(x),
                float(X-1)
            ])

    if len(amostras) < 12:
        return None

    arr = np.asarray(amostras, float)

    ys = arr[:, 0]
    left = arr[:, 1]
    right = arr[:, 2]

    mid = (left+right)/2
    widths = right-left+1

    rng = np.random.default_rng(22)

    melhor = None
    maior_score = -1.0

    # Consenso robusto sobre as bordas da faixa.
    # Rejeita amostras de fundo e bordas artificiais.

    for _ in range(600):

        i, j = rng.integers(
            0, len(arr), size=2
        )

        dy = ys[j]-ys[i]

        if abs(dy) < .40*H:
            continue

        sl = (left[j]-left[i])/dy
        sr = (right[j]-right[i])/dy

        L = left[i]+sl*(ys-ys[i])
        R = right[i]+sr*(ys-ys[i])

        largura = R-L+1

        if np.any(largura <= 0):
            continue

        tol = np.maximum(
            2.0, .24*largura
        )

        good = (
            (np.abs(mid-(L+R)/2) <= tol)
            & (
                np.abs(widths-largura)
                <= np.maximum(3, .40*largura)
            )
        )

        indices = np.flatnonzero(good)

        if len(indices) < 12:
            continue

        unicos = {}

        for z in indices:

            erro = (
                abs(left[z]-L[z])
                + abs(right[z]-R[z])
            )

            y = ys[z]

            if y not in unicos or erro < unicos[y][0]:
                unicos[y] = (erro, z)

        ids = np.array(
            [v[1] for v in unicos.values()],
            dtype=int
        )

        alcance = float(
            np.ptp(ys[ids])
        )

        score = (
            len(ids)
            * alcance / max(H, 1)
        )

        if score > maior_score:
            maior_score = score
            melhor = ids

    if melhor is None:
        return None

    y = ys[melhor]

    cobertura_vertical = (
        np.ptp(y) / max(H-1, 1)
    )

    cobertura_amostras = (
        len(melhor) / max(1, math.ceil(H/salto))
    )

    if (
        cobertura_vertical < .55
        or cobertura_amostras < .45
    ):
        return None

    lfit = np.polyfit(y, left[melhor], 1)
    rfit = np.polyfit(y, right[melhor], 1)

    y0, y1 = float(y.min()), float(y.max())

    L0 = float(np.polyval(lfit, y0))
    L1 = float(np.polyval(lfit, y1))

    R0 = float(np.polyval(rfit, y0))
    R1 = float(np.polyval(rfit, y1))

    if min(R0-L0, R1-L1) < 6:
        return None

    if (
        min(L0, L1) < 0
        or max(R0, R1) >= W
    ):
        return None

    largura = max(
        8, round(((R0-L0)+(R1-L1))/2)
    )

    altura = max(
        30, round(y1-y0+1)
    )

    return {
        "quad": [
            [L0, y0], [R0, y0],
            [R1, y1], [L1, y1]
        ],
        "largura": largura,
        "altura": altura,
        "cobertura": float(cobertura_vertical),
        "amostras": len(melhor)
    }


# ============================================================
# 06. RETIFICACAO PROJETIVA
# ============================================================

def retificar(im, grupo):

    angulo = grupo.get("angulo")

    if angulo is None:
        return None

    rec, validos, M = alinhar_recorte(
        im, grupo["box"], angulo
    )

    ajuste = ajustar_bordas(rec, validos)

    if ajuste is None:
        return None

    W = ajuste["largura"]
    H = ajuste["altura"]

    origem = np.float32(ajuste["quad"])

    destino = np.float32([
        [0, 0], [W-1, 0],
        [W-1, H-1], [0, H-1]
    ])

    homografia = cv2.getPerspectiveTransform(
        origem, destino
    ) @ M

    if abs(np.linalg.det(homografia)) < 1e-12:
        return None

    inversa = np.linalg.inv(homografia)

    painel = cv2.warpPerspective(
        im,
        homografia,
        (W, H),
        flags=cv2.INTER_LINEAR
    )

    return {
        "imagem": painel,
        "imagem_para_painel": homografia,
        "painel_para_imagem": inversa,
        "poligono": projetar(
            destino.tolist(), inversa
        ),
        "ajuste": ajuste
    }


# ============================================================
# 07. ANALISE DO ESPACAMENTO DOS TRACOS
# ============================================================

def estimar_periodicidade(ys):

    ys = np.asarray(ys, float)

    if len(ys) < 7:
        return None

    gaps = np.diff(ys)

    gaps = gaps[gaps > 0]

    if len(gaps) < 6:
        return None

    melhor = None

    # Considera lacunas de um a tres intervalos.
    candidatos = []

    for g in gaps:

        for k in (1, 2, 3):

            p = g/k

            if p >= CONFIG["passo_minimo_pixels"]:
                candidatos.append(p)

    for passo in candidatos:

        razao = gaps/passo

        m = np.round(razao)

        bons = (
            (m >= 1)
            & (m <= 3)
            & (np.abs(razao-m) <= .23)
        )

        reg = float(np.mean(bons))

        diretos = float(np.mean(
            bons & (m == 1)
        ))

        if diretos < .30:
            continue

        score = reg + .25*diretos

        if melhor is None or score > melhor["score"]:

            melhor = {
                "passo": float(passo),
                "regularidade": reg,
                "diretos": diretos,
                "score": score
            }

    if (
        melhor is None
        or melhor["regularidade"]
        < CONFIG["regularidade_minima"]
    ):
        return None

    return melhor


def estimar_periodicidade_espectral(intensidade):
    """Reserva V2.3 quando o espacamento entre picos e irregular.

    Em reguas com marcas de 1 cm, 2 cm e 10 cm, ou com amostragem
    grosseira, as distancias entre picos misturam 4, 6 e 8 pixels e o
    criterio por lacunas falha. Aqui procura-se o periodo dominante do
    perfil de tinta por janelas deslizantes e exige-se que ele seja
    coerente em boa parte da regua.
    """

    if not CONFIG["espectral_ativo"]:
        return None

    s = np.asarray(intensidade, float)

    n = len(s)

    janela = int(min(CONFIG["espectral_janela"], n))

    if janela < 60:
        return None

    passo_janela = max(1, janela//2)

    pmin = max(2.5, CONFIG["passo_minimo_pixels"])

    pmax = 40.0

    janelas = []

    for a in range(0, n-janela+1, passo_janela):

        w = s[a:a+janela]-s[a:a+janela].mean()

        F = np.abs(np.fft.rfft(
            w*np.hanning(janela), n=4096
        ))

        fr = np.fft.rfftfreq(4096)

        faixa = (fr > 1/pmax) & (fr < 1/pmin)

        if not faixa.any() or F[faixa].mean() <= 0:
            continue

        i = int(np.argmax(F*faixa))

        janelas.append((
            1/fr[i],
            float(F[i]/F[faixa].mean())
        ))

    if not janelas:
        return None

    total = len(range(0, n-janela+1, passo_janela))

    fortes = [
        p for p, f in janelas
        if f >= CONFIG["espectral_forca_minima"]
    ]

    if len(fortes) < 2:
        return None

    mediana = float(np.median(fortes))

    coerentes = [
        p for p in fortes
        if abs(p-mediana)
        <= CONFIG["espectral_tolerancia_periodo"]*mediana
    ]

    consist = len(coerentes)/total

    if consist < CONFIG["espectral_janelas_consistentes"]:
        return None

    passo = float(np.median(coerentes))

    return {
        "passo": passo,
        "regularidade": float(consist),
        "diretos": float(len(fortes)/total),
        "score": float(consist+.25*len(fortes)/total),
        "metodo": "ESPECTRAL_V23"
    }


def afinar_picos(picos, intensidade, passo):
    """Mantem os picos mais fortes separados por >= 0,6 passo."""

    dmin = .6*passo

    ordem = sorted(
        picos, key=lambda y: -intensidade[y]
    )

    ficam = []

    for y in ordem:

        if all(abs(y-z) >= dmin for z in ficam):
            ficam.append(int(y))

    return sorted(ficam)


# ============================================================
# 08. DETECCAO INDEPENDENTE DOS TRACOS FISICOS
# ============================================================

def detectar_tracos(painel):

    H, W = painel.shape[:2]

    if W < 8 or H < 30:
        return None

    g = cv2.cvtColor(
        painel, cv2.COLOR_BGR2GRAY
    ).astype(float)

    b, verde, r = [
        a.astype(float)
        for a in cv2.split(painel)
    ]

    fundo = np.maximum(
        np.percentile(g, 70, axis=1),
        np.percentile(g, 65)
    )

    escuro = g < fundo[:, None]-22

    vermelho = (
        (r-verde > 20)
        & (r-b > 20)
    )

    tinta = (
        escuro | vermelho
    ).astype(np.uint8)

    opcoes = []

    lados = [
        ("ESQUERDA", round(.04*W), round(.62*W)),
        ("DIREITA", round(.38*W), round(.96*W))
    ]

    for lado, x, X in lados:

        faixa = tinta[:, x:X]

        if faixa.shape[1] < 3:
            continue

        k = max(
            2, min(
                faixa.shape[1],
                round(.20*W)
            )
        )

        linhas = cv2.morphologyEx(
            faixa,
            cv2.MORPH_OPEN,
            np.ones((1, k), np.uint8)
        )

        intensidade = linhas.mean(axis=1)

        picos, props = find_peaks(
            intensidade,
            height=.18,
            prominence=.08,
            distance=2 if W >= 12 else 1
        )

        if len(picos) > CONFIG[
            "max_marcadores_grupo"
        ]:
            continue

        periodo = estimar_periodicidade(picos)

        if periodo is None:

            periodo = estimar_periodicidade_espectral(
                intensidade
            )

            if periodo is None:
                continue

            picos = np.asarray(afinar_picos(
                list(picos), intensidade,
                periodo["passo"]
            ), int)

            if len(picos) < 3:
                continue

        tracos = []

        for y in picos:

            ints = intervalos(linhas[y])

            if not ints:
                continue

            a, z = max(
                ints,
                key=lambda t: t[1]-t[0]
            )

            tracos.append({
                "y": int(y),
                "x1": int(x+a),
                "x2": int(x+z-1),
                "forca": float(intensidade[y])
            })

        opcoes.append({
            "lado": lado,
            "tracos": tracos,
            **periodo
        })

    if not opcoes:
        return None

    opcoes.sort(
        key=lambda d: (
            d["score"]*math.sqrt(len(d["tracos"])),
            len(d["tracos"])
        ),
        reverse=True
    )

    return opcoes[0]


# ============================================================
# 09. PREPARACAO PARA OCR DIRECIONADO
# ============================================================

def preparar_ocr(im, variante):

    if im.size == 0:
        return None

    h, w = im.shape[:2]

    escala = min(
        8.0,
        max(1.0, 64/min(h, w)),
        512/max(h, w)
    )

    q = cv2.resize(
        im,
        (
            max(2, round(w*escala)),
            max(2, round(h*escala))
        ),
        interpolation=cv2.INTER_CUBIC
    )

    g = cv2.cvtColor(
        q, cv2.COLOR_BGR2GRAY
    )

    if variante == "clahe":

        g = cv2.createCLAHE(
            2.0, (4, 4)
        ).apply(g)

        q = cv2.cvtColor(
            g, cv2.COLOR_GRAY2BGR
        )

    elif variante == "otsu":

        _, g = cv2.threshold(
            g, 0, 255,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )

        q = cv2.cvtColor(
            g, cv2.COLOR_GRAY2BGR
        )

    elif variante == "vermelho":

        hsv = cv2.cvtColor(
            q, cv2.COLOR_BGR2HSV
        )

        mask = (
            cv2.inRange(
                hsv, (0, 45, 40), (12, 255, 255)
            )
            | cv2.inRange(
                hsv, (165, 45, 40), (179, 255, 255)
            )
        )

        proporcao = np.count_nonzero(mask)/mask.size

        if not .015 <= proporcao <= .65:
            return None

        ys, xs = np.where(mask > 0)

        mask = mask[
            ys.min():ys.max()+1,
            xs.min():xs.max()+1
        ]

        q = cv2.cvtColor(
            255-mask, cv2.COLOR_GRAY2BGR
        )

    elif variante == "componente":

        _, mask = cv2.threshold(
            g, 0, 255,
            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )

        n, labels, stats, centers = (
            cv2.connectedComponentsWithStats(
                mask, connectivity=8
            )
        )

        H, W = mask.shape

        caixas = []

        for j in range(1, n):

            x, y, w, h, a = stats[j]

            if (
                a < max(4, .005*H*W)
                or a > .60*H*W
                or h < .18*H
            ):
                continue

            if (
                x == 0 or y == 0
                or x+w >= W or y+h >= H
            ):
                continue

            if abs(centers[j][0]-W/2) > .40*W:
                continue

            caixas.append([
                int(x), int(y),
                int(x+w), int(y+h)
            ])

        if not caixas:
            return None

        x, y, X, Y = map(
            int, uniao(caixas)
        )

        q = cv2.cvtColor(
            255-mask[y:Y, x:X],
            cv2.COLOR_GRAY2BGR
        )

    # Margens claras para o reconhecedor de texto.

    h, w = q.shape[:2]

    margem = max(
        4, round(.12*max(h, w))
    )

    lado = max(
        margem, (h-w)//2+margem
    )

    return cv2.copyMakeBorder(
        q,
        margem, margem,
        lado, lado,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255)
    )


def reconhecer_lotes(engine, tarefas, erros):

    saida = defaultdict(list)

    cache = {}

    for inicio in range(
        0, len(tarefas), CONFIG["batch_rec"]
    ):

        lote = tarefas[
            inicio:inicio+CONFIG["batch_rec"]
        ]

        faltantes = {}

        for meta, im in lote:

            digest = hashlib.sha256(
                str(im.shape).encode()
                + im.tobytes()
            ).hexdigest()

            meta["hash_recorte"] = digest

            if digest not in cache:
                faltantes[digest] = im

        try:

            if faltantes:

                leituras = engine.recognize(
                    list(faltantes.values())
                )

                if len(leituras) != len(faltantes):
                    raise RuntimeError(
                        "Quantidade de leituras incorreta"
                    )

                cache.update(
                    zip(faltantes, leituras)
                )

            for meta, im in lote:

                t, s = cache[
                    meta["hash_recorte"]
                ]

                registro = {
                    **meta,
                    "texto_bruto": str(t),
                    "texto_numerico": numerico(t),
                    "confianca": float(s)
                }

                saida[meta["id"]].append(registro)

        except Exception as exc:

            erros.append({
                "etapa": "REC_DIRECIONADO_V22",
                "roi": str(inicio),
                "erro": str(exc)
            })

    return dict(saida)


# ============================================================
# 10. RECORTES DIRECIONADOS PELA POSICAO DOS TRACOS
# ============================================================

def criar_marcadores(im, grupo, geo, det):

    painel = geo["imagem"]
    H, W = painel.shape[:2]

    ih, iw = im.shape[:2]

    passo = det["passo"]

    saida = []
    tarefas = []

    for i, traco in enumerate(det["tracos"], 1):

        y = traco["y"]

        mid = f'{grupo["id_grupo"]}_T{i:03d}'

        pol = projetar(
            [
                [traco["x1"], y],
                [traco["x2"], y]
            ],
            geo["painel_para_imagem"]
        )

        if det["lado"] == "ESQUERDA":
            x, X = round(.46*W), W
        else:
            x, X = 0, round(.54*W)

        meia_altura = max(
            2, round(.72*passo)
        )

        b = clip(
            [x, y-meia_altura, X, y+meia_altura+1],
            W, H
        )

        q = projetar(
            retangulo(b),
            geo["painel_para_imagem"]
        )

        m = {
            "id_marcador": mid,
            "id_grupo": grupo["id_grupo"],
            "posicao_painel": int(y),
            "linha_traco_imagem": pol,
            "forca_traco": traco["forca"],
            "box_imagem": caixa_poligono(q, iw, ih),
            "poligono_imagem": q,
            "precisao_espacial": (
                "ROI_TEXTO_VINCULADA_A_TRACO_FISICO"
            ),
            "texto": None,
            "valor_cm": None,
            "hipotese": None,
            "status": "TRACO_SEM_VALOR",
            "leituras": []
        }

        saida.append(m)

        # Alturas diferentes para distinguir
        # tracos de 1 cm e numeros de 2 em 2 cm.

        for fator in (.65, .95):

            hh = max(
                2, round(passo*fator)
            )

            a, z, A, Z = clip(
                [x, y-hh, X, y+hh+1],
                W, H
            )

            crop = painel[z:Z, a:A]

            for variante in ("original", "clahe"):

                q = preparar_ocr(crop, variante)

                if q is None:
                    continue

                for ang in (0, 180):

                    rot = (
                        q if ang == 0
                        else cv2.rotate(q, cv2.ROTATE_180)
                    )

                    tarefas.append((
                        {
                            "id": mid,
                            "origem": "REC_TRACO_V22",
                            "variante": (
                                f"{variante}_{fator}"
                            ),
                            "orientacao": ang
                        },
                        rot
                    ))

    limite = int(CONFIG["max_recortes_rec_grupo"])

    grupo["orcamento_ocr_v23"] = {
        "solicitados": len(tarefas),
        "limite": limite,
        "truncado": len(tarefas) > limite
    }

    if len(tarefas) > limite:

        def prioridade(t):

            meta = t[0]

            return (
                (meta["orientacao"] != 0)
                + (not meta["variante"].startswith("original"))
                + (not meta["variante"].endswith("0.95"))
            )

        tarefas = sorted(
            tarefas, key=prioridade
        )[:limite]

    return saida, tarefas


# ============================================================
# 11. APROVEITAR AS EVIDENCIAS OCR ANTERIORES
# ============================================================

def incorporar_ocr_anterior(
    marcadores, geo, det, resultado
):

    if not marcadores:
        return

    W = geo["imagem"].shape[1]

    passo = det["passo"]

    idx = {
        l["id_leitura"]: l
        for l in resultado.get("leituras", [])
    }

    for c in resultado.get("candidatos", []):

        if c.get("ids_numeros_yolo"):
            continue

        if c.get("precisao_espacial") == "ROI_INTEIRA":
            continue

        if c.get("roi_multiplos_textos"):
            continue

        b = c["box_imagem"]

        q = np.array(projetar(
            retangulo(b),
            geo["imagem_para_painel"]
        ))

        x, y = q.mean(axis=0)

        altura = float(np.ptp(q[:, 1]))

        if altura > 2.6*passo:
            continue

        if det["lado"] == "ESQUERDA":

            if not .42*W <= x <= 1.10*W:
                continue

        else:

            if not -.10*W <= x <= .58*W:
                continue

        m = min(
            marcadores,
            key=lambda a: abs(a["posicao_painel"]-y)
        )

        if abs(m["posicao_painel"]-y) > .45*passo:
            continue

        for lid in c.get("ids_leituras", []):

            l = idx.get(lid)

            if not l:
                continue

            if l.get("orientacao") not in (0, 180):
                continue

            if valor_cm(l.get("texto_numerico")) is None:
                continue

            m["leituras"].append({
                "id": m["id_marcador"],
                "origem": "OCR_ANTERIOR",
                "id_leitura_anterior": lid,
                "id_candidato_anterior": c["id_candidato"],
                "texto_bruto": l.get("texto_bruto"),
                "texto_numerico": l["texto_numerico"],
                "confianca": float(l["confianca"]),
                "orientacao": l["orientacao"],
                "hash_recorte": l.get(
                    "hash_recorte", lid
                )
            })


# ============================================================
# 12. EVIDENCIAS POR VALOR E ORIENTACAO
# ============================================================

def alternativas(m, orientacao):

    grupos = defaultdict(dict)

    for l in m.get("leituras", []):

        if l.get("orientacao") != orientacao:
            continue

        valor = valor_cm(
            l.get("texto_numerico")
        )

        if valor is None:
            continue

        digest = l["hash_recorte"]

        s = float(l["confianca"])

        grupos[valor][digest] = max(
            s, grupos[valor].get(digest, 0)
        )

    saida = []

    for n, g in grupos.items():

        s = max(g.values())

        fortes = sum(
            v >= .85 for v in g.values()
        )

        saida.append({
            "valor": n,
            "confianca": float(s),
            "variantes_fortes": fortes,
            "ancora": (
                s >= CONFIG["ocr_ancora"]
                or (s >= .90 and fortes >= 2)
            )
        })

    return sorted(
        saida,
        key=lambda a: (
            a["ancora"],
            a["variantes_fortes"],
            a["confianca"]
        ),
        reverse=True
    )


# ============================================================
# 13. PROGRAMACAO DINAMICA E MULTIPLAS ANCORAS
# ============================================================

def caminho_ancoras(
    marcadores, orientacao, sentido, passo
):

    nos = []

    for m in marcadores:

        opcoes = [
            a for a in alternativas(m, orientacao)
            if a["ancora"]
        ][:2]

        for a in opcoes:

            nos.append({
                **a,
                "id": m["id_marcador"],
                "y": m["posicao_painel"]
            })

    nos.sort(key=lambda n: n["y"])

    if len(nos) < CONFIG["ancoras_minimas"]:
        return None

    dp = [
        (1, 1.0+.15*n["confianca"])
        for n in nos
    ]

    anterior = [-1]*len(nos)

    for j, b in enumerate(nos):

        for i in range(j):

            a = nos[i]

            if a["id"] == b["id"]:
                continue

            dv = (
                b["valor"]-a["valor"]
            )*sentido

            if not 2 <= dv <= CONFIG[
                "max_lacuna_ancoras_cm"
            ]:
                continue

            dy = b["y"]-a["y"]

            if dy <= 0:
                continue

            local = dy/(dv/2)

            if not .65*passo <= local <= 1.40*passo:
                continue

            erro = abs(local/passo-1)

            score = (
                dp[i][0]+1,
                dp[i][1]
                + 1.0
                + .15*b["confianca"]
                - .25*erro
                - .04*(dv/2-1)
            )

            if score > dp[j]:

                dp[j] = score
                anterior[j] = i

    j = max(
        range(len(nos)),
        key=dp.__getitem__
    )

    qualidade = dp[j]

    caminho = []

    while j >= 0:

        caminho.append(nos[j])
        j = anterior[j]

    caminho.reverse()

    if len(caminho) < CONFIG["ancoras_minimas"]:
        return None

    return {
        "orientacao": orientacao,
        "sentido": sentido,
        "passo_impresso": float(passo),
        "ancoras": caminho,
        "score": qualidade[1]
    }


def escolher_caminho(marcadores, passo_fisico):

    opcoes = []

    # Uma marcacao impressa a cada traco
    # ou uma marcacao a cada dois tracos.

    for multiplicador in (1, 2):

        for ang in (0, 180):

            for sentido in (-1, 1):

                c = caminho_ancoras(
                    marcadores,
                    ang,
                    sentido,
                    passo_fisico*multiplicador
                )

                if c:
                    opcoes.append(c)

    if not opcoes:
        return None

    opcoes.sort(
        key=lambda c: (
            len(c["ancoras"]), c["score"]
        ),
        reverse=True
    )

    melhor = opcoes[0]

    principal = {
        a["id"]: a["valor"]
        for a in melhor["ancoras"]
    }

    # Nao forcar uma orientacao quando houver
    # outra sequencia quase equivalente e conflitante.

    for c in opcoes[1:]:

        if len(c["ancoras"]) < len(principal)-1:
            continue

        outra = {
            a["id"]: a["valor"]
            for a in c["ancoras"]
        }

        comuns = set(principal) & set(outra)

        if len(comuns) >= 2 and any(
            principal[i] != outra[i]
            for i in comuns
        ):
            return None

    return melhor


# ============================================================
# 14. CONTAGEM BIDIRECIONAL DOS NUMEROS
# ============================================================

def reconstruir(marcadores, passo_fisico, grupo):

    disponiveis = marcadores[:]

    sequencias = []

    while len(disponiveis) >= CONFIG["ancoras_minimas"]:

        modelo = escolher_caminho(
            disponiveis, passo_fisico
        )

        if modelo is None:
            break

        ancoras = modelo["ancoras"]
        orientacao = modelo["orientacao"]
        sentido = modelo["sentido"]
        passo = modelo["passo_impresso"]

        sid = (
            f'{grupo["id_grupo"]}'
            f'_SEQ{len(sequencias)+1:02d}'
        )

        idx = {
            m["id_marcador"]: m
            for m in disponiveis
        }

        usados = set()
        lacunas = []

        def atribuir(m, valor, status, conf, refs):

            m["texto"] = f"{valor:02d}"
            m["valor_cm"] = int(valor)
            m["status"] = status
            m["confianca_ocr"] = float(conf)
            m["ancoras"] = list(refs)
            m["id_sequencia"] = sid
            m["orientacao_ocr"] = orientacao

            usados.add(m["id_marcador"])

        for a in ancoras:

            m = idx[a["id"]]

            atribuir(
                m,
                a["valor"],
                "ANCORA_OCR_CANDIDATA",
                a["confianca"],
                [a["id"]]
            )

        def procurar(
            valor, posicao, local, refs,
            permitir_hipotese
        ):

            if not 0 <= valor <= 98:
                return

            opcoes = [
                m for m in disponiveis
                if m["id_marcador"] not in usados
                and abs(m["posicao_painel"]-posicao)
                <= max(1.0, .33*local)
            ]

            if not opcoes:

                if permitir_hipotese:
                    lacunas.append({
                        "valor_esperado": valor,
                        "status": "SEM_TRACO_LOCALIZADO"
                    })

                return

            m = min(
                opcoes,
                key=lambda a: abs(
                    a["posicao_painel"]-posicao
                )
            )

            ev = alternativas(m, orientacao)

            correspondente = next(
                (
                    a for a in ev
                    if a["valor"] == valor
                ),
                None
            )

            conflito = any(
                a["valor"] != valor
                and a["ancora"]
                for a in ev
            )

            if (
                correspondente
                and correspondente["confianca"]
                >= CONFIG["ocr_contexto"]
                and not conflito
            ):

                atribuir(
                    m,
                    valor,
                    "OCR_CONFIRMADO_CONTAGEM",
                    correspondente["confianca"],
                    refs
                )

            elif permitir_hipotese:

                # Hipoteses permanecem separadas
                # dos numeros reconhecidos.

                m["hipotese"] = f"{valor:02d}"

                m["status"] = (
                    "CONFLITO_OCR_REVISAR"
                    if conflito
                    else "HIPOTESE_MATEMATICA_REVISAR"
                )

                m["ancoras"] = list(refs)
                m["id_sequencia"] = sid

                usados.add(m["id_marcador"])

        # Interpolacao local entre ancoras.
        for a, b in zip(ancoras, ancoras[1:]):

            quantidade = abs(
                b["valor"]-a["valor"]
            )//2

            local = (b["y"]-a["y"])/quantidade

            for k in range(1, quantidade):

                procurar(
                    a["valor"]+sentido*2*k,
                    a["y"]+local*k,
                    local,
                    [a["id"], b["id"]],
                    True
                )

        # Contagem acima e abaixo.
        # Extrapolacao exige OCR correspondente.

        for a, b, direcao in (
            (ancoras[0], ancoras[1], -1),
            (ancoras[-1], ancoras[-2], 1)
        ):

            local = abs(
                (a["y"]-b["y"])
                / ((a["valor"]-b["valor"])/2)
            )

            for k in (1, 2):

                procurar(
                    a["valor"]+direcao*sentido*2*k,
                    a["y"]+direcao*local*k,
                    local,
                    [a["id"], b["id"]],
                    False
                )

        membros = sorted(
            [
                m for m in disponiveis
                if m.get("id_sequencia") == sid
            ],
            key=lambda m: m["posicao_painel"]
        )

        sequencias.append({
            "id_sequencia": sid,
            "id_grupo": grupo["id_grupo"],
            "ids_reguas_candidatas": grupo["ids_reguas"],
            "orientacao": orientacao,
            "sentido": sentido,
            "passo_impresso_exploratorio": passo,
            "ancoras": [
                a["id"] for a in ancoras
            ],
            "ids_marcadores": [
                m["id_marcador"] for m in membros
            ],
            "valores_confirmados": [
                m["valor_cm"]
                for m in membros
                if m["valor_cm"] is not None
            ],
            "hipoteses": [
                {
                    "id": m["id_marcador"],
                    "valor": m["hipotese"]
                }
                for m in membros
                if m["hipotese"] is not None
            ],
            "lacunas": lacunas,
            "status": "SEQUENCIA_FISICA_NAO_VALIDADA"
        })

        # Nao atravessar reinicio da numeracao.
        # Outras faixas permanecem disponiveis.

        lo = ancoras[0]["y"]-.5*passo
        hi = ancoras[-1]["y"]+.5*passo

        disponiveis = [
            m for m in disponiveis
            if (
                m["id_marcador"] not in usados
                and not lo <= m["posicao_painel"] <= hi
            )
        ]

    return sequencias


# ============================================================
# 14B. PROPAGACAO ARITMETICA A PARTIR DE ANCORAS
# ============================================================

def propagar_aritmetica(marcadores, sequencias):
    """Estende cada sequencia por contagem: cada intervalo impresso vale 2 cm.

    Independe da escala em pixels: o passo e estimado na propria foto, a
    partir das ancoras, e atualizado a cada marca encontrada (perspectiva).
    Um valor inferido nunca e tratado como leitura de OCR. A cadeia para
    quando: nao ha marca na posicao esperada, ha leitura forte divergente,
    ou o valor sai de 0..98.
    """

    if not CONFIG["aritmetica_ativa"]:
        return

    por_id = {m["id_marcador"]: m for m in marcadores}

    for seq in sequencias:

        ancoras = [
            por_id[i] for i in seq["ancoras"]
            if i in por_id
        ]

        ancoras.sort(key=lambda m: m["posicao_painel"])

        if len(ancoras) < CONFIG["ancoras_minimas"]:
            continue

        sentido = seq["sentido"]
        ori = seq["orientacao"]
        sid = seq["id_sequencia"]

        # Passo (px por 2 cm) estimado nesta foto.
        passos = [
            (b["posicao_painel"]-a["posicao_painel"])
            / (abs(b["valor_cm"]-a["valor_cm"])/2)
            for a, b in zip(ancoras, ancoras[1:])
            if a["valor_cm"] != b["valor_cm"]
        ]

        if not passos:
            continue

        passo0 = float(np.median(passos))

        if passo0 <= 0:
            continue

        ocupados = {
            m["id_marcador"]
            for m in marcadores
            if m.get("id_sequencia") == sid
        }

        auditoria = {
            "passo_inicial_px": passo0,
            "inferidos": 0,
            "lances_atravessados": 0,
            "confirmados_ocr": 0,
            "conflitos": 0,
            "paradas": []
        }

        for sinal, origem in ((-1, ancoras[0]), (1, ancoras[-1])):

            # sinal=-1: para cima (y menor); +1: para baixo.
            y = origem["posicao_painel"]
            v = origem["valor_cm"]
            passo = passo0
            faltas = 0
            k = 0
            lance = 0
            y0 = y
            ult = (int(v), 0)
            pontos = [(0.0, 0.0)]   # (passos, deslocamento sinalizado em px)
            motivo = "LIMITE_DE_PASSOS"

            while k < CONFIG["aritmetica_max_passos"]:

                k += 1
                v += sinal*sentido*2

                if not 0 <= v <= 98:

                    # Fim do lance de 1 m: depois de 00 (descendo) vem 98 do
                    # metro abaixo; depois de 98 (subindo) vem 00 do de cima.
                    if (
                        not CONFIG["aritmetica_atravessar_lances"]
                        or abs(lance) >= CONFIG["aritmetica_max_lances"]
                    ):
                        motivo = "FIM_DA_FAIXA_0_98"
                        break

                    if v < 0:
                        v += 100
                        lance -= 1
                    else:
                        v -= 100
                        lance += 1


                # Posicao esperada pela rede ajustada aos ultimos pontos
                # casados: robusta ao ruido de +-2 px na posicao dos tracos.
                recentes = pontos[-CONFIG["aritmetica_janela_ajuste"]:]

                if len(recentes) >= 3:
                    kk = np.array([a for a, _ in recentes])
                    dd = np.array([b for _, b in recentes])
                    ang, lin = np.polyfit(kk, dd, 1)
                    lim = CONFIG["aritmetica_variacao_passo"]
                    ang = min(max(ang, passo0*(1-2*lim)), passo0*(1+2*lim))
                    passo = float(ang)
                    previsto = y0+sinal*(lin+ang*k)
                else:
                    previsto = y+sinal*passo

                tol = CONFIG["aritmetica_tolerancia"]*passo

                opcoes = [
                    m for m in marcadores
                    if m["id_grupo"] == origem["id_grupo"]
                    and m["id_marcador"] not in ocupados
                    and abs(m["posicao_painel"]-previsto) <= tol
                ]

                if not opcoes:

                    faltas += 1

                    if faltas > CONFIG["aritmetica_faltas_seguidas"]:
                        motivo = "SEM_TRACO_NA_POSICAO_ESPERADA"
                        break

                    y = previsto
                    continue

                faltas = 0

                m = min(
                    opcoes,
                    key=lambda a: abs(
                        a["posicao_painel"]-previsto
                    )
                )

                y = m["posicao_painel"]

                pontos.append((float(k), sinal*(y-y0)))

                ev = alternativas(m, ori)

                forte_diverge = any(
                    a["ancora"] and a["valor"] != v
                    for a in ev
                )

                igual = next(
                    (a for a in ev if a["valor"] == v),
                    None
                )

                ocupados.add(m["id_marcador"])

                m["id_sequencia"] = sid
                m["orientacao_ocr"] = ori
                m["passos_da_ancora"] = k
                m["ancoras"] = [origem["id_marcador"]]
                m["lance_relativo"] = lance
                ult = (int(v), lance)
                auditoria["lances_atravessados"] = max(
                    auditoria.get("lances_atravessados", 0), abs(lance)
                )

                if forte_diverge:

                    m["hipotese"] = f"{v:02d}"
                    m["status"] = "CONFLITO_OCR_REVISAR"
                    auditoria["conflitos"] += 1
                    motivo = "LEITURA_FORTE_DIVERGENTE"
                    break

                if (
                    igual
                    and igual["confianca"]
                    >= CONFIG["ocr_contexto"]
                ):

                    m["texto"] = f"{v:02d}"
                    m["valor_cm"] = int(v)
                    m["status"] = "OCR_CONFIRMADO_CONTAGEM"
                    m["confianca_ocr"] = float(
                        igual["confianca"]
                    )
                    auditoria["confirmados_ocr"] += 1

                else:

                    m["hipotese"] = f"{v:02d}"
                    m["status"] = "VALOR_INFERIDO_ARITMETICA"
                    m["suporte_ocr_fraco"] = (
                        igual is not None
                    )
                    auditoria["inferidos"] += 1

            auditoria["paradas"].append({
                "sentido": "ACIMA" if sinal < 0 else "ABAIXO",
                "passos": k if motivo == "LIMITE_DE_PASSOS" else k-1,
                "motivo": motivo,
                "ultimo_valor": ult[0],
                "lance_final": ult[1]
            })

        # Indicio independente: nas posicoes de dezenas o traco impresso
        # e mais forte. Nao e prova; serve para revisar desalinhamentos.
        def valor_marc(m):
            if m.get("valor_cm") is not None:
                return m["valor_cm"]
            return int(m["hipotese"]) if m.get("hipotese") else None

        membros = [
            por_id[i] for i in ocupados
            if valor_marc(por_id[i]) is not None
        ]

        dezenas = [m for m in membros if valor_marc(m) % 10 == 0]

        outras = [m for m in membros if valor_marc(m) % 10]

        if dezenas and outras:

            mediana = float(np.median(
                [m["forca_traco"] for m in outras]
            ))

            auditoria["alinhamento_dezenas"] = {
                "dezenas": len(dezenas),
                "forca_acima_da_mediana_das_demais": sum(
                    m["forca_traco"] >= mediana
                    for m in dezenas
                ),
                "mediana_demais": mediana
            }

        seq["aritmetica"] = auditoria

        seq["ids_marcadores"] = sorted(
            ocupados,
            key=lambda i: por_id[i]["posicao_painel"]
        )

        seq["hipoteses"] = [
            {"id": m["id_marcador"], "valor": m["hipotese"]}
            for m in sorted(
                (por_id[i] for i in ocupados),
                key=lambda a: a["posicao_painel"]
            )
            if m.get("hipotese") is not None
        ]

        seq["valores_confirmados"] = [
            por_id[i]["valor_cm"]
            for i in seq["ids_marcadores"]
            if por_id[i]["valor_cm"] is not None
        ]


# ============================================================
# 15. RECONHECIMENTO METRICO ESPECIALIZADO
# ============================================================

def tarefas_metricas(im, deteccoes):

    H, W = im.shape[:2]

    tarefas = []

    registros = []

    for d in deteccoes:

        if d["classe_id"] != 2:
            continue

        nid = d["id_objeto"]

        x, y, X, Y = d["box"]

        w, h = X-x, Y-y

        registros.append({
            "id_numero": nid,
            "id_suporte": d.get("id_suporte"),
            "id_regua": d.get("id_regua"),
            "box_imagem": d["box"],
            "confianca_deteccao": d["confianca"],
            "texto": None,
            "status": "REGIAO_LOCALIZADA_NAO_RECONHECIDA",
            "alternativas": [],
            "leituras": []
        })

        for margem in (-.10, .04, .15):

            b = clip(
                [
                    x-margem*w, y-margem*h,
                    X+margem*w, Y+margem*h
                ],
                W, H
            )

            a, z, A, Z = b

            crop = im[z:Z, a:A]

            for variante in (
                "original", "clahe", "otsu",
                "vermelho", "componente"
            ):

                q = preparar_ocr(
                    crop, variante
                )

                if q is None:
                    continue

                for ang in (0, 90, 180, 270):

                    rot = q

                    if ang == 90:
                        rot = cv2.rotate(
                            q, cv2.ROTATE_90_CLOCKWISE
                        )

                    elif ang == 180:
                        rot = cv2.rotate(
                            q, cv2.ROTATE_180
                        )

                    elif ang == 270:
                        rot = cv2.rotate(
                            q, cv2.ROTATE_90_COUNTERCLOCKWISE
                        )

                    tarefas.append((
                        {
                            "id": nid,
                            "origem": "REC_METRICO_V22",
                            "variante": (
                                f"{variante}_{margem}"
                            ),
                            "orientacao": ang
                        },
                        rot
                    ))

    return registros, tarefas


def decidir_metrico(registro, leituras):

    registro["leituras"] = leituras

    agrupado = defaultdict(dict)

    for l in leituras:

        t = numerico(
            l["texto_numerico"]
        )

        if t is None or t.startswith("0"):
            continue

        chave = (
            t, l["orientacao"]
        )

        digest = l["hash_recorte"]

        s = float(l["confianca"])

        agrupado[chave][digest] = max(
            agrupado[chave].get(digest, 0), s
        )

    opcoes = []

    for (texto, ang), evidencias in agrupado.items():

        opcoes.append({
            "texto": texto,
            "orientacao": ang,
            "confianca": max(evidencias.values()),
            "variantes_fortes": sum(
                s >= .85 for s in evidencias.values()
            )
        })

    opcoes.sort(
        key=lambda a: (
            a["variantes_fortes"],
            a["confianca"]
        ),
        reverse=True
    )

    registro["alternativas"] = opcoes

    if not opcoes:
        return

    melhor = opcoes[0]

    conflito = any(
        a["texto"] != melhor["texto"]
        and a["confianca"] >= .85
        for a in opcoes[1:]
    )

    registro["hipotese"] = melhor["texto"]

    if (
        melhor["confianca"] >= CONFIG["ocr_metrico"]
        and melhor["variantes_fortes"] >= 2
        and not conflito
    ):

        registro["texto"] = melhor["texto"]

        registro["confianca_ocr"] = (
            melhor["confianca"]
        )

        registro["status"] = (
            "IDENTIFICADOR_RECONHECIDO_CANDIDATO"
        )

    else:

        registro["status"] = (
            "HIPOTESE_METRICA_REVISAR"
        )


# ============================================================
# 16. ASSOCIACAO COM REGUAS E SAIDA OPERACIONAL
# ============================================================

def associar_regua(b, grupo, deteccoes):

    ids = [
        d["id_objeto"]
        for d in deteccoes
        if d["classe_id"] == 1
        and d["id_objeto"] in grupo["ids_reguas"]
        and cobertura(b, d["box"]) >= .65
    ]

    # Uma regiao de pesquisa pode abranger
    # dois segmentos. Nao forcar a associacao.

    return ids[0] if len(ids) == 1 else None


def mesma_regiao(a, b):

    if min(area(a), area(b)) <= 0:
        return False

    if iou(a, b) >= .35:
        return True

    ios = inter(a, b)/min(area(a), area(b))

    d = np.abs(centro(a)-centro(b))

    return (
        ios >= .70
        and d[1] <= max(
            1.0, .55*min(a[3]-a[1], b[3]-b[1])
        )
    )


def novo_candidato(
    cid, texto, categoria, box, pol,
    rid, conf, precisao, metodo
):

    return {
        "id_candidato": cid,
        "texto": texto,
        "confianca_maxima": float(conf),
        "categoria": categoria,
        "box_imagem": box,
        "poligono_imagem": pol,
        "precisao_espacial": precisao,
        "id_regua": rid,
        "associacao_status": (
            "GEOMETRIA_PROVISORIA"
            if rid
            else "ASSOCIACAO_INDETERMINADA"
        ),
        "alertas": ["RESULTADO_V22_NAO_VALIDADO"],
        "metodo_decisao": metodo,
        "texto_ocr_original": texto,
        "confianca_ocr_original": float(conf),
        "validacao": "NAO_VALIDADO",
        "divergencia": False,
        "alternativas": [],
        "ids_leituras": [],
        "ids_numeros_yolo": [],
        "ids_sequencias": []
    }


def integrar_candidatos(
    resultado, marcadores, metricos,
    grupos, deteccoes
):

    cs = resultado["candidatos"]

    gm = {
        g["id_grupo"]: g for g in grupos
    }

    for m in marcadores:

        m["id_regua"] = associar_regua(
            m["box_imagem"],
            gm[m["id_grupo"]],
            deteccoes
        )

        if m["status"] not in (
            "ANCORA_OCR_CANDIDATA",
            "OCR_CONFIRMADO_CONTAGEM"
        ):
            continue

        matches = [
            c for c in cs
            if c["categoria"] == CM
            and mesma_regiao(
                c["box_imagem"],
                m["box_imagem"]
            )
        ]

        if matches:

            iguais = [
                c for c in matches
                if c["texto"] == m["texto"]
            ]

            if iguais and len(iguais) == len(matches):

                c = max(
                    iguais,
                    key=lambda c: c["confianca_maxima"]
                )

                c["evidencia_fisica_v22"] = (
                    m["id_marcador"]
                )

                m["id_candidato_integrado"] = (
                    c["id_candidato"]
                )

            else:

                m["status"] = (
                    "CONFLITO_COM_OCR_ANTERIOR_REVISAR"
                )

            continue

        cid = "V22C_" + m["id_marcador"]

        c = novo_candidato(
            cid,
            m["texto"],
            CM,
            m["box_imagem"],
            m["poligono_imagem"],
            m["id_regua"],
            m["confianca_ocr"],
            m["precisao_espacial"],
            m["status"]
        )

        c["evidencia_fisica_v22"] = (
            m["id_marcador"]
        )

        cs.append(c)

        m["id_candidato_integrado"] = cid

    for m in metricos:

        if m["status"] != (
            "IDENTIFICADOR_RECONHECIDO_CANDIDATO"
        ):
            continue

        # Proteger textos que possam pertencer
        # a escala centimetrica.

        if any(
            d["classe_id"] == 1
            and cobertura(
                m["box_imagem"], d["box"]
            ) >= .65
            for d in deteccoes
        ):

            m["status"] = "POSSIVEL_ESCALA_REVISAR"
            continue

        matches = [
            c for c in cs
            if c["categoria"] == MET
            and mesma_regiao(
                c["box_imagem"],
                m["box_imagem"]
            )
        ]

        if matches:

            if any(
                c["texto"] != m["texto"]
                for c in matches
            ):

                m["status"] = (
                    "CONFLITO_COM_OCR_ANTERIOR_REVISAR"
                )

            else:

                m["id_candidato_integrado"] = (
                    matches[0]["id_candidato"]
                )

            continue

        cid = "V22M_" + m["id_numero"]

        c = novo_candidato(
            cid,
            m["texto"],
            MET,
            m["box_imagem"],
            retangulo(m["box_imagem"]),
            m["id_regua"],
            m["confianca_ocr"],
            "ROI_INTEIRA",
            "CONSENSO_METRICO_V22"
        )

        c["ids_numeros_yolo"] = [
            m["id_numero"]
        ]

        cs.append(c)

        m["id_candidato_integrado"] = cid

    # Creditos provisorios apenas quando existe
    # um candidato metrico por regua.

    por_regua = defaultdict(list)

    for c in cs:

        if c["categoria"] == MET and c.get("id_regua"):

            por_regua[c["id_regua"]].append(c)

    validas = {
        d["id_objeto"]
        for d in deteccoes
        if d["classe_id"] == 1
    }

    creditadas = {
        rid for rid, lista in por_regua.items()
        if len(lista) == 1 and rid in validas
    }

    resultado["reguas_creditadas"] = sorted(
        creditadas
    )

    resultado["reguas_pendentes"] = sorted(
        validas-creditadas
    )


# ============================================================
# 17. VISUALIZACAO V2.2
# ============================================================

def visualizar_v22(
    job, im, grupos, marcadores, metricos
):

    img = im.copy()

    for g in grupos:

        pol = g.get("poligono_imagem")

        if pol:

            cv2.polylines(
                img,
                [np.asarray(pol, np.int32)],
                True,
                (255, 200, 0),
                1
            )

    for m in marcadores:

        linha = np.asarray(
            m["linha_traco_imagem"], np.int32
        )

        status = m["status"]

        if status == "ANCORA_OCR_CANDIDATA":
            cor = (0, 220, 0)

        elif status == "OCR_CONFIRMADO_CONTAGEM":
            cor = (255, 160, 0)

        elif m.get("hipotese") or "CONFLITO" in status:
            cor = (0, 190, 255)

        else:
            cor = (170, 170, 170)

        cv2.line(
            img,
            tuple(linha[0]),
            tuple(linha[1]),
            cor, 1
        )

        if m.get("texto") is None and m.get("hipotese") is None:
            continue

        q = np.asarray(
            m["poligono_imagem"], np.int32
        )

        cv2.polylines(
            img, [q], True, cor, 1
        )

        texto = str(
            m.get("texto") or m.get("hipotese")
        )

        if (
            m.get("valor_cm") is None
            or "CONFLITO" in status
        ):
            texto += "?"

        x = min(
            img.shape[1]-35,
            int(m["box_imagem"][2])+4
        )

        y = int(
            (
                m["box_imagem"][1]
                + m["box_imagem"][3]
            )/2
        )

        cv2.putText(
            img, texto,
            (max(0, x), max(10, y)),
            cv2.FONT_HERSHEY_SIMPLEX,
            .34, cor, 1, cv2.LINE_AA
        )

    for m in metricos:

        b = m["box_imagem"]

        x, y, X, Y = map(int, b)

        cor = (
            (0, 220, 0)
            if m["status"]
            == "IDENTIFICADOR_RECONHECIDO_CANDIDATO"
            else (0, 165, 255)
        )

        cv2.rectangle(
            img, (x, y), (X, Y), cor, 2
        )

        t = m["texto"]

        if m["status"] != (
            "IDENTIFICADOR_RECONHECIDO_CANDIDATO"
        ):
            t = "?"

        cv2.putText(
            img,
            f'{m["id_numero"]}: {t}',
            (max(0, x), max(12, y-4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            .40, cor, 1, cv2.LINE_AA
        )

    salvar_imagem(
        Path(job)/"visualizacoes"
        /"06_v22"/"entrada.png",
        img
    )


# ============================================================
# 18. MODULO PRINCIPAL DE APRIMORAMENTO
# ============================================================

def aprimorar_ocr(record, resultado, engine, job):

    job = Path(job)

    im = ler_imagem(
        record["caminho_imagem"]
    )

    deteccoes = record["deteccoes_finais"]

    eixos = resultado.get("eixos", {})

    grupos = agrupar_regioes(
        deteccoes, eixos
    )

    marcadores = []
    sequencias = []
    erros = []

    quantidade_antes = sum(
        c["categoria"] == CM
        for c in resultado["candidatos"]
    )

    for grupo in grupos:

        gid = grupo["id_grupo"]

        try:

            geo = retificar(im, grupo)

            if geo is None:

                grupo["status_geometria"] = (
                    "RETIFICACAO_INDETERMINADA"
                )

                continue

            painel = geo["imagem"]

            grupo["status_geometria"] = (
                "RETIFICACAO_CANDIDATA"
            )

            grupo["poligono_imagem"] = geo["poligono"]

            grupo["matriz_imagem_para_painel"] = (
                geo["imagem_para_painel"].tolist()
            )

            grupo["matriz_painel_para_imagem"] = (
                geo["painel_para_imagem"].tolist()
            )

            grupo["ajuste_bordas"] = geo["ajuste"]

            salvar_imagem(
                job/"v22_reguas"/f"{gid}_retificada.png",
                painel
            )

            det = detectar_tracos(painel)

            if det is None:

                grupo["status_tracos"] = (
                    "SEM_PERIODICIDADE_CONFIAVEL"
                )

                continue

            grupo["status_tracos"] = (
                "PERIODICIDADE_CANDIDATA"
            )

            grupo["lado_tracos"] = det["lado"]

            grupo["passo_fisico"] = det["passo"]

            grupo["regularidade"] = det["regularidade"]

            grupo["quantidade_tracos"] = len(
                det["tracos"]
            )

            mm, tarefas = criar_marcadores(
                im, grupo, geo, det
            )

            print(
                f'[V2.2] {gid}: '
                f'{len(mm)} tracos; '
                f'{len(tarefas)} recortes OCR.',
                flush=True
            )

            leituras = reconhecer_lotes(
                engine, tarefas, erros
            )

            for m in mm:

                m["leituras"] = leituras.get(
                    m["id_marcador"], []
                )

            # Orientacoes OCR antigas sao reutilizadas
            # apenas quando o eixo era aproximadamente vertical.

            if angulo_dist(grupo["angulo"], 90) <= 15:

                incorporar_ocr_anterior(
                    mm, geo, det, resultado
                )

            ss = reconstruir(
                mm, det["passo"], grupo
            )

            propagar_aritmetica(mm, ss)

            marcadores.extend(mm)

            sequencias.extend(ss)

        except Exception as exc:

            grupo["status_geometria"] = (
                "ERRO_PARCIAL_V22"
            )

            erros.append({
                "etapa": "ESCALA_FISICA_V22",
                "roi": gid,
                "erro": str(exc)
            })

    # Identificadores metricos especializados.

    metricos = []

    try:

        metricos, tarefas = tarefas_metricas(
            im, deteccoes
        )

        leituras = reconhecer_lotes(
            engine, tarefas, erros
        )

        for m in metricos:

            decidir_metrico(
                m,
                leituras.get(m["id_numero"], [])
            )

    except Exception as exc:

        erros.append({
            "etapa": "METRICO_V22",
            "roi": "",
            "erro": str(exc)
        })

    integrar_candidatos(
        resultado,
        marcadores,
        metricos,
        grupos,
        deteccoes
    )

    resultado["versao_operacional"] = VERSAO

    resultado["regioes_escala_v22"] = grupos

    resultado["marcadores_fisicos_v22"] = marcadores

    resultado["sequencias_fisicas_v22"] = sequencias

    resultado["identificadores_metricos_v22"] = metricos

    resultado["unioes_metricas_v22"] = record.get(
        "unioes_metricas_v22", []
    )

    resultado["diagnostico_v22"] = {
        "status": (
            "CONCLUIDO_COM_ALERTAS"
            if erros
            else "CONCLUIDO_NAO_VALIDADO"
        ),
        "regioes_escala": len(grupos),
        "tracos_fisicos_candidatos": len(marcadores),
        "sequencias_fisicas": len(sequencias),
        "ancoras_ocr": sum(
            m["status"] == "ANCORA_OCR_CANDIDATA"
            for m in marcadores
        ),
        "ocr_confirmado_contagem": sum(
            m["status"] == "OCR_CONFIRMADO_CONTAGEM"
            for m in marcadores
        ),
        "valores_inferidos_aritmetica": sum(
            m["status"] == "VALOR_INFERIDO_ARITMETICA"
            for m in marcadores
        ),
        "hipoteses_matematicas": sum(
            m.get("hipotese") is not None
            for m in marcadores
        ),
        "centimetricos_antes_v22": quantidade_antes,
        "centimetricos_depois_v22": sum(
            c["categoria"] == CM
            for c in resultado["candidatos"]
        ),
        "metricos_especializados_candidatos": sum(
            m["status"] == "IDENTIFICADOR_RECONHECIDO_CANDIDATO"
            for m in metricos
        ),
        "erros": erros,
        "acuracia_calculada": False,
        "cota_calculada": False
    }

    for e in erros:

        resultado.setdefault("erros", []).append({
            "imagem": "entrada.png",
            **e
        })

    visualizar_v22(
        job, im, grupos, marcadores, metricos
    )

    salvar_json(
        job/"diagnostico_v22.json",
        resultado["diagnostico_v22"]
    )

    return resultado


# ============================================================
# 19. AUTOTESTES
# ============================================================

def autoteste():

    base = {
        "classe_id": 2,
        "classe": "numero_regua",
        "id_suporte": "S001",
        "id_regua": "R001",
        "confianca": .80
    }

    a = {
        **base,
        "id_objeto": "N001",
        "box": [10, 10, 20, 30]
    }

    b = {
        **base,
        "id_objeto": "N002",
        "box": [8, 8, 22, 32]
    }

    c = {
        **base,
        "id_objeto": "N003",
        "box": [10, 40, 20, 60]
    }

    assert numeros_compativeis(a, b)
    assert not numeros_compativeis(a, c)

    det, aud = consolidar_numeros([a, b, c])

    assert len(det) == 2
    assert len(aud) == 1

    # Escala sintetica com tracos periodicos.
    painel = np.full(
        (320, 50, 3), 235, np.uint8
    )

    for y in range(10, 310, 10):

        cv2.line(
            painel,
            (3, y),
            (29, y),
            (20, 20, 20),
            1
        )

    tracos = detectar_tracos(painel)

    assert tracos is not None
    assert abs(tracos["passo"]-10) <= 1

    # Numeracao de dois em dois com lacuna.

    pontos = []

    for i, n in enumerate(
        [98, 96, 94, 92, 90, 88]
    ):

        m = {
            "id_marcador": f"T{i}",
            "posicao_painel": i*10,
            "texto": None,
            "valor_cm": None,
            "hipotese": None,
            "status": "TRACO_SEM_VALOR",
            "leituras": []
        }

        if n != 94:

            m["leituras"].append({
                "texto_numerico": str(n),
                "orientacao": 0,
                "confianca": .99,
                "hash_recorte": f"H{i}"
            })

        pontos.append(m)

    ss = reconstruir(
        pontos,
        10.0,
        {
            "id_grupo": "G001",
            "ids_reguas": ["R001"]
        }
    )

    assert len(ss) == 1

    assert pontos[2]["hipotese"] == "94"

    assert pontos[2]["valor_cm"] is None

    print(
        "AUTOTESTES V2.2 OK: "
        "contencao, periodicidade, ancoras "
        "e separacao das hipoteses."
    )


if __name__ == "__main__":
    autoteste()
