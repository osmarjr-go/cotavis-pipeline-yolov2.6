
# ================================================================
# COTAVIS V3
# SCRIPT 26 - TRATAMENTO GEOMETRICO HIBRIDO DAS ROIs
# VERSAO 26.2 - CONSOLIDADA E REVISADA
# ================================================================
#
# Correcoes da versao 26.2:
#
# - Normalizacao do retorno do HoughLinesP.
# - Compatibilidade com arrays (N, 1, 4) e (N, 4).
# - Autotestes adicionais para os formatos de linhas.
# - Validacao das transformacoes geometricas.
# - Preservacao das pastas e arquivos da versao anterior.
#
# Nenhum treinamento.
# Nenhuma nova inferencia YOLO.
# Nenhum reconhecimento OCR nesta etapa.
# Nenhuma deteccao efetiva da linha d'agua.
# Nenhuma cota calculada.
# Nenhuma alteracao nos arquivos anteriores.
# ================================================================

import argparse
import copy
import csv
import hashlib
import json
import math
import re
import shutil
import tempfile
import time

from pathlib import Path
from datetime import datetime
from collections import Counter
from itertools import combinations

import cv2
import numpy as np


# ================================================================
# 1. CONFIGURACOES GERAIS
# ================================================================

VERSAO = "26.2_HIBRIDA_REVISADA"

RAIZ = Path(__file__).resolve().parent.parent

PASTA_SCRIPT25 = (
    RAIZ / "08_resultados" / "25_extracao_rois_v3"
)

PASTA_RESULTADOS = (
    RAIZ / "08_resultados"
    / "26_tratamento_geometrico_hibrido_v3"
)

CLASSES = {
    0: "suporte_regua",
    1: "regua",
    2: "numero_regua"
}

CORES = {
    0: (255, 120, 0),
    1: (0, 200, 0),
    2: (0, 210, 255)
}

MODOS = (
    "rapido",
    "completo",
    "experimental"
)

MODO_PADRAO = "completo"

PARAMETROS = {
    "coerencia_minima": 0.80,
    "minimo_linhas": 2,
    "dimensao_minima_geometria": 12,
    "dimensao_maxima_hough": 1200,

    "canny_inferior": 50,
    "canny_superior": 150,

    "margem_regua": 0.15,
    "margem_numero": 0.20,

    "margem_agua_transversal": 0.50,
    "margem_agua_longitudinal": 0.35,

    "distancia_longitudinal_maxima": 0.25,
    "distancia_lateral_maxima": 2.0,

    "penalidade_suportes_diferentes": 0.25,
    "penalidade_eixo_indeterminado": 0.25,
    "diferenca_associacao_ambigua": 0.15,
    "score_associacao_fraca": 0.35,

    "clahe_clip_limit": 2.0,
    "clahe_grid": [8, 8],

    "dimensao_minima_ocr": 96,
    "ampliacao_maxima": 3.0,
    "dimensao_maxima_ampliada": 1600,

    "gamma_claro": 0.65,
    "gamma_escuro": 1.40,

    "uniao_sobreposicao_minima": 0.60,
    "uniao_proporcao_minima": 0.50,
    "uniao_distancia_maxima": 0.40,

    "limiar_nitidez": 50,
    "limiar_contraste": 15,
    "limiar_brilho_escuro": 40,
    "limiar_brilho_claro": 220
}

ARQUIVOS_OBRIGATORIOS_25 = [
    "25_predicoes.jsonl",
    "25_configuracao.json",
    "25_resumo.json"
]


# ================================================================
# 2. FUNCOES DE ARQUIVOS
# ================================================================

def carregar_json(caminho):

    with open(caminho, "r", encoding="utf-8-sig") as arquivo:
        return json.load(arquivo)


def salvar_json(caminho, dados):

    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)

    with open(caminho, "w", encoding="utf-8") as arquivo:

        json.dump(
            dados,
            arquivo,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )


def salvar_csv(caminho, registros, campos):

    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)

    with open(
        caminho,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as arquivo:

        writer = csv.DictWriter(
            arquivo,
            fieldnames=campos,
            delimiter=";",
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(registros)


def texto_json(valor):

    return json.dumps(
        valor,
        ensure_ascii=False,
        allow_nan=False
    )


def calcular_sha256(caminho):

    hash_arquivo = hashlib.sha256()

    with open(caminho, "rb") as arquivo:

        for bloco in iter(
            lambda: arquivo.read(1024 * 1024),
            b""
        ):
            hash_arquivo.update(bloco)

    return hash_arquivo.hexdigest()


def ler_imagem(caminho):

    caminho = Path(caminho)

    if not caminho.is_file():

        raise FileNotFoundError(
            f"Imagem nao encontrada: {caminho}"
        )

    dados = np.fromfile(
        str(caminho),
        dtype=np.uint8
    )

    if dados.size == 0:

        raise RuntimeError(
            f"Arquivo de imagem vazio: {caminho}"
        )

    imagem = cv2.imdecode(
        dados,
        cv2.IMREAD_COLOR
    )

    if imagem is None or imagem.size == 0:

        raise RuntimeError(
            f"Falha ao ler imagem: {caminho}"
        )

    return imagem


def salvar_imagem(caminho, imagem):

    caminho = Path(caminho)

    if imagem is None or imagem.size == 0:

        raise ValueError(
            f"Imagem vazia: {caminho}"
        )

    caminho.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    sucesso, buffer = cv2.imencode(
        caminho.suffix,
        imagem
    )

    if not sucesso:

        raise RuntimeError(
            f"Falha ao salvar: {caminho}"
        )

    buffer.tofile(str(caminho))


def nome_seguro(valor):

    texto = re.sub(
        r'[<>:"/\\|?*\x00-\x1f]',
        "_",
        str(valor)
    ).strip(" .")

    if not texto:

        raise ValueError(
            "Nome de arquivo vazio ou invalido."
        )

    reservados = {
        "CON", "PRN", "AUX", "NUL",
        *[f"COM{i}" for i in range(1, 10)],
        *[f"LPT{i}" for i in range(1, 10)]
    }

    if texto.split(".")[0].upper() in reservados:
        texto = "_" + texto

    return texto


def resolver_caminho_imagem(valor):

    caminho = Path(valor)

    if caminho.is_file():
        return caminho.resolve()

    if not caminho.is_absolute():

        alternativo = RAIZ / caminho

        if alternativo.is_file():
            return alternativo.resolve()

    raise FileNotFoundError(
        f"Imagem do Script 25 nao encontrada: {valor}"
    )


def limpar_saida_parcial(saida, nome_imagem):

    # Remove apenas arquivos parciais da NOVA execucao.
    # Nao modifica nenhuma pasta anterior do CotaVis.

    stem = nome_seguro(Path(nome_imagem).stem)

    pasta_rois = saida / "rois"

    if pasta_rois.is_dir():

        for pasta_tipo in pasta_rois.iterdir():

            alvo = pasta_tipo / stem

            if alvo.is_dir():
                shutil.rmtree(alvo)

    for pasta in [
        "visualizacoes",
        "paineis_comparativos"
    ]:

        arquivo = saida / pasta / f"{stem}.png"

        if arquivo.is_file():
            arquivo.unlink()


# ================================================================
# 3. CARREGAR RESULTADOS DO SCRIPT 25
# ================================================================

def localizar_execucao_script25(pasta_manual=None):

    if pasta_manual is not None:

        pasta = Path(pasta_manual).resolve()

    else:

        candidatas = sorted(
            p
            for p in PASTA_SCRIPT25.glob("execucao_*")
            if p.is_dir()
            and all(
                (p / nome).is_file()
                for nome in ARQUIVOS_OBRIGATORIOS_25
            )
        )

        if not candidatas:

            raise FileNotFoundError(
                "Nenhuma execucao do Script 25 "
                "com os arquivos obrigatorios foi encontrada."
            )

        pasta = candidatas[-1]

    for nome in ARQUIVOS_OBRIGATORIOS_25:

        if not (pasta / nome).is_file():

            raise FileNotFoundError(
                f"Arquivo ausente: {pasta / nome}"
            )

    return pasta


def carregar_predicoes(pasta):

    registros = []

    caminho = pasta / "25_predicoes.jsonl"

    campos_obrigatorios = [
        "imagem",
        "caminho_imagem",
        "largura",
        "altura",
        "deteccoes_finais"
    ]

    with open(
        caminho,
        "r",
        encoding="utf-8-sig"
    ) as arquivo:

        for numero_linha, linha in enumerate(
            arquivo,
            start=1
        ):

            if not linha.strip():
                continue

            try:
                registro = json.loads(linha)

            except json.JSONDecodeError as erro:

                raise RuntimeError(
                    f"JSON invalido na linha {numero_linha}"
                ) from erro

            if not isinstance(registro, dict):

                raise TypeError(
                    f"Registro invalido na linha {numero_linha}"
                )

            for chave in campos_obrigatorios:

                if chave not in registro:

                    raise KeyError(
                        f"Linha {numero_linha}: "
                        f"campo ausente {chave}"
                    )

            registros.append(registro)

    if not registros:

        raise RuntimeError(
            "Arquivo de predicoes vazio."
        )

    resumo25 = carregar_json(
        pasta / "25_resumo.json"
    )

    configuracao25 = carregar_json(
        pasta / "25_configuracao.json"
    )

    esperado = resumo25.get(
        "imagens_processadas"
    )

    # Compatibilidade com diferentes formatos
    # de resumo do Script 25.

    if esperado is not None:

        if len(registros) != int(esperado):

            raise RuntimeError(
                "Quantidade de imagens incompativel "
                "com o resumo do Script 25."
            )

    else:

        print(
            "AVISO: campo imagens_processadas ausente "
            "no resumo do Script 25."
        )

        print(
            f"Serao utilizados os {len(registros)} "
            "registros existentes no JSONL."
        )

    nomes = [
        nome_seguro(
            Path(r["imagem"]).stem
        ).casefold()
        for r in registros
    ]

    if len(nomes) != len(set(nomes)):

        raise RuntimeError(
            "Existem nomes de imagens repetidos "
            "ou conflitantes no Windows."
        )

    return registros, configuracao25, resumo25


# ================================================================
# 4. FUNCOES GEOMETRICAS BASICAS
# ================================================================

def centro(box):

    return np.array([
        (box[0] + box[2]) / 2,
        (box[1] + box[3]) / 2
    ], dtype=float)


def dimensoes(box):

    return (
        box[2] - box[0],
        box[3] - box[1]
    )


def area(box):

    w, h = dimensoes(box)

    return max(0, w) * max(0, h)


def intersecao(a, b):

    return (
        max(
            0,
            min(a[2], b[2]) - max(a[0], b[0])
        )
        *
        max(
            0,
            min(a[3], b[3]) - max(a[1], b[1])
        )
    )


def iou(a, b):

    inter = intersecao(a, b)
    uniao = area(a) + area(b) - inter

    return inter / max(uniao, 1e-9)


def cobertura(a, b):

    return intersecao(a, b) / max(area(a), 1e-9)


def distancia_caixas(a, b):

    dx = max(a[0] - b[2], b[0] - a[2], 0)
    dy = max(a[1] - b[3], b[1] - a[3], 0)

    return math.hypot(dx, dy)


def unir_boxes(boxes):

    if not boxes:

        raise ValueError(
            "Nenhuma caixa para unir."
        )

    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes)
    ]


def limitar_box(box, largura, altura):

    if len(box) != 4 or not np.isfinite(box).all():

        raise ValueError(
            f"Caixa invalida: {box}"
        )

    x1, y1, x2, y2 = box

    if x1 >= x2 or y1 >= y2:

        raise ValueError(
            f"Caixa degenerada: {box}"
        )

    resultado = [
        int(np.clip(math.floor(x1), 0, largura)),
        int(np.clip(math.floor(y1), 0, altura)),
        int(np.clip(math.ceil(x2), 0, largura)),
        int(np.clip(math.ceil(y2), 0, altura))
    ]

    if area(resultado) <= 0:

        raise ValueError(
            f"Caixa vazia ou invalida: {resultado}"
        )

    return resultado


def expandir_box(
    box,
    largura,
    altura,
    margem_x=0.15,
    margem_y=0.15,
    minimo_px=0
):

    x1, y1, x2, y2 = box

    w, h = dimensoes(box)

    mx = max(minimo_px, margem_x * w)
    my = max(minimo_px, margem_y * h)

    return limitar_box(
        [
            x1 - mx,
            y1 - my,
            x2 + mx,
            y2 + my
        ],
        largura,
        altura
    )


def recortar(imagem, box):

    x1, y1, x2, y2 = box

    resultado = imagem[y1:y2, x1:x2].copy()

    if resultado.size == 0:

        raise ValueError(
            f"Recorte vazio: {box}"
        )

    return resultado


# ================================================================
# 5. NORMALIZAR E VALIDAR DETECCOES
# ================================================================

def normalizar_deteccoes(
    deteccoes,
    largura,
    altura
):

    if not isinstance(deteccoes, list):

        raise TypeError(
            "Deteccoes devem estar em uma lista."
        )

    normalizadas = copy.deepcopy(deteccoes)

    ids = set()

    prefixos = {
        0: "S",
        1: "R",
        2: "N"
    }

    for det in normalizadas:

        for chave in [
            "id_objeto",
            "classe_id",
            "box"
        ]:

            if chave not in det:

                raise KeyError(
                    f"Deteccao sem campo {chave}"
                )

        det["id_objeto"] = str(det["id_objeto"])

        classe = int(det["classe_id"])

        det["classe_id"] = classe

        if classe not in CLASSES:

            raise ValueError(
                f"Classe desconhecida: {classe}"
            )

        identificador = det["id_objeto"]

        if not re.fullmatch(
            prefixos[classe] + r"\d+",
            identificador
        ):

            raise ValueError(
                f"ID incompativel: {identificador}"
            )

        if identificador in ids:

            raise ValueError(
                f"ID repetido: {identificador}"
            )

        ids.add(identificador)

        if (
            det.get("classe")
            and det["classe"] != CLASSES[classe]
        ):

            raise ValueError(
                "Nome e ID da classe incompativeis."
            )

        det["classe"] = CLASSES[classe]

        box = [float(v) for v in det["box"]]

        if len(box) != 4 or not np.isfinite(box).all():

            raise ValueError(
                f"Coordenadas invalidas: {box}"
            )

        x1, y1, x2, y2 = box

        tolerancia = 0.01

        if not (
            -tolerancia <= x1 < x2
            <= largura + tolerancia
            and
            -tolerancia <= y1 < y2
            <= altura + tolerancia
        ):

            raise ValueError(
                f"Caixa fora da imagem: {box}"
            )

        det["box"] = [
            float(np.clip(x1, 0, largura)),
            float(np.clip(y1, 0, altura)),
            float(np.clip(x2, 0, largura)),
            float(np.clip(y2, 0, altura))
        ]

        if area(det["box"]) <= 0:

            raise ValueError(
                "Caixa degenerada."
            )

        for chave in ["id_suporte", "id_regua"]:

            valor = det.get(chave)

            det[chave] = (
                ""
                if valor is None
                else str(valor)
            )

        det["candidatos_associacao"] = (
            det.get("candidatos_associacao")
            or []
        )

    return normalizadas


def extrair_ids_candidatos(objeto):

    ids = set()

    for candidato in objeto.get(
        "candidatos_associacao",
        []
    ) or []:

        if isinstance(candidato, dict):

            valor = (
                candidato.get("id")
                or candidato.get("id_objeto")
                or candidato.get("id_suporte")
                or candidato.get("id_regua")
            )

        else:

            valor = candidato

        if valor not in (None, ""):
            ids.add(str(valor))

    return ids


# ================================================================
# 6. AVALIACAO DA QUALIDADE DAS ROIs
# ================================================================

def converter_cinza(imagem):

    if imagem.ndim == 2:
        return imagem.copy()

    return cv2.cvtColor(
        imagem,
        cv2.COLOR_BGR2GRAY
    )


def avaliar_qualidade(imagem):

    h, w = imagem.shape[:2]

    cinza = converter_cinza(imagem)

    nitidez = float(
        cv2.Laplacian(
            cinza,
            cv2.CV_64F
        ).var()
    )

    brilho = float(np.mean(cinza))
    contraste = float(np.std(cinza))

    alertas = []

    if min(w, h) < 24:
        alertas.append("RECORTE_PEQUENO")

    if nitidez < PARAMETROS["limiar_nitidez"]:
        alertas.append("POSSIVEL_BAIXA_NITIDEZ")

    if brilho < PARAMETROS["limiar_brilho_escuro"]:
        alertas.append("POSSIVEL_IMAGEM_ESCURA")

    if brilho > PARAMETROS["limiar_brilho_claro"]:
        alertas.append("POSSIVEL_IMAGEM_CLARA")

    if contraste < PARAMETROS["limiar_contraste"]:
        alertas.append("POSSIVEL_BAIXO_CONTRASTE")

    return {
        "largura": int(w),
        "altura": int(h),
        "nitidez": round(nitidez, 4),
        "brilho": round(brilho, 4),
        "contraste": round(contraste, 4),
        "alertas": alertas or ["SEM_ALERTA"]
    }


# ================================================================
# 7. NORMALIZAR RETORNO DO HOUGHLINESP
# ================================================================
#
# CORRECAO PRINCIPAL DA VERSAO 26.2.
#
# O OpenCV pode retornar coordenadas nos formatos:
#
# (N, 1, 4)
# (N, 4)
#
# A funcao abaixo padroniza para:
#
# (N, 4)
#
# Cada linha passa a possuir:
#
# x1, y1, x2, y2
#
# Evita:
# TypeError: 'numpy.int32' object is not iterable
# ================================================================

def normalizar_linhas_hough(linhas):

    if linhas is None:

        return np.empty(
            (0, 4),
            dtype=np.float64
        )

    linhas = np.asarray(linhas)

    if linhas.size == 0:

        return np.empty(
            (0, 4),
            dtype=np.float64
        )

    if (
        linhas.ndim < 1
        or linhas.shape[-1] != 4
        or linhas.size % 4 != 0
    ):

        raise RuntimeError(
            "Formato inesperado do HoughLinesP: "
            f"{linhas.shape}"
        )

    # Esta e a correcao principal.
    linhas = linhas.reshape(-1, 4)

    linhas = linhas.astype(
        np.float64
    )

    if not np.isfinite(linhas).all():

        raise RuntimeError(
            "HoughLinesP retornou coordenadas nao finitas."
        )

    return linhas


# ================================================================
# 8. ESTIMATIVA DO EIXO LONGITUDINAL
# ================================================================

def estimar_eixo_regua(imagem, box):

    altura, largura = imagem.shape[:2]

    box_recorte = limitar_box(
        box,
        largura,
        altura
    )

    roi = recortar(
        imagem,
        box_recorte
    )

    h_original, w_original = roi.shape[:2]

    resultado = {
        "status": "SEM_EVIDENCIA_GEOMETRICA",
        "angulo": None,
        "quantidade_linhas": 0,
        "coerencia": 0.0,
        "linhas_detectadas": [],
        "orientacao_topo_base": "INDETERMINADA",
        "perspectiva": "NAO_RETIFICADA"
    }

    if min(h_original, w_original) < (
        PARAMETROS["dimensao_minima_geometria"]
    ):
        return resultado

    escala = min(
        1.0,
        PARAMETROS["dimensao_maxima_hough"]
        / max(h_original, w_original)
    )

    if escala < 1.0:

        nw = max(1, round(w_original * escala))
        nh = max(1, round(h_original * escala))

        roi = cv2.resize(
            roi,
            (nw, nh),
            interpolation=cv2.INTER_AREA
        )

    h, w = roi.shape[:2]

    sx = w / w_original
    sy = h / h_original

    cinza = converter_cinza(roi)

    suavizada = cv2.GaussianBlur(
        cinza,
        (3, 3),
        0
    )

    bordas = cv2.Canny(
        suavizada,
        PARAMETROS["canny_inferior"],
        PARAMETROS["canny_superior"]
    )

    comprimento_minimo = max(
        12,
        int(0.35 * max(h, w))
    )

    linhas = cv2.HoughLinesP(
        bordas,
        rho=1,
        theta=np.pi / 180,
        threshold=max(
            10,
            comprimento_minimo // 3
        ),
        minLineLength=comprimento_minimo,
        maxLineGap=max(
            3,
            comprimento_minimo // 8
        )
    )

    # ------------------------------------------------------------
    # CORRECAO V26.2
    # ------------------------------------------------------------

    linhas = normalizar_linhas_hough(linhas)

    if len(linhas) == 0:
        return resultado

    angulos = []
    pesos = []
    linhas_validas = []

    # Agora cada linha possui quatro coordenadas.
    for linha in linhas:

        x1, y1, x2, y2 = map(float, linha)

        dx = (x2 - x1) / sx
        dy = (y2 - y1) / sy

        comprimento = math.hypot(dx, dy)

        if comprimento <= 0:
            continue

        angulo = math.atan2(dy, dx) % math.pi

        # Filtra possiveis marcas transversais
        # em caixas muito alongadas.

        if h_original > 1.5 * w_original:

            if abs(math.sin(angulo)) < 0.80:
                continue

        elif w_original > 1.5 * h_original:

            if abs(math.cos(angulo)) < 0.80:
                continue

        angulos.append(angulo)
        pesos.append(comprimento)

        origem_x, origem_y = box_recorte[:2]

        linhas_validas.append({
            "p1": [
                round(
                    origem_x + (x1 + 0.5) / sx - 0.5,
                    4
                ),
                round(
                    origem_y + (y1 + 0.5) / sy - 0.5,
                    4
                )
            ],
            "p2": [
                round(
                    origem_x + (x2 + 0.5) / sx - 0.5,
                    4
                ),
                round(
                    origem_y + (y2 + 0.5) / sy - 0.5,
                    4
                )
            ],
            "angulo": round(
                math.degrees(angulo),
                4
            ),
            "comprimento": round(
                comprimento,
                4
            )
        })

    resultado["quantidade_linhas"] = len(angulos)

    resultado["linhas_detectadas"] = linhas_validas

    if len(angulos) < PARAMETROS["minimo_linhas"]:
        return resultado

    angulos = np.asarray(
        angulos,
        dtype=np.float64
    )

    pesos = np.asarray(
        pesos,
        dtype=np.float64
    )

    # Media angular axial:
    # trata 0 e 180 graus como o mesmo eixo.

    vetor = (
        np.sum(pesos * np.exp(2j * angulos))
        / pesos.sum()
    )

    coerencia = float(
        np.clip(abs(vetor), 0.0, 1.0)
    )

    angulo_medio = float(
        np.degrees(np.angle(vetor) / 2) % 180
    )

    resultado["angulo"] = round(
        angulo_medio,
        6
    )

    resultado["coerencia"] = round(
        coerencia,
        6
    )

    resultado["status"] = (
        "EIXO_CANDIDATO"
        if coerencia >= PARAMETROS["coerencia_minima"]
        else "EIXO_AMBIGUO"
    )

    return resultado


def eixo_confiavel(eixo):

    return (
        eixo is not None
        and eixo.get("status") == "EIXO_CANDIDATO"
        and eixo.get("angulo") is not None
    )


# ================================================================
# 9. ROTACAO SEM CORTAR A IMAGEM
# ================================================================

def rotacionar_sem_cortar(imagem, angulo):

    h, w = imagem.shape[:2]

    angulo = float(angulo) % 360

    # Rotacoes ortogonais exatas.

    if (
        math.isclose(angulo, 0, abs_tol=1e-7)
        or math.isclose(angulo, 360, abs_tol=1e-7)
    ):
        return imagem.copy(), np.eye(3)

    if math.isclose(angulo, 90, abs_tol=1e-7):

        rotacionada = cv2.rotate(
            imagem,
            cv2.ROTATE_90_COUNTERCLOCKWISE
        )

        matriz = np.array([
            [0, 1, 0],
            [-1, 0, w - 1],
            [0, 0, 1]
        ], dtype=float)

        return rotacionada, matriz

    if math.isclose(angulo, 180, abs_tol=1e-7):

        rotacionada = cv2.rotate(
            imagem,
            cv2.ROTATE_180
        )

        matriz = np.array([
            [-1, 0, w - 1],
            [0, -1, h - 1],
            [0, 0, 1]
        ], dtype=float)

        return rotacionada, matriz

    if math.isclose(angulo, 270, abs_tol=1e-7):

        rotacionada = cv2.rotate(
            imagem,
            cv2.ROTATE_90_CLOCKWISE
        )

        matriz = np.array([
            [0, -1, h - 1],
            [1, 0, 0],
            [0, 0, 1]
        ], dtype=float)

        return rotacionada, matriz

    # Rotacoes nao ortogonais.

    matriz = cv2.getRotationMatrix2D(
        ((w - 1) / 2, (h - 1) / 2),
        angulo,
        1.0
    )

    cantos = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=float)

    transformados = np.round(
        cantos @ matriz[:, :2].T
        + matriz[:, 2],
        8
    )

    minimo = np.floor(
        transformados.min(axis=0)
    )

    maximo = np.ceil(
        transformados.max(axis=0)
    )

    matriz[:, 2] -= minimo

    tamanho = (
        maximo - minimo + 1
    ).astype(int)

    nova_largura = max(1, int(tamanho[0]))
    nova_altura = max(1, int(tamanho[1]))

    rotacionada = cv2.warpAffine(
        imagem,
        matriz,
        (nova_largura, nova_altura),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    matriz_3x3 = np.vstack([
        matriz,
        [0, 0, 1]
    ])

    return rotacionada, matriz_3x3


# ================================================================
# 10. TRANSFORMACOES DE COORDENADAS
# ================================================================

def matriz_recorte(box):

    x1, y1, _, _ = box

    return np.array([
        [1.0, 0.0, -x1],
        [0.0, 1.0, -y1],
        [0.0, 0.0, 1.0]
    ])


def transformar_ponto(ponto, matriz):

    matriz = np.asarray(
        matriz,
        dtype=float
    )

    vetor = np.array([
        ponto[0],
        ponto[1],
        1.0
    ])

    resultado = matriz @ vetor

    if abs(resultado[2]) < 1e-12:

        raise RuntimeError(
            "Transformacao com denominador nulo."
        )

    return [
        float(resultado[0] / resultado[2]),
        float(resultado[1] / resultado[2])
    ]


def poligono_valido(box, matriz):

    # Regiao correspondente ao conteudo original.
    # Ajuda a identificar bordas artificiais de rotacao.

    x1, y1, x2, y2 = box

    cantos = [
        [x1 - 0.5, y1 - 0.5],
        [x2 - 0.5, y1 - 0.5],
        [x2 - 0.5, y2 - 0.5],
        [x1 - 0.5, y2 - 0.5]
    ]

    return [
        transformar_ponto(ponto, matriz)
        for ponto in cantos
    ]


def salvar_variante(
    pasta,
    nome,
    imagem,
    matriz,
    box_origem,
    tratamento
):

    caminho = pasta / f"{nome}.png"

    matriz = np.asarray(
        matriz,
        dtype=float
    )

    if matriz.shape != (3, 3):

        raise ValueError(
            "Matriz de transformacao deve ser 3x3."
        )

    if not np.isfinite(matriz).all():

        raise ValueError(
            "Matriz com valores nao finitos."
        )

    inversa = np.linalg.inv(matriz)

    if not np.allclose(
        inversa @ matriz,
        np.eye(3),
        atol=1e-7,
        rtol=0
    ):

        raise RuntimeError(
            "Transformacao geometrica inconsistente."
        )

    salvar_imagem(
        caminho,
        imagem
    )

    return {
        "variante": nome,
        "tratamento": tratamento,
        "arquivo": str(caminho),
        "largura": int(imagem.shape[1]),
        "altura": int(imagem.shape[0]),
        "matriz_imagem_para_roi": matriz.tolist(),
        "matriz_roi_para_imagem": inversa.tolist(),
        "poligono_valido_roi": poligono_valido(
            box_origem,
            matriz
        )
    }


# ================================================================
# 11. TECNICAS DE PRE-PROCESSAMENTO
# ================================================================

def aplicar_clahe(cinza):

    clahe = cv2.createCLAHE(
        clipLimit=PARAMETROS["clahe_clip_limit"],
        tileGridSize=tuple(
            PARAMETROS["clahe_grid"]
        )
    )

    return clahe.apply(cinza)


def aplicar_gamma(imagem, gamma):

    tabela = np.array([
        255 * (i / 255.0) ** gamma
        for i in range(256)
    ]).clip(0, 255).astype(np.uint8)

    return cv2.LUT(imagem, tabela)


def aplicar_sharpening(cinza):

    suavizada = cv2.GaussianBlur(
        cinza,
        (0, 0),
        1.0
    )

    return cv2.addWeighted(
        cinza,
        1.5,
        suavizada,
        -0.5,
        0
    )


def aplicar_otsu(cinza):

    _, resultado = cv2.threshold(
        cinza,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return resultado


def aplicar_threshold_adaptativo(cinza):

    bloco = min(
        31,
        min(cinza.shape[:2])
    )

    if bloco % 2 == 0:
        bloco -= 1

    if bloco < 3:
        return None

    return cv2.adaptiveThreshold(
        cinza,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        bloco,
        5
    )


def mascara_vermelho_hsv(imagem):

    if imagem.ndim != 3:
        return None

    hsv = cv2.cvtColor(
        imagem,
        cv2.COLOR_BGR2HSV
    )

    mascara1 = cv2.inRange(
        hsv,
        (0, 55, 40),
        (12, 255, 255)
    )

    mascara2 = cv2.inRange(
        hsv,
        (165, 55, 40),
        (179, 255, 255)
    )

    return cv2.bitwise_or(
        mascara1,
        mascara2
    )


def ampliar_para_ocr(imagem):

    h, w = imagem.shape[:2]

    fator = min(
        PARAMETROS["ampliacao_maxima"],
        max(
            1.0,
            PARAMETROS["dimensao_minima_ocr"]
            / min(h, w)
        ),
        max(
            1.0,
            PARAMETROS["dimensao_maxima_ampliada"]
            / max(h, w)
        )
    )

    if fator <= 1.05:
        return None, None

    nw = max(1, round(w * fator))
    nh = max(1, round(h * fator))

    ampliada = cv2.resize(
        imagem,
        (nw, nh),
        interpolation=cv2.INTER_CUBIC
    )

    sx = nw / w
    sy = nh / h

    matriz = np.array([
        [sx, 0, (sx - 1) / 2],
        [0, sy, (sy - 1) / 2],
        [0, 0, 1]
    ], dtype=float)

    return ampliada, matriz


# ================================================================
# 12. PREPARAR VARIANTES PARA OCR
# ================================================================

def preparar_variantes_ocr(
    imagem,
    pasta,
    matriz,
    box_origem,
    modo,
    finalidade,
    prefixo="",
    reduzido=False
):

    variantes = []

    def registrar(
        nome,
        img,
        tratamento,
        transformacao=None
    ):

        if img is None:
            return

        m = (
            matriz
            if transformacao is None
            else transformacao
        )

        variantes.append(
            salvar_variante(
                pasta,
                prefixo + nome,
                img,
                m,
                box_origem,
                tratamento
            )
        )

    cinza = converter_cinza(imagem)
    clahe = aplicar_clahe(cinza)

    registrar(
        "cinza",
        cinza,
        "GRAYSCALE"
    )

    registrar(
        "clahe",
        clahe,
        "CLAHE"
    )

    ampliada, matriz_ampliacao = (
        ampliar_para_ocr(clahe)
    )

    if ampliada is not None:

        registrar(
            "clahe_ampliada",
            ampliada,
            "CLAHE_BICUBICA",
            matriz_ampliacao @ matriz
        )

    if modo == "rapido":
        return variantes

    registrar(
        "otsu",
        aplicar_otsu(clahe),
        "CLAHE_OTSU"
    )

    # Limita tratamentos das grandes ROIs
    # alternativas no modo completo.

    if reduzido and modo == "completo":
        return variantes

    registrar(
        "threshold_adaptativo",
        aplicar_threshold_adaptativo(clahe),
        "CLAHE_THRESHOLD_ADAPTATIVO"
    )

    registrar(
        "gamma_claro",
        aplicar_gamma(
            cinza,
            PARAMETROS["gamma_claro"]
        ),
        "GAMMA_CLARO"
    )

    registrar(
        "sharpening",
        aplicar_sharpening(clahe),
        "CLAHE_SHARPENING"
    )

    if finalidade in [
        "OCR_METRICO",
        "OCR_FALLBACK"
    ]:

        registrar(
            "hsv_vermelho",
            mascara_vermelho_hsv(imagem),
            "HSV_MASCARA_VERMELHO"
        )

    if modo == "experimental":

        registrar(
            "gamma_escuro",
            aplicar_gamma(
                cinza,
                PARAMETROS["gamma_escuro"]
            ),
            "GAMMA_ESCURO"
        )

        registrar(
            "otsu_invertido",
            cv2.bitwise_not(
                aplicar_otsu(clahe)
            ),
            "CLAHE_OTSU_INVERTIDO"
        )

        registrar(
            "clahe_sharpening_otsu",
            aplicar_otsu(
                aplicar_sharpening(clahe)
            ),
            "CLAHE_SHARPENING_OTSU"
        )

    return variantes


# ================================================================
# 13. CRIAR ROI COM RASTREABILIDADE
# ================================================================

def criar_roi(
    imagem,
    nome_imagem,
    tipo,
    id_roi,
    box,
    ids_objetos,
    saida,
    modo,
    finalidade,
    eixo=None,
    metadados=None
):

    h, w = imagem.shape[:2]

    box = limitar_box(box, w, h)

    recorte = recortar(imagem, box)

    pasta = (
        saida
        / "rois"
        / tipo
        / nome_seguro(Path(nome_imagem).stem)
        / nome_seguro(id_roi)
    )

    matriz_original = matriz_recorte(box)

    variantes = [
        salvar_variante(
            pasta,
            "original",
            recorte,
            matriz_original,
            box,
            "SEM_FILTRO"
        )
    ]

    finalidade_ocr = finalidade in [
        "OCR_METRICO",
        "OCR_CENTIMETRICO",
        "OCR_FALLBACK"
    ]

    reduzido = (
        finalidade == "OCR_FALLBACK"
    )

    alinhadas = []

    # O eixo nao determina automaticamente
    # o topo e a base fisica da regua.

    if eixo_confiavel(eixo):

        correcao = eixo["angulo"] - 90

        orientacoes = [
            ("alinhada_A", correcao),
            ("alinhada_B", correcao + 180)
        ]

        for nome, angulo in orientacoes:

            rotacionada, matriz_rotacao = (
                rotacionar_sem_cortar(
                    recorte,
                    angulo
                )
            )

            matriz_total = (
                matriz_rotacao @ matriz_original
            )

            variantes.append(
                salvar_variante(
                    pasta,
                    nome,
                    rotacionada,
                    matriz_total,
                    box,
                    "ALINHAMENTO_CANDIDATO"
                )
            )

            alinhadas.append((
                nome,
                rotacionada,
                matriz_total
            ))

    if finalidade_ocr:

        variantes.extend(
            preparar_variantes_ocr(
                recorte,
                pasta,
                matriz_original,
                box,
                modo,
                finalidade,
                reduzido=reduzido
            )
        )

        # Combina alinhamento e pre-processamento.

        for nome, rotacionada, matriz_total in alinhadas:

            if modo == "experimental":

                variantes.extend(
                    preparar_variantes_ocr(
                        rotacionada,
                        pasta,
                        matriz_total,
                        box,
                        modo,
                        finalidade,
                        prefixo=nome + "_"
                    )
                )

            else:

                clahe = aplicar_clahe(
                    converter_cinza(rotacionada)
                )

                variantes.append(
                    salvar_variante(
                        pasta,
                        nome + "_clahe",
                        clahe,
                        matriz_total,
                        box,
                        "ALINHAMENTO_CLAHE"
                    )
                )

                if modo == "completo":

                    variantes.append(
                        salvar_variante(
                            pasta,
                            nome + "_otsu",
                            aplicar_otsu(clahe),
                            matriz_total,
                            box,
                            "ALINHAMENTO_CLAHE_OTSU"
                        )
                    )

        gerar_ortogonais = (
            modo == "experimental"
            or (
                modo == "completo"
                and (
                    finalidade == "OCR_METRICO"
                    or not eixo_confiavel(eixo)
                )
            )
        )

        if gerar_ortogonais:

            for angulo in [90, 180, 270]:

                rotacionada, matriz_rotacao = (
                    rotacionar_sem_cortar(
                        recorte,
                        angulo
                    )
                )

                matriz_total = (
                    matriz_rotacao @ matriz_original
                )

                variantes.append(
                    salvar_variante(
                        pasta,
                        f"ocr_rotacao_{angulo}",
                        rotacionada,
                        matriz_total,
                        box,
                        f"ROTACAO_{angulo}"
                    )
                )

                if modo == "experimental":

                    clahe = aplicar_clahe(
                        converter_cinza(rotacionada)
                    )

                    variantes.append(
                        salvar_variante(
                            pasta,
                            f"ocr_rotacao_{angulo}_clahe",
                            clahe,
                            matriz_total,
                            box,
                            f"ROTACAO_{angulo}_CLAHE"
                        )
                    )

    return {
        "imagem": nome_imagem,
        "tipo": tipo,
        "finalidade": finalidade,
        "id_roi": str(id_roi),
        "ids_objetos": [
            str(i)
            for i in ids_objetos
        ],
        "box": box,
        "arquivo_original": variantes[0]["arquivo"],
        "qualidade": avaliar_qualidade(recorte),
        "eixo": eixo,
        "variantes": variantes,
        "metadados": metadados or {},
        "status": "CANDIDATA_NAO_VALIDADA"
    }


# ================================================================
# 14. PROJECOES GEOMETRICAS
# ================================================================

def intervalo_projetado(box, vetor):

    x1, y1, x2, y2 = box

    cantos = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2]
    ], dtype=float)

    projecoes = cantos @ vetor

    return (
        float(projecoes.min()),
        float(projecoes.max())
    )


def vetores_eixo(angulo):

    angulo = math.radians(angulo)

    longitudinal = np.array([
        math.cos(angulo),
        math.sin(angulo)
    ])

    transversal = np.array([
        -longitudinal[1],
        longitudinal[0]
    ])

    return longitudinal, transversal


def eixo_auxiliar_box(box):

    w, h = dimensoes(box)

    return 0.0 if w > h else 90.0


def regua_horizontal(box, eixo=None):

    if eixo_confiavel(eixo):

        return abs(
            math.cos(
                math.radians(eixo["angulo"])
            )
        ) > 0.707

    w, h = dimensoes(box)

    return w > h


# ================================================================
# 15. ASSOCIACAO NUMERO X REGUA
# ================================================================

def associar_numero_geometricamente(
    numero,
    reguas,
    eixos
):

    candidatos = []

    candidatos25 = extrair_ids_candidatos(numero)

    if numero.get("id_regua"):
        candidatos25.add(numero["id_regua"])

    for regua in reguas:

        id_regua = regua["id_objeto"]

        eixo = eixos[id_regua]

        confiavel = eixo_confiavel(eixo)

        angulo = (
            eixo["angulo"]
            if confiavel
            else eixo_auxiliar_box(regua["box"])
        )

        longitudinal, transversal = (
            vetores_eixo(angulo)
        )

        r1, r2 = intervalo_projetado(
            regua["box"],
            longitudinal
        )

        n1, n2 = intervalo_projetado(
            numero["box"],
            longitudinal
        )

        t1, t2 = intervalo_projetado(
            regua["box"],
            transversal
        )

        centro_numero = float(
            centro(numero["box"]) @ transversal
        )

        comprimento = max(r2 - r1, 1.0)

        largura_regua = max(t2 - t1, 1.0)

        dist_longitudinal = (
            max(r1 - n2, n1 - r2, 0)
            / comprimento
        )

        dist_lateral = (
            max(
                t1 - centro_numero,
                centro_numero - t2,
                0
            )
            / largura_regua
        )

        limite_longitudinal = PARAMETROS[
            "distancia_longitudinal_maxima"
        ]

        limite_lateral = PARAMETROS[
            "distancia_lateral_maxima"
        ]

        dentro_limites = (
            dist_longitudinal <= limite_longitudinal
            and dist_lateral <= limite_lateral
        )

        era_candidato25 = id_regua in candidatos25

        if not dentro_limites and not era_candidato25:
            continue

        score = (
            0.70 * max(
                0,
                1 - dist_longitudinal
                / limite_longitudinal
            )
            +
            0.30 * max(
                0,
                1 - dist_lateral
                / limite_lateral
            )
        )

        alertas = []

        suporte_n = numero.get("id_suporte", "")
        suporte_r = regua.get("id_suporte", "")

        conflito_suportes = (
            bool(suporte_n)
            and bool(suporte_r)
            and suporte_n != suporte_r
        )

        if conflito_suportes:

            score -= PARAMETROS[
                "penalidade_suportes_diferentes"
            ]

            alertas.append(
                "CONFLITO_SUPORTES_SCRIPT25"
            )

        if not confiavel:

            score -= PARAMETROS[
                "penalidade_eixo_indeterminado"
            ]

            alertas.append(
                "EIXO_AUXILIAR_NAO_VALIDADO"
            )

        if not dentro_limites:

            score *= 0.50

            alertas.append(
                "FORA_LIMIARES_GEOMETRICOS"
            )

        score = float(
            np.clip(score, 0, 1)
        )

        candidatos.append({
            "id_regua": id_regua,
            "id_suporte": suporte_r,
            "score_geometrico": round(score, 6),
            "distancia_longitudinal": round(
                dist_longitudinal,
                6
            ),
            "distancia_lateral": round(
                dist_lateral,
                6
            ),
            "eixo_confiavel": bool(confiavel),
            "dentro_limites": bool(dentro_limites),
            "candidato_script25": bool(era_candidato25),
            "conflito_suportes": bool(conflito_suportes),
            "alertas": alertas
        })

    candidatos.sort(
        key=lambda c: (
            -c["score_geometrico"],
            c["id_regua"]
        )
    )

    if not candidatos:

        status = "SEM_EVIDENCIA_GEOMETRICA"

    elif (
        candidatos[0]["score_geometrico"]
        < PARAMETROS["score_associacao_fraca"]
    ):

        status = "ASSOCIACAO_FRACA"

    elif (
        len(candidatos) > 1
        and
        candidatos[0]["score_geometrico"]
        - candidatos[1]["score_geometrico"]
        < PARAMETROS["diferenca_associacao_ambigua"]
    ):

        status = "AMBIGUA"

    elif candidatos[0]["alertas"]:

        status = "CANDIDATA_COM_ALERTAS"

    else:

        status = "CANDIDATA_NAO_VALIDADA"

    return status, candidatos


# ================================================================
# 16. HIPOTESES DE NUMEROS FRAGMENTADOS
# ================================================================

def investigar_uniao(numero_a, numero_b):

    a = numero_a["box"]
    b = numero_b["box"]

    wa, ha = dimensoes(a)
    wb, hb = dimensoes(b)

    if min(wa, ha, wb, hb) <= 0:
        return None

    if iou(a, b) >= 0.60:
        return None

    distancia_x = max(
        a[0] - b[2],
        b[0] - a[2],
        0
    )

    distancia_y = max(
        a[1] - b[3],
        b[1] - a[3],
        0
    )

    sobreposicao_x = max(
        0,
        min(a[2], b[2]) - max(a[0], b[0])
    )

    sobreposicao_y = max(
        0,
        min(a[3], b[3]) - max(a[1], b[1])
    )

    sobreposicao_minima = PARAMETROS[
        "uniao_sobreposicao_minima"
    ]

    proporcao_minima = PARAMETROS[
        "uniao_proporcao_minima"
    ]

    distancia_maxima = PARAMETROS[
        "uniao_distancia_maxima"
    ]

    horizontal = (
        sobreposicao_y / min(ha, hb)
        >= sobreposicao_minima
        and min(ha, hb) / max(ha, hb)
        >= proporcao_minima
        and distancia_x
        <= distancia_maxima * max(ha, hb)
        and sobreposicao_x / min(wa, wb)
        < 0.50
    )

    vertical = (
        sobreposicao_x / min(wa, wb)
        >= sobreposicao_minima
        and min(wa, wb) / max(wa, wb)
        >= proporcao_minima
        and distancia_y
        <= distancia_maxima * max(wa, wb)
        and sobreposicao_y / min(ha, hb)
        < 0.50
    )

    if not horizontal and not vertical:
        return None

    alertas = []

    for campo in [
        "id_suporte",
        "id_regua"
    ]:

        va = numero_a.get(campo, "")
        vb = numero_b.get(campo, "")

        if va and vb and va != vb:

            alertas.append(
                f"CONFLITO_{campo.upper()}_SCRIPT25"
            )

    return {
        "orientacao": (
            "HORIZONTAL"
            if horizontal
            else "VERTICAL"
        ),
        "alertas": alertas,
        "status": "AGUARDA_OCR"
    }


def gerar_grupos_uniao(numeros):

    grupos = []
    pares = {}

    # Hipoteses de dois objetos.

    for a, b in combinations(numeros, 2):

        hipotese = investigar_uniao(a, b)

        if hipotese is None:
            continue

        chave = frozenset([
            a["id_objeto"],
            b["id_objeto"]
        ])

        pares[chave] = hipotese

        grupos.append({
            "objetos": [a, b],
            **hipotese
        })

    # Hipoteses de tres objetos.

    for trio in combinations(numeros, 3):

        for orientacao, indice_eixo in [
            ("HORIZONTAL", 0),
            ("VERTICAL", 1)
        ]:

            ordenados = sorted(
                trio,
                key=lambda d: centro(
                    d["box"]
                )[indice_eixo]
            )

            a, b, c = ordenados

            ab = pares.get(
                frozenset([
                    a["id_objeto"],
                    b["id_objeto"]
                ])
            )

            bc = pares.get(
                frozenset([
                    b["id_objeto"],
                    c["id_objeto"]
                ])
            )

            if ab is None or bc is None:
                continue

            if not (
                ab["orientacao"]
                == bc["orientacao"]
                == orientacao
            ):
                continue

            grupos.append({
                "objetos": ordenados,
                "orientacao": orientacao,
                "alertas": sorted(
                    set(
                        ab["alertas"] + bc["alertas"]
                    )
                ),
                "status": "AGUARDA_OCR"
            })

            break

    return grupos


# ================================================================
# 17. REGIOES ALTERNATIVAS PARA BUSCA DE NUMEROS
# ================================================================

def gerar_faixas_busca(box, eixo):

    x1, y1, x2, y2 = box

    w, h = dimensoes(box)

    if regua_horizontal(box, eixo):

        return [
            (
                "SUPERIOR_IMAGEM",
                [
                    x1,
                    y1 - 0.75 * h,
                    x2,
                    y1 + 0.25 * h
                ]
            ),
            (
                "INFERIOR_IMAGEM",
                [
                    x1,
                    y2 - 0.25 * h,
                    x2,
                    y2 + 0.75 * h
                ]
            ),
            (
                "EXTREMIDADE_A",
                [
                    x1 - 0.25 * w,
                    y1 - 0.50 * h,
                    x1 + 0.25 * w,
                    y2 + 0.50 * h
                ]
            ),
            (
                "EXTREMIDADE_B",
                [
                    x2 - 0.25 * w,
                    y1 - 0.50 * h,
                    x2 + 0.25 * w,
                    y2 + 0.50 * h
                ]
            )
        ]

    return [
        (
            "ESQUERDA_IMAGEM",
            [
                x1 - 0.75 * w,
                y1,
                x1 + 0.25 * w,
                y2
            ]
        ),
        (
            "DIREITA_IMAGEM",
            [
                x2 - 0.25 * w,
                y1,
                x2 + 0.75 * w,
                y2
            ]
        ),
        (
            "EXTREMIDADE_A",
            [
                x1 - 0.50 * w,
                y1 - 0.25 * h,
                x2 + 0.50 * w,
                y1 + 0.25 * h
            ]
        ),
        (
            "EXTREMIDADE_B",
            [
                x1 - 0.50 * w,
                y2 - 0.25 * h,
                x2 + 0.50 * w,
                y2 + 0.25 * h
            ]
        )
    ]


# ================================================================
# 18. CONTEXTO PARA LINHA D'AGUA
# ================================================================

def expandir_contexto_agua(
    box,
    largura,
    altura,
    eixo=None
):

    if regua_horizontal(box, eixo):

        mx = PARAMETROS[
            "margem_agua_longitudinal"
        ]

        my = PARAMETROS[
            "margem_agua_transversal"
        ]

    else:

        mx = PARAMETROS[
            "margem_agua_transversal"
        ]

        my = PARAMETROS[
            "margem_agua_longitudinal"
        ]

    return expandir_box(
        box,
        largura,
        altura,
        mx,
        my,
        minimo_px=8
    )


def criar_box_linha_agua(
    regua,
    suportes,
    largura,
    altura,
    eixo
):

    boxes = [regua["box"]]

    ids_candidatos = extrair_ids_candidatos(regua)

    if regua.get("id_suporte"):
        ids_candidatos.add(regua["id_suporte"])

    usados = []

    for suporte in suportes:

        id_suporte = suporte["id_objeto"]

        box_suporte = expandir_box(
            suporte["box"],
            largura,
            altura,
            0.20,
            0.20
        )

        sobreposicao = cobertura(
            regua["box"],
            box_suporte
        )

        if (
            id_suporte in ids_candidatos
            or sobreposicao >= 0.50
        ):

            boxes.append(suporte["box"])
            usados.append(id_suporte)

    box_unificado = unir_boxes(boxes)

    box_final = expandir_contexto_agua(
        box_unificado,
        largura,
        altura,
        eixo
    )

    return box_final, usados


# ================================================================
# 19. VISUALIZACOES
# ================================================================

def gerar_visualizacao(
    imagem,
    nome_imagem,
    deteccoes,
    rois,
    eixos,
    saida
):

    painel = imagem.copy()

    h, w = painel.shape[:2]

    escala = min(
        1.0,
        1600 / max(h, w)
    )

    if escala < 1.0:

        painel = cv2.resize(
            painel,
            (
                max(1, round(w * escala)),
                max(1, round(h * escala))
            ),
            interpolation=cv2.INTER_AREA
        )

    sx = painel.shape[1] / w
    sy = painel.shape[0] / h

    def ponto(x, y):

        return (
            int(round(x * sx)),
            int(round(y * sy))
        )

    # Laranja: contexto de busca da linha d'agua.

    for roi in rois:

        if roi["finalidade"] != "LINHA_AGUA":
            continue

        x1, y1, x2, y2 = roi["box"]

        cv2.rectangle(
            painel,
            ponto(x1, y1),
            ponto(x2 - 1, y2 - 1),
            (0, 165, 255),
            2
        )

    # Caixas de deteccao do Script 25.

    for det in deteccoes:

        x1, y1, x2, y2 = det["box"]

        cor = CORES[det["classe_id"]]

        cv2.rectangle(
            painel,
            ponto(x1, y1),
            ponto(x2, y2),
            cor,
            2
        )

        texto = (
            f"{det['id_objeto']} "
            f"{det['classe']}"
        )

        px, py = ponto(x1, y1)

        cv2.putText(
            painel,
            texto,
            (px, max(15, py - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            cor,
            1,
            cv2.LINE_AA
        )

        if det["classe_id"] != 1:
            continue

        eixo = eixos[det["id_objeto"]]

        if not eixo_confiavel(eixo):
            continue

        longitudinal, _ = vetores_eixo(
            eixo["angulo"]
        )

        c = centro(det["box"])

        comprimento = (
            max(dimensoes(det["box"])) * 0.40
        )

        a = c - longitudinal * comprimento
        b = c + longitudinal * comprimento

        # Magenta: eixo longitudinal candidato.

        cv2.line(
            painel,
            ponto(*a),
            ponto(*b),
            (255, 0, 255),
            2
        )

    caminho = (
        saida
        / "visualizacoes"
        / f"{nome_seguro(Path(nome_imagem).stem)}.png"
    )

    salvar_imagem(caminho, painel)

    return str(caminho)


def criar_miniatura(
    imagem,
    titulo,
    largura=300,
    altura=260
):

    if imagem.ndim == 2:

        imagem = cv2.cvtColor(
            imagem,
            cv2.COLOR_GRAY2BGR
        )

    painel = np.full(
        (altura, largura, 3),
        32,
        dtype=np.uint8
    )

    h, w = imagem.shape[:2]

    escala = min(
        (largura - 12) / w,
        (altura - 40) / h
    )

    nw = max(1, round(w * escala))
    nh = max(1, round(h * escala))

    miniatura = cv2.resize(
        imagem,
        (nw, nh),
        interpolation=(
            cv2.INTER_AREA
            if escala < 1
            else cv2.INTER_LINEAR
        )
    )

    x = (largura - nw) // 2
    y = 30 + (altura - 36 - nh) // 2

    painel[
        y:y + nh,
        x:x + nw
    ] = miniatura

    cv2.putText(
        painel,
        titulo[:43],
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (240, 240, 240),
        1,
        cv2.LINE_AA
    )

    return painel


def gerar_painel_comparativo(
    imagem,
    nome_imagem,
    rois,
    saida
):

    miniaturas = [
        criar_miniatura(
            imagem,
            "FOTOGRAFIA DE ENTRADA"
        )
    ]

    prioridades = [
        "regua_geometria",
        "ocr_numero",
        "ocr_centimetrico",
        "ocr_fallback_suporte",
        "ocr_fallback_extremidade",
        "ocr_hipotese_uniao",
        "linha_agua_regua",
        "linha_agua_suporte",
        "ocr_fallback_integral"
    ]

    for tipo in prioridades:

        roi = next(
            (
                r
                for r in rois
                if r["tipo"] == tipo
            ),
            None
        )

        if roi is None:
            continue

        original = ler_imagem(
            roi["arquivo_original"]
        )

        miniaturas.append(
            criar_miniatura(
                original,
                f"{tipo} {roi['id_roi']}"
            )
        )

        if tipo in [
            "regua_geometria",
            "ocr_numero",
            "ocr_centimetrico"
        ]:

            alternativa = next(
                (
                    v
                    for v in roi["variantes"]
                    if v["variante"] == "alinhada_A"
                ),
                None
            )

            if alternativa is None:

                alternativa = next(
                    (
                        v
                        for v in roi["variantes"]
                        if v["variante"] == "clahe"
                    ),
                    None
                )

            if alternativa is not None:

                img = ler_imagem(
                    alternativa["arquivo"]
                )

                miniaturas.append(
                    criar_miniatura(
                        img,
                        (
                            roi["id_roi"]
                            + " "
                            + alternativa["variante"]
                        )
                    )
                )

    colunas = 3

    while len(miniaturas) % colunas != 0:

        miniaturas.append(
            np.full(
                (260, 300, 3),
                32,
                dtype=np.uint8
            )
        )

    linhas = [
        np.hstack(
            miniaturas[i:i + colunas]
        )
        for i in range(
            0,
            len(miniaturas),
            colunas
        )
    ]

    painel = np.vstack(linhas)

    caminho = (
        saida
        / "paineis_comparativos"
        / f"{nome_seguro(Path(nome_imagem).stem)}.png"
    )

    salvar_imagem(caminho, painel)

    return str(caminho)


# ================================================================
# 20. PROCESSAR UMA FOTOGRAFIA
# ================================================================

def processar_imagem(
    registro,
    saida,
    modo
):

    inicio = time.perf_counter()

    nome_imagem = registro["imagem"]

    caminho = resolver_caminho_imagem(
        registro["caminho_imagem"]
    )

    imagem = ler_imagem(caminho)

    altura, largura = imagem.shape[:2]

    if (
        largura != int(registro["largura"])
        or altura != int(registro["altura"])
    ):

        raise RuntimeError(
            "Dimensoes diferentes da fotografia "
            "utilizada no Script 25."
        )

    deteccoes = normalizar_deteccoes(
        registro["deteccoes_finais"],
        largura,
        altura
    )

    suportes = [
        d for d in deteccoes
        if d["classe_id"] == 0
    ]

    reguas = [
        d for d in deteccoes
        if d["classe_id"] == 1
    ]

    numeros = [
        d for d in deteccoes
        if d["classe_id"] == 2
    ]

    rois = []
    eixos = {}
    segmentos = []
    associacoes = []
    hipoteses_uniao = []

    def adicionar_roi(
        tipo,
        id_roi,
        box,
        ids_objetos,
        finalidade,
        eixo=None,
        metadados=None
    ):

        roi = criar_roi(
            imagem=imagem,
            nome_imagem=nome_imagem,
            tipo=tipo,
            id_roi=id_roi,
            box=box,
            ids_objetos=ids_objetos,
            saida=saida,
            modo=modo,
            finalidade=finalidade,
            eixo=eixo,
            metadados=metadados
        )

        rois.append(roi)

        return roi

    # ------------------------------------------------------------
    # 20.1. Estimar os eixos.
    # ------------------------------------------------------------

    for regua in reguas:

        identificador = regua["id_objeto"]

        eixos[identificador] = estimar_eixo_regua(
            imagem,
            regua["box"]
        )

    # ------------------------------------------------------------
    # 20.2. Registrar segmentos candidatos.
    # ------------------------------------------------------------

    for regua in reguas:

        identificador = regua["id_objeto"]

        segmentos.append({
            "imagem": nome_imagem,
            "id_segmento_candidato": identificador,
            "id_regua": identificador,
            "id_suporte_script25": regua["id_suporte"],
            "box": regua["box"],
            "eixo": eixos[identificador],
            "limites_metricos": "NAO_IDENTIFICADOS",
            "quantidade_segmentos_fisicos": None,
            "identificador_metrico": None,
            "contato_com_agua": "INDETERMINADO",
            "status": "REGIAO_CANDIDATA"
        })

    # ------------------------------------------------------------
    # 20.3. Regioes alternativas dos suportes.
    # ------------------------------------------------------------

    for suporte in suportes:

        identificador = suporte["id_objeto"]

        box = expandir_box(
            suporte["box"],
            largura,
            altura,
            0.25,
            0.20,
            minimo_px=4
        )

        adicionar_roi(
            "ocr_fallback_suporte",
            identificador,
            box,
            [identificador],
            "OCR_FALLBACK"
        )

        box_agua = expandir_contexto_agua(
            suporte["box"],
            largura,
            altura
        )

        adicionar_roi(
            "linha_agua_suporte",
            identificador,
            box_agua,
            [identificador],
            "LINHA_AGUA"
        )

    # ------------------------------------------------------------
    # 20.4. Geometria e escala centimetrica.
    # ------------------------------------------------------------

    for regua in reguas:

        identificador = regua["id_objeto"]

        eixo = eixos[identificador]

        margem = PARAMETROS["margem_regua"]

        box = expandir_box(
            regua["box"],
            largura,
            altura,
            margem,
            margem
        )

        adicionar_roi(
            "regua_geometria",
            identificador,
            box,
            [identificador],
            "GEOMETRIA",
            eixo=eixo
        )

        adicionar_roi(
            "ocr_centimetrico",
            identificador,
            box,
            [identificador],
            "OCR_CENTIMETRICO",
            eixo=eixo,
            metadados={
                "escala_cm": "NAO_RECONHECIDA",
                "segmento_completo": "NAO_VERIFICADO"
            }
        )

        horizontal = regua_horizontal(
            regua["box"],
            eixo
        )

        mx, my = (
            (0.25, 0.75)
            if horizontal
            else (0.75, 0.25)
        )

        box_fallback = expandir_box(
            regua["box"],
            largura,
            altura,
            mx,
            my,
            minimo_px=4
        )

        adicionar_roi(
            "ocr_fallback_regua",
            identificador,
            box_fallback,
            [identificador],
            "OCR_FALLBACK",
            eixo=eixo
        )

        faixas = gerar_faixas_busca(
            regua["box"],
            eixo
        )

        boxes_usados = set()

        for indice, (nome_faixa, faixa) in enumerate(
            faixas,
            start=1
        ):

            try:

                box_faixa = expandir_box(
                    faixa,
                    largura,
                    altura,
                    0.05,
                    0.05,
                    minimo_px=2
                )

            except ValueError:
                continue

            chave = tuple(box_faixa)

            if chave in boxes_usados:
                continue

            boxes_usados.add(chave)

            tipo = (
                "ocr_fallback_extremidade"
                if nome_faixa.startswith("EXTREMIDADE")
                else "ocr_fallback_lateral"
            )

            adicionar_roi(
                tipo,
                f"{identificador}_F{indice}",
                box_faixa,
                [identificador],
                "OCR_FALLBACK",
                metadados={
                    "regiao_busca": nome_faixa,
                    "topo_fisico": "INDETERMINADO"
                }
            )

        # Contexto ampliado para linha d'agua.

        box_agua, ids_suportes = (
            criar_box_linha_agua(
                regua,
                suportes,
                largura,
                altura,
                eixo
            )
        )

        adicionar_roi(
            "linha_agua_regua",
            identificador,
            box_agua,
            [identificador] + ids_suportes,
            "LINHA_AGUA",
            metadados={
                "linha_agua": "NAO_AVALIADA",
                "contato_com_agua": "INDETERMINADO"
            }
        )

        # Contexto local independente do suporte.

        box_local = expandir_contexto_agua(
            regua["box"],
            largura,
            altura,
            eixo
        )

        if box_local != box_agua:

            adicionar_roi(
                "linha_agua_regua_local",
                identificador,
                box_local,
                [identificador],
                "LINHA_AGUA"
            )

    # ------------------------------------------------------------
    # 20.5. Numeros metricos e associacoes.
    # ------------------------------------------------------------

    for numero in numeros:

        identificador = numero["id_objeto"]

        status, candidatos = (
            associar_numero_geometricamente(
                numero,
                reguas,
                eixos
            )
        )

        associacoes.append({
            "imagem": nome_imagem,
            "id_numero": identificador,
            "id_regua_script25": numero["id_regua"],
            "id_suporte_script25": numero["id_suporte"],
            "status": status,
            "candidatos": candidatos
        })

        eixo_numero = None

        if (
            status == "CANDIDATA_NAO_VALIDADA"
            and candidatos
        ):

            eixo_numero = eixos.get(
                candidatos[0]["id_regua"]
            )

        margem = PARAMETROS["margem_numero"]

        box = expandir_box(
            numero["box"],
            largura,
            altura,
            margem,
            margem
        )

        adicionar_roi(
            "ocr_numero",
            identificador,
            box,
            [identificador],
            "OCR_METRICO",
            eixo=eixo_numero,
            metadados={
                "texto_reconhecido": None,
                "valor_metrico": None,
                "convencao": "NAO_IDENTIFICADA",
                "status_associacao": status
            }
        )

    # ------------------------------------------------------------
    # 20.6. Hipoteses de uniao.
    # ------------------------------------------------------------

    grupos = gerar_grupos_uniao(numeros)

    for grupo in grupos:

        objetos = grupo["objetos"]

        ids = sorted(
            d["id_objeto"]
            for d in objetos
        )

        id_hipotese = "_".join(ids)

        box_unificado = unir_boxes([
            d["box"]
            for d in objetos
        ])

        box_unificado = expandir_box(
            box_unificado,
            largura,
            altura,
            0.15,
            0.15
        )

        roi = adicionar_roi(
            "ocr_hipotese_uniao",
            id_hipotese,
            box_unificado,
            ids,
            "OCR_METRICO",
            metadados={
                "orientacao": grupo["orientacao"],
                "alertas": grupo["alertas"],
                "uniao_confirmada": False
            }
        )

        hipoteses_uniao.append({
            "imagem": nome_imagem,
            "id_hipotese": id_hipotese,
            "id_numero_a": ids[0],
            "id_numero_b": ids[1],
            "ids_numeros": ids,
            "quantidade_objetos": len(ids),
            "orientacao": grupo["orientacao"],
            "alertas": grupo["alertas"],
            "arquivo": roi["arquivo_original"],
            "status": "AGUARDA_OCR"
        })

    # ------------------------------------------------------------
    # 20.7. Fallback integral.
    # ------------------------------------------------------------

    if not suportes and not reguas:

        box_integral = [
            0,
            0,
            largura,
            altura
        ]

        adicionar_roi(
            "ocr_fallback_integral",
            "IMG",
            box_integral,
            [],
            "OCR_FALLBACK"
        )

        adicionar_roi(
            "linha_agua_contexto_integral",
            "IMG",
            box_integral,
            [],
            "LINHA_AGUA"
        )

    # ------------------------------------------------------------
    # 20.8. Alertas da fotografia.
    # ------------------------------------------------------------

    alertas_imagem = []

    if not suportes:

        alertas_imagem.append(
            "SEM_SUPORTE_DETECTADO"
        )

    if not reguas:

        alertas_imagem.append(
            "SEM_REGUA_DETECTADA"
        )

    if not numeros:

        alertas_imagem.append(
            "SEM_NUMERO_DETECTADO"
        )

    if any(
        not eixo_confiavel(e)
        for e in eixos.values()
    ):

        alertas_imagem.append(
            "GEOMETRIA_PARCIAL_OU_INDETERMINADA"
        )

    if any(
        a["status"] == "AMBIGUA"
        for a in associacoes
    ):

        alertas_imagem.append(
            "ASSOCIACAO_GEOMETRICA_AMBIGUA"
        )

    if any(
        a["status"] in [
            "ASSOCIACAO_FRACA",
            "SEM_EVIDENCIA_GEOMETRICA",
            "CANDIDATA_COM_ALERTAS"
        ]
        for a in associacoes
    ):

        alertas_imagem.append(
            "ASSOCIACAO_PARCIAL_OU_COM_ALERTAS"
        )

    reguas_com_numero = set()

    for associacao in associacoes:

        for candidato in associacao["candidatos"]:

            if (
                candidato["dentro_limites"]
                and candidato["score_geometrico"]
                >= PARAMETROS["score_associacao_fraca"]
            ):

                reguas_com_numero.add(
                    candidato["id_regua"]
                )

    reguas_sem_numero = [
        d["id_objeto"]
        for d in reguas
        if d["id_objeto"] not in reguas_com_numero
    ]

    if reguas_sem_numero:

        alertas_imagem.append(
            "REGUAS_SEM_NUMERO_CANDIDATO"
        )

    if not reguas:

        status_imagem = "SEM_REGUA_DETECTADA"

    elif not numeros:

        status_imagem = "AGUARDA_RECUPERACAO_NUMEROS"

    elif alertas_imagem:

        status_imagem = "PREPARADA_COM_ALERTAS"

    else:

        status_imagem = "PREPARADA_NAO_VALIDADA"

    # ------------------------------------------------------------
    # 20.9. Visualizacoes.
    # ------------------------------------------------------------

    visualizacao = gerar_visualizacao(
        imagem,
        nome_imagem,
        deteccoes,
        rois,
        eixos,
        saida
    )

    painel = gerar_painel_comparativo(
        imagem,
        nome_imagem,
        rois,
        saida
    )

    return {
        "imagem": nome_imagem,
        "caminho_imagem": str(caminho),
        "largura": int(largura),
        "altura": int(altura),

        "deteccoes_script25": registro[
            "deteccoes_finais"
        ],

        "deteccoes_trabalho": deteccoes,

        "tratamentos_script25": registro.get(
            "tratamentos",
            []
        ),

        "resultado_script25": registro.get(
            "resultado",
            {}
        ),

        "eixos": eixos,
        "segmentos_candidatos": segmentos,
        "rois": rois,
        "associacoes": associacoes,
        "hipoteses_uniao": hipoteses_uniao,

        "reguas_sem_numero_candidato": reguas_sem_numero,
        "alertas": alertas_imagem,

        "linha_agua": "NAO_AVALIADA",
        "contato_com_agua": "INDETERMINADO",

        "ocr_metrico": "NAO_EXECUTADO",
        "ocr_centimetrico": "NAO_EXECUTADO",

        "cota_cm": None,
        "status_cota": "INDETERMINADA",

        "visualizacao": visualizacao,
        "painel_comparativo": painel,
        "status": status_imagem,

        "tempo_segundos": round(
            time.perf_counter() - inicio,
            4
        )
    }


# ================================================================
# 21. EXPORTAR RESULTADOS
# ================================================================

def exportar_resultados(
    resultados,
    erros,
    saida
):

    manifesto = []
    variantes = []
    associacoes = []
    hipoteses = []
    segmentos = []
    eixos = []
    por_imagem = []

    for resultado in resultados:

        nome = resultado["imagem"]

        for roi in resultado["rois"]:

            qualidade = roi["qualidade"]

            manifesto.append({
                "imagem": nome,
                "tipo": roi["tipo"],
                "finalidade": roi["finalidade"],
                "id_roi": roi["id_roi"],
                "ids_objetos": "|".join(
                    roi["ids_objetos"]
                ),
                "box": texto_json(roi["box"]),
                "arquivo_original": roi["arquivo_original"],
                "largura": qualidade["largura"],
                "altura": qualidade["altura"],
                "nitidez": qualidade["nitidez"],
                "brilho": qualidade["brilho"],
                "contraste": qualidade["contraste"],
                "alertas": "|".join(
                    qualidade["alertas"]
                ),
                "quantidade_variantes": len(
                    roi["variantes"]
                ),
                "status": roi["status"]
            })

            for variante in roi["variantes"]:

                variantes.append({
                    "imagem": nome,
                    "tipo": roi["tipo"],
                    "finalidade": roi["finalidade"],
                    "id_roi": roi["id_roi"],
                    "box_origem": texto_json(
                        roi["box"]
                    ),
                    "variante": variante["variante"],
                    "tratamento": variante["tratamento"],
                    "arquivo": variante["arquivo"],
                    "largura": variante["largura"],
                    "altura": variante["altura"],

                    "matriz_imagem_para_roi": texto_json(
                        variante["matriz_imagem_para_roi"]
                    ),

                    "matriz_roi_para_imagem": texto_json(
                        variante["matriz_roi_para_imagem"]
                    ),

                    "poligono_valido_roi": texto_json(
                        variante["poligono_valido_roi"]
                    )
                })

        for associacao in resultado["associacoes"]:

            associacoes.append({
                **associacao,
                "candidatos": texto_json(
                    associacao["candidatos"]
                ),
                "quantidade_candidatos": len(
                    associacao["candidatos"]
                )
            })

        for hipotese in resultado["hipoteses_uniao"]:

            hipoteses.append({
                **hipotese,
                "ids_numeros": "|".join(
                    hipotese["ids_numeros"]
                ),
                "alertas": "|".join(
                    hipotese["alertas"]
                )
            })

        for segmento in resultado["segmentos_candidatos"]:

            segmentos.append({
                **segmento,
                "box": texto_json(segmento["box"]),
                "eixo": texto_json(segmento["eixo"])
            })

        for id_regua, eixo in resultado["eixos"].items():

            eixos.append({
                "imagem": nome,
                "id_regua": id_regua,
                **eixo
            })

        por_imagem.append({
            "imagem": nome,

            "quantidade_rois": len(
                resultado["rois"]
            ),

            "quantidade_variantes": sum(
                len(r["variantes"])
                for r in resultado["rois"]
            ),

            "quantidade_eixos": len(
                resultado["eixos"]
            ),

            "hipoteses_uniao": len(
                resultado["hipoteses_uniao"]
            ),

            "reguas_sem_numero_candidato": "|".join(
                resultado["reguas_sem_numero_candidato"]
            ),

            "alertas": "|".join(
                resultado["alertas"]
            ),

            "status": resultado["status"],
            "linha_agua": resultado["linha_agua"],
            "contato_com_agua": resultado["contato_com_agua"],
            "status_cota": resultado["status_cota"],
            "tempo_segundos": resultado["tempo_segundos"]
        })

    # ------------------------------------------------------------
    # 21.1. CSV das ROIs.
    # ------------------------------------------------------------

    salvar_csv(
        saida / "26_manifesto_rois.csv",
        manifesto,
        [
            "imagem",
            "tipo",
            "finalidade",
            "id_roi",
            "ids_objetos",
            "box",
            "arquivo_original",
            "largura",
            "altura",
            "nitidez",
            "brilho",
            "contraste",
            "alertas",
            "quantidade_variantes",
            "status"
        ]
    )

    # ------------------------------------------------------------
    # 21.2. CSV das variantes.
    # ------------------------------------------------------------

    salvar_csv(
        saida / "26_manifesto_variantes.csv",
        variantes,
        [
            "imagem",
            "tipo",
            "finalidade",
            "id_roi",
            "box_origem",
            "variante",
            "tratamento",
            "arquivo",
            "largura",
            "altura",
            "matriz_imagem_para_roi",
            "matriz_roi_para_imagem",
            "poligono_valido_roi"
        ]
    )

    # ------------------------------------------------------------
    # 21.3. CSV das associacoes.
    # ------------------------------------------------------------

    salvar_csv(
        saida / "26_associacoes_geometricas.csv",
        associacoes,
        [
            "imagem",
            "id_numero",
            "id_regua_script25",
            "id_suporte_script25",
            "status",
            "quantidade_candidatos",
            "candidatos"
        ]
    )

    # ------------------------------------------------------------
    # 21.4. CSV das hipoteses de uniao.
    # ------------------------------------------------------------

    salvar_csv(
        saida / "26_hipoteses_uniao.csv",
        hipoteses,
        [
            "imagem",
            "id_hipotese",
            "id_numero_a",
            "id_numero_b",
            "ids_numeros",
            "quantidade_objetos",
            "orientacao",
            "alertas",
            "arquivo",
            "status"
        ]
    )

    # ------------------------------------------------------------
    # 21.5. CSV dos segmentos candidatos.
    # ------------------------------------------------------------

    salvar_csv(
        saida / "26_segmentos_candidatos.csv",
        segmentos,
        [
            "imagem",
            "id_segmento_candidato",
            "id_regua",
            "id_suporte_script25",
            "box",
            "eixo",
            "limites_metricos",
            "quantidade_segmentos_fisicos",
            "identificador_metrico",
            "contato_com_agua",
            "status"
        ]
    )

    # ------------------------------------------------------------
    # 21.6. CSV dos eixos.
    # ------------------------------------------------------------

    salvar_csv(
        saida / "26_eixos_geometricos.csv",
        eixos,
        [
            "imagem",
            "id_regua",
            "status",
            "angulo",
            "quantidade_linhas",
            "coerencia",
            "orientacao_topo_base",
            "perspectiva"
        ]
    )

    # ------------------------------------------------------------
    # 21.7. CSV por fotografia.
    # ------------------------------------------------------------

    salvar_csv(
        saida / "26_resultados_por_imagem.csv",
        por_imagem,
        [
            "imagem",
            "quantidade_rois",
            "quantidade_variantes",
            "quantidade_eixos",
            "hipoteses_uniao",
            "reguas_sem_numero_candidato",
            "alertas",
            "status",
            "linha_agua",
            "contato_com_agua",
            "status_cota",
            "tempo_segundos"
        ]
    )

    # ------------------------------------------------------------
    # 21.8. CSV de erros.
    # ------------------------------------------------------------

    salvar_csv(
        saida / "26_erros.csv",
        erros,
        [
            "imagem",
            "erro",
            "limpeza_parcial"
        ]
    )

    # ------------------------------------------------------------
    # 21.9. Transformacoes geometricas.
    # ------------------------------------------------------------

    with open(
        saida / "26_transformacoes.jsonl",
        "w",
        encoding="utf-8"
    ) as arquivo:

        for resultado in resultados:

            for roi in resultado["rois"]:

                for variante in roi["variantes"]:

                    dados = {
                        "imagem": resultado["imagem"],
                        "tipo": roi["tipo"],
                        "id_roi": roi["id_roi"],
                        "box_origem": roi["box"],
                        **variante
                    }

                    arquivo.write(
                        texto_json(dados) + "\n"
                    )

    return {
        "manifesto": manifesto,
        "variantes": variantes,
        "associacoes": associacoes,
        "hipoteses": hipoteses,
        "segmentos": segmentos,
        "eixos": eixos,
        "por_imagem": por_imagem
    }


# ================================================================
# 22. AUTOTESTES
# ================================================================

def exigir(condicao, mensagem):

    if not condicao:

        raise AssertionError(mensagem)


def executar_autoteste():

    print("=" * 70)
    print("COTAVIS - AUTOTESTE DO SCRIPT 26")
    print(f"VERSAO: {VERSAO}")
    print("=" * 70)

    print(f"\nOpenCV: {cv2.__version__}")
    print(f"NumPy: {np.__version__}\n")

    # ------------------------------------------------------------
    # 22.1. Testar formatos de retorno do HoughLinesP.
    # ------------------------------------------------------------

    coordenadas = np.array([
        [20, 35, 22, 180],
        [40, 35, 42, 180]
    ], dtype=np.int32)

    formato_n14 = coordenadas.reshape(-1, 1, 4)

    formato_n4 = coordenadas.copy()

    formato_4 = coordenadas[0].copy()

    convertido1 = normalizar_linhas_hough(
        formato_n14
    )

    convertido2 = normalizar_linhas_hough(
        formato_n4
    )

    convertido3 = normalizar_linhas_hough(
        formato_4
    )

    exigir(
        convertido1.shape == (2, 4),
        "Falha no formato N, 1, 4."
    )

    exigir(
        convertido2.shape == (2, 4),
        "Falha no formato N, 4."
    )

    exigir(
        convertido3.shape == (1, 4),
        "Falha no formato de linha unica."
    )

    exigir(
        np.array_equal(
            convertido1,
            coordenadas
        ),
        "Coordenadas Hough alteradas."
    )

    exigir(
        np.array_equal(
            convertido2,
            coordenadas
        ),
        "Coordenadas Hough alteradas."
    )

    exigir(
        normalizar_linhas_hough(None).shape == (0, 4),
        "Falha no tratamento de Hough vazio."
    )

    exigir(
        normalizar_linhas_hough(
            np.array([], dtype=np.int32)
        ).shape == (0, 4),
        "Falha no tratamento de array vazio."
    )

    print("OK - HoughLinesP formato (N, 1, 4)")
    print("OK - HoughLinesP formato (N, 4)")
    print("OK - HoughLinesP linha unica")
    print("OK - HoughLinesP sem linhas")

    # Verifica se um formato invalido e rejeitado.

    rejeitado = False

    try:

        normalizar_linhas_hough(
            np.array([[1, 2, 3]])
        )

    except RuntimeError:

        rejeitado = True

    exigir(
        rejeitado,
        "Formato Hough invalido nao foi rejeitado."
    )

    print("OK - Validacao de formato Hough invalido")

    # ------------------------------------------------------------
    # 22.2. Testar rotacoes.
    # ------------------------------------------------------------

    imagem = np.zeros(
        (120, 80, 3),
        dtype=np.uint8
    )

    imagem[20, 10] = (
        0,
        0,
        255
    )

    ponto_original = [10, 20]

    for angulo in [
        0,
        90,
        180,
        270,
        17,
        -23
    ]:

        rotacionada, matriz = (
            rotacionar_sem_cortar(
                imagem,
                angulo
            )
        )

        ponto_rotacionado = transformar_ponto(
            ponto_original,
            matriz
        )

        recuperado = transformar_ponto(
            ponto_rotacionado,
            np.linalg.inv(matriz)
        )

        exigir(
            np.allclose(
                ponto_original,
                recuperado,
                atol=1e-6,
                rtol=0
            ),
            f"Falha matriz inversa: {angulo}"
        )

        h, w = rotacionada.shape[:2]

        for canto in [
            [0, 0],
            [79, 0],
            [79, 119],
            [0, 119]
        ]:

            x, y = transformar_ponto(
                canto,
                matriz
            )

            exigir(
                -1e-6 <= x <= w - 1 + 1e-6
                and
                -1e-6 <= y <= h - 1 + 1e-6,
                "Canto perdido na rotacao."
            )

        if angulo in [0, 90, 180, 270]:

            x, y = [
                round(v)
                for v in ponto_rotacionado
            ]

            exigir(
                np.array_equal(
                    rotacionada[y, x],
                    imagem[20, 10]
                ),
                "Falha na rotacao ortogonal."
            )

        print(
            f"OK - Rotacao {angulo} graus"
        )

    # ------------------------------------------------------------
    # 22.3. Matriz de recorte.
    # ------------------------------------------------------------

    matriz = matriz_recorte([
        5,
        10,
        30,
        40
    ])

    ponto_roi = transformar_ponto(
        [10, 20],
        matriz
    )

    exigir(
        np.allclose(ponto_roi, [5, 10]),
        "Falha na matriz de recorte."
    )

    print("OK - Matriz de recorte")

    # ------------------------------------------------------------
    # 22.4. Alinhamento longitudinal.
    # ------------------------------------------------------------

    theta = 65

    vetor, _ = vetores_eixo(theta)

    _, matriz = rotacionar_sem_cortar(
        imagem,
        theta - 90
    )

    vetor_transformado = (
        matriz[:2, :2] @ vetor
    )

    exigir(
        abs(vetor_transformado[0]) < 1e-6,
        "Falha no alinhamento vertical."
    )

    print("OK - Alinhamento longitudinal")

    # ------------------------------------------------------------
    # 22.5. Amplificacao bicubica e coordenadas.
    # ------------------------------------------------------------

    pequena = np.zeros(
        (20, 30),
        dtype=np.uint8
    )

    ampliada, matriz_ampliacao = (
        ampliar_para_ocr(pequena)
    )

    exigir(
        ampliada is not None,
        "Falha na ampliacao para OCR."
    )

    ponto = [10, 5]

    ponto_ampliado = transformar_ponto(
        ponto,
        matriz_ampliacao
    )

    ponto_recuperado = transformar_ponto(
        ponto_ampliado,
        np.linalg.inv(matriz_ampliacao)
    )

    exigir(
        np.allclose(
            ponto,
            ponto_recuperado,
            atol=1e-6,
            rtol=0
        ),
        "Falha na transformacao da ampliacao."
    )

    print("OK - Ampliacao e coordenadas inversas")

    # ------------------------------------------------------------
    # 22.6. Hough real com linhas sinteticas.
    # ------------------------------------------------------------

    imagem_linhas = np.zeros(
        (200, 100, 3),
        dtype=np.uint8
    )

    cv2.line(
        imagem_linhas,
        (30, 10),
        (30, 190),
        (255, 255, 255),
        3
    )

    cv2.line(
        imagem_linhas,
        (70, 10),
        (70, 190),
        (255, 255, 255),
        3
    )

    eixo_teste = estimar_eixo_regua(
        imagem_linhas,
        [0, 0, 100, 200]
    )

    exigir(
        eixo_teste["status"] == "EIXO_CANDIDATO",
        "Falha na estimativa de eixo sintetico."
    )

    exigir(
        abs(eixo_teste["angulo"] - 90) < 5,
        "Eixo sintetico fora da orientacao esperada."
    )

    print(
        "OK - Estimativa real de eixo pelo HoughLinesP"
    )

    # ------------------------------------------------------------
    # 22.7. Testar ausencia de evidencias geometricas.
    # ------------------------------------------------------------

    imagem_vazia = np.zeros(
        (100, 40, 3),
        dtype=np.uint8
    )

    eixo_vazio = estimar_eixo_regua(
        imagem_vazia,
        [0, 0, 40, 100]
    )

    exigir(
        eixo_vazio["status"] == "SEM_EVIDENCIA_GEOMETRICA",
        "Falha no tratamento de imagem sem linhas."
    )

    print("OK - Imagem sem evidencia geometrica")

    # ------------------------------------------------------------
    # 22.8. Processamento integral sintetico.
    # ------------------------------------------------------------

    with tempfile.TemporaryDirectory(
        prefix="cotavis26_autoteste_"
    ) as pasta_temporaria:

        pasta = Path(pasta_temporaria)

        saida = pasta / "saida"
        saida.mkdir()

        sintetica = np.full(
            (320, 240, 3),
            120,
            dtype=np.uint8
        )

        # Suporte.

        cv2.rectangle(
            sintetica,
            (75, 20),
            (165, 290),
            (40, 40, 40),
            -1
        )

        # Regua.

        cv2.rectangle(
            sintetica,
            (110, 45),
            (145, 270),
            (245, 245, 245),
            -1
        )

        # Marcacoes centimétricas sinteticas.

        for y in range(55, 265, 10):

            cv2.line(
                sintetica,
                (110, y),
                (130, y),
                (30, 30, 30),
                2
            )

        # Identificador metrico sintetico.

        cv2.putText(
            sintetica,
            "12",
            (78, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 0, 255),
            2
        )

        caminho = pasta / "teste_regua.png"

        salvar_imagem(
            caminho,
            sintetica
        )

        hash_antes = calcular_sha256(caminho)

        registro = {
            "imagem": caminho.name,
            "caminho_imagem": str(caminho),
            "largura": 240,
            "altura": 320,

            "deteccoes_finais": [
                {
                    "id_objeto": "S001",
                    "classe_id": 0,
                    "classe": "suporte_regua",
                    "box": [75, 20, 166, 291],
                    "id_suporte": "",
                    "id_regua": "",
                    "confianca": 0.90,
                    "candidatos_associacao": []
                },
                {
                    "id_objeto": "R001",
                    "classe_id": 1,
                    "classe": "regua",
                    "box": [105, 42, 151, 274],
                    "id_suporte": "S001",
                    "id_regua": "",
                    "confianca": 0.90,
                    "candidatos_associacao": [
                        {
                            "id": "S001",
                            "score": 1.0
                        }
                    ]
                },
                {
                    "id_objeto": "N001",
                    "classe_id": 2,
                    "classe": "numero_regua",
                    "box": [78, 24, 89, 42],
                    "id_suporte": "S001",
                    "id_regua": "R001",
                    "confianca": 0.85,
                    "candidatos_associacao": [
                        {
                            "id": "R001",
                            "score": 0.80
                        }
                    ]
                },
                {
                    "id_objeto": "N002",
                    "classe_id": 2,
                    "classe": "numero_regua",
                    "box": [91, 24, 103, 42],
                    "id_suporte": "S001",
                    "id_regua": "R001",
                    "confianca": 0.85,
                    "candidatos_associacao": [
                        {
                            "id": "R001",
                            "score": 0.80
                        }
                    ]
                }
            ]
        }

        copia_registro = copy.deepcopy(registro)

        resultado = processar_imagem(
            registro,
            saida,
            "completo"
        )

        finalidades = {
            r["finalidade"]
            for r in resultado["rois"]
        }

        exigir(
            {
                "GEOMETRIA",
                "OCR_METRICO",
                "OCR_CENTIMETRICO",
                "OCR_FALLBACK",
                "LINHA_AGUA"
            }.issubset(finalidades),
            "Finalidade de ROI ausente."
        )

        exigir(
            len(resultado["hipoteses_uniao"]) >= 1,
            "Falha na hipotese de uniao."
        )

        exigir(
            resultado["cota_cm"] is None,
            "Cota nao deveria ser calculada."
        )

        exigir(
            registro == copia_registro,
            "Registro de entrada foi alterado."
        )

        exigir(
            calcular_sha256(caminho) == hash_antes,
            "Imagem original foi alterada."
        )

        # Confirma que os resultados podem ser
        # serializados sem erros para JSON.

        texto_json(resultado)

        exportados = exportar_resultados(
            [resultado],
            [],
            saida
        )

        exigir(
            len(exportados["manifesto"])
            == len(resultado["rois"]),
            "Manifesto inconsistente."
        )

        quantidade_variantes = sum(
            len(r["variantes"])
            for r in resultado["rois"]
        )

        exigir(
            len(exportados["variantes"])
            == quantidade_variantes,
            "Manifesto de variantes inconsistente."
        )

        for roi in resultado["rois"]:

            for variante in roi["variantes"]:

                exigir(
                    Path(variante["arquivo"]).is_file(),
                    "Arquivo de variante ausente."
                )

                m = np.asarray(
                    variante["matriz_imagem_para_roi"]
                )

                inv = np.asarray(
                    variante["matriz_roi_para_imagem"]
                )

                exigir(
                    np.allclose(
                        inv @ m,
                        np.eye(3),
                        atol=1e-7,
                        rtol=0
                    ),
                    "Matriz de variante inconsistente."
                )

        exigir(
            Path(
                resultado["visualizacao"]
            ).is_file(),
            "Visualizacao ausente."
        )

        exigir(
            Path(
                resultado["painel_comparativo"]
            ).is_file(),
            "Painel comparativo ausente."
        )

        print("OK - Processamento sintetico")
        print("OK - Hipoteses de uniao")
        print("OK - Exportacao e manifesto")
        print("OK - ROIs e variantes registradas")
        print("OK - Matrizes das variantes")
        print("OK - Visualizacoes e paineis")
        print("OK - Preservacao da imagem original")
        print("OK - Preservacao do registro de entrada")

        # --------------------------------------------------------
        # 22.9. Teste de fallback sem deteccoes.
        # --------------------------------------------------------

        registro_vazio = {
            "imagem": "teste_sem_deteccoes.png",
            "caminho_imagem": str(caminho),
            "largura": 240,
            "altura": 320,
            "deteccoes_finais": []
        }

        resultado_vazio = processar_imagem(
            registro_vazio,
            saida,
            "rapido"
        )

        tipos_vazios = {
            r["tipo"]
            for r in resultado_vazio["rois"]
        }

        exigir(
            {
                "ocr_fallback_integral",
                "linha_agua_contexto_integral"
            }.issubset(tipos_vazios),
            "Falha no fallback integral."
        )

        exigir(
            resultado_vazio["cota_cm"] is None,
            "Cota indevida no fallback integral."
        )

        print("OK - Fallback sem deteccoes")

    print("\n" + "=" * 70)
    print("AUTOTESTE CONCLUIDO COM SUCESSO.")
    print("=" * 70)

    print(
        "\nNenhuma fotografia real do projeto "
        "foi processada pelo autoteste."
    )


# ================================================================
# 23. EXECUCAO PRINCIPAL
# ================================================================

def main():

    inicio = time.perf_counter()

    parser = argparse.ArgumentParser(
        description="CotaVis V3 - Script 26 Hibrido"
    )

    parser.add_argument(
        "--entrada",
        type=Path,
        default=None,
        help="Pasta da execucao do Script 25"
    )

    parser.add_argument(
        "--modo",
        choices=MODOS,
        default=MODO_PADRAO
    )

    parser.add_argument(
        "--autoteste",
        action="store_true",
        help="Executa testes com imagens sinteticas"
    )

    argumentos = parser.parse_args()

    if argumentos.autoteste:

        executar_autoteste()

        return

    modo = argumentos.modo

    entrada = localizar_execucao_script25(
        argumentos.entrada
    )

    (
        registros,
        configuracao25,
        resumo25
    ) = carregar_predicoes(entrada)

    execucao = datetime.now().strftime(
        "execucao_%Y%m%d_%H%M%S_%f"
    )

    saida = PASTA_RESULTADOS / execucao

    saida.mkdir(
        parents=True,
        exist_ok=False
    )

    configuracao = {
        "script": 26,
        "versao": VERSAO,
        "modo": modo,

        "entrada_script25": str(entrada),
        "pasta_saida": str(saida),

        "quantidade_imagens": len(registros),

        "split": configuracao25.get("split"),

        "configuracao_script25": configuracao25,
        "resumo_script25": resumo25,

        "parametros": PARAMETROS,

        "sha256_predicoes_script25": calcular_sha256(
            entrada / "25_predicoes.jsonl"
        ),

        "opencv": cv2.__version__,
        "numpy": np.__version__,

        "metodo_geometrico": (
            "Canny + HoughLinesP "
            "+ media angular axial"
        ),

        "normalizacao_hough": "N_X_4",

        "referencial_coordenadas": (
            "Imagem utilizada no Script 25"
        ),

        "convencao_box": (
            "xyxy em pixels; recortes com "
            "limites superiores exclusivos"
        ),

        "convencao_transformacoes": (
            "Matrizes 3x3 em coordenadas "
            "de centros de pixels"
        ),

        "retificacao_perspectiva": False,
        "treinamento_realizado": False,
        "inferencias_yolo": 0,
        "ocr_realizado": False,
        "linha_agua_detectada": False,
        "cotas_calculadas": 0,
        "limiares_experimentais": True,

        "observacao": (
            "Preparacao exploratoria. "
            "Nenhuma ROI ou associacao equivale "
            "a uma leitura hidrometrica validada."
        )
    }

    salvar_json(
        saida / "26_configuracao.json",
        configuracao
    )

    print("=" * 75)
    print("COTAVIS V3 - SCRIPT 26 HIBRIDO")
    print("TRATAMENTO GEOMETRICO E PREPARACAO DE ROIs")
    print("=" * 75)

    print(f"\nVersao: {VERSAO}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"Modo: {modo}")
    print(f"Entrada: {entrada}")
    print(f"Saida: {saida}")
    print(f"Imagens: {len(registros)}")
    print(f"Split: {configuracao25.get('split')}")

    print("\nNenhuma inferencia YOLO sera realizada.")
    print("Nenhum treinamento sera realizado.\n")

    resultados = []
    erros = []

    arquivo_predicoes = (
        saida / "26_predicoes_preparadas.jsonl"
    )

    with open(
        arquivo_predicoes,
        "w",
        encoding="utf-8"
    ) as arquivo:

        for indice, registro in enumerate(
            registros,
            start=1
        ):

            try:

                resultado = processar_imagem(
                    registro,
                    saida,
                    modo
                )

                linha = texto_json(resultado)

            except Exception as erro:

                nome_erro = registro.get(
                    "imagem",
                    "DESCONHECIDA"
                )

                limpeza = "OK"

                try:

                    limpar_saida_parcial(
                        saida,
                        nome_erro
                    )

                except Exception as erro_limpeza:

                    limpeza = str(erro_limpeza)

                erros.append({
                    "imagem": nome_erro,
                    "erro": (
                        f"{type(erro).__name__}: {erro}"
                    ),
                    "limpeza_parcial": limpeza
                })

                print(
                    f"ERRO [{indice}]: "
                    f"{nome_erro} | "
                    f"{type(erro).__name__}: {erro}"
                )

                continue

            arquivo.write(linha + "\n")
            arquivo.flush()

            resultados.append(resultado)

            print(
                f"[{indice:03d}/{len(registros):03d}] "
                f"{resultado['imagem']} | "
                f"ROIs={len(resultado['rois'])} | "
                f"Eixos={len(resultado['eixos'])} | "
                f"Unioes={len(resultado['hipoteses_uniao'])} | "
                f"{resultado['status']}"
            )

    # ------------------------------------------------------------
    # 23.1. Exportar resultados.
    # ------------------------------------------------------------

    exportados = exportar_resultados(
        resultados,
        erros,
        saida
    )

    manifesto = exportados["manifesto"]
    variantes = exportados["variantes"]
    associacoes = exportados["associacoes"]
    hipoteses = exportados["hipoteses"]
    segmentos = exportados["segmentos"]
    eixos = exportados["eixos"]

    contagem_rois = Counter(
        r["tipo"]
        for r in manifesto
    )

    contagem_finalidades = Counter(
        r["finalidade"]
        for r in manifesto
    )

    contagem_variantes = Counter(
        v["tratamento"]
        for v in variantes
    )

    contagem_eixos = Counter(
        e["status"]
        for e in eixos
    )

    contagem_associacoes = Counter(
        a["status"]
        for a in associacoes
    )

    contagem_status = Counter(
        r["status"]
        for r in resultados
    )

    contagem_alertas = Counter()

    for resultado in resultados:

        contagem_alertas.update(
            resultado["alertas"]
        )

    alertas_qualidade = Counter()

    for roi in manifesto:

        alertas_qualidade.update(
            roi["alertas"].split("|")
        )

    tempo_total = (
        time.perf_counter() - inicio
    )

    # ------------------------------------------------------------
    # 23.2. Resumo geral.
    # ------------------------------------------------------------

    resumo = {
        "script": 26,
        "versao": VERSAO,
        "modo": modo,
        "split": configuracao25.get("split"),

        "imagens_entrada": len(registros),
        "imagens_processadas": len(resultados),
        "imagens_com_erro": len(erros),

        "total_rois": len(manifesto),

        "rois_por_tipo": dict(
            contagem_rois
        ),

        "rois_por_finalidade": dict(
            contagem_finalidades
        ),

        "total_variantes": len(variantes),

        "variantes_por_tratamento": dict(
            contagem_variantes
        ),

        "segmentos_candidatos": len(segmentos),

        "eixos_geometricos": dict(
            contagem_eixos
        ),

        "associacoes_geometricas": dict(
            contagem_associacoes
        ),

        "hipoteses_uniao": len(hipoteses),

        "hipoteses_uniao_por_quantidade": dict(
            Counter(
                str(h["quantidade_objetos"])
                for h in hipoteses
            )
        ),

        "reguas_sem_numero_candidato": sum(
            len(
                r["reguas_sem_numero_candidato"]
            )
            for r in resultados
        ),

        "status_imagens": dict(
            contagem_status
        ),

        "alertas_imagens": dict(
            contagem_alertas
        ),

        "alertas_qualidade_rois": dict(
            alertas_qualidade
        ),

        "visualizacoes": len(resultados),
        "paineis_comparativos": len(resultados),

        "inferencias_yolo": 0,
        "treinamento_realizado": False,
        "ocr_realizado": False,
        "linha_agua_detectada": False,
        "cotas_calculadas": 0,

        "tempo_total_segundos": round(
            tempo_total,
            2
        ),

        "tempo_total_minutos": round(
            tempo_total / 60,
            2
        ),

        "pasta_entrada": str(entrada),
        "pasta_saida": str(saida),

        "status_execucao": (
            "PARCIAL_COM_ERROS"
            if erros
            else "CONCLUIDO"
        )
    }

    salvar_json(
        saida / "26_resumo.json",
        resumo
    )

    # ------------------------------------------------------------
    # 23.3. Relatorio no terminal.
    # ------------------------------------------------------------

    print("\n" + "=" * 75)
    print("RESULTADOS DO SCRIPT 26 HIBRIDO")
    print("=" * 75)

    print(f"\nVersao: {VERSAO}")
    print(f"Imagens de entrada: {len(registros)}")
    print(f"Imagens processadas: {len(resultados)}")
    print(f"Imagens com erro: {len(erros)}")
    print(f"Total de ROIs: {len(manifesto)}")
    print(f"Total de variantes: {len(variantes)}")
    print(f"Segmentos candidatos: {len(segmentos)}")

    print("\nROIs POR TIPO:")

    for tipo, quantidade in sorted(
        contagem_rois.items()
    ):
        print(f"  {tipo}: {quantidade}")

    print("\nROIs POR FINALIDADE:")

    for tipo, quantidade in sorted(
        contagem_finalidades.items()
    ):
        print(f"  {tipo}: {quantidade}")

    print("\nEIXOS GEOMETRICOS:")

    for status, quantidade in sorted(
        contagem_eixos.items()
    ):
        print(f"  {status}: {quantidade}")

    print("\nASSOCIACOES GEOMETRICAS:")

    for status, quantidade in sorted(
        contagem_associacoes.items()
    ):
        print(f"  {status}: {quantidade}")

    print(
        f"\nHipoteses de uniao: {len(hipoteses)}"
    )

    print(
        "Reguas sem numero candidato: "
        f"{resumo['reguas_sem_numero_candidato']}"
    )

    print("\nSTATUS DAS IMAGENS:")

    for status, quantidade in sorted(
        contagem_status.items()
    ):
        print(f"  {status}: {quantidade}")

    print("\nALERTAS DAS IMAGENS:")

    for alerta, quantidade in sorted(
        contagem_alertas.items()
    ):
        print(f"  {alerta}: {quantidade}")

    print(
        f"\nTempo total: {tempo_total / 60:.2f} minutos"
    )

    print(f"\nResultados salvos em:\n{saida}")

    print("\nPRESERVACAO DO PROJETO:")

    print("  Imagens originais preservadas.")
    print("  Anotacoes originais preservadas.")
    print("  Dataset preservado.")
    print("  Modelos best.pt preservados.")
    print("  Resultados anteriores preservados.")

    print("  Nenhum treinamento realizado.")
    print("  Nenhuma inferencia YOLO realizada.")
    print("  Nenhum OCR realizado.")
    print("  Nenhuma cota calculada.")

    if erros:

        print("\nATENCAO: EXECUCAO PARCIAL.")
        print("Consulte o arquivo 26_erros.csv.")

        raise SystemExit(1)

    print("\nSCRIPT 26 HIBRIDO CONCLUIDO.")
    print("=" * 75)


# ================================================================
# 24. INICIAR SCRIPT
# ================================================================

if __name__ == "__main__":

    main()
