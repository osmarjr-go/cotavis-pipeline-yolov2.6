
# ================================================================
# COTAVIS V3
# SCRIPT 25 - ASSOCIACAO ESPACIAL E EXTRACAO DE ROIs
# ================================================================
#
# Objetivos:
# 1. Detectar suporte, regua e numero utilizando Ensemble WBF.
# 2. Priorizar a imagem original (P00).
# 3. Utilizar P01 e P08 como alternativas quando necessario.
# 4. Associar espacialmente os objetos detectados.
# 5. Extrair recortes da imagem sem filtros.
# 6. Preparar os dados para geometria, OCR e linha d'agua.
#
# Nenhum treinamento sera realizado.
# Nenhum arquivo original sera alterado.
# ================================================================

import csv
import json
import math
import time
from pathlib import Path
from datetime import datetime
from collections import Counter

import cv2
import numpy as np
import torch

from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion


# ================================================================
# 1. CONFIGURACOES
# ================================================================

RAIZ = Path(__file__).resolve().parent.parent

DATASET = (
    RAIZ
    / "04_dataset_yolo"
    / "dataset_v3_experimento_02"
)

PASTA_TREINOS = (
    RAIZ
    / "06_treinamentos"
    / "experimento_02_v3"
)

PASTA_RESULTADOS = (
    RAIZ
    / "08_resultados"
    / "25_extracao_rois_v3"
)

EXECUCAO = datetime.now().strftime(
    "execucao_%Y%m%d_%H%M%S_%f"
)

SAIDA = PASTA_RESULTADOS / EXECUCAO

# Conjunto utilizado nesta etapa exploratoria.
# Pode ser alterado futuramente para "val" ou "train".

SPLIT = "test"

IMGSZ = 640

CONF_INFERENCIA = 0.001
IOU_NMS = 0.70
MAX_DET = 300

# Configuracao inicial do WBF para o Script 25.
# Nao representa uma nova otimizacao dos pesos.

WBF_IOU = 0.55
WBF_SKIP = 0.001
WBF_PESOS = [1, 1, 1]

# Remocao complementar de caixas quase identicas.

IOU_DUPLICATA = 0.75

CLASSES = {
    0: "suporte_regua",
    1: "regua",
    2: "numero_regua"
}

CONF_MINIMA = {
    0: 0.25,
    1: 0.25,
    2: 0.15
}

MARGENS = {
    0: 0.10,
    1: 0.15,
    2: 0.20
}

CORES = {
    0: (255, 120, 0),
    1: (0, 200, 0),
    2: (0, 210, 255)
}

MODELOS = {
    "YOLO11n": (
        PASTA_TREINOS
        / "YOLO11n_V3_150ep"
        / "weights"
        / "best.pt"
    ),
    "YOLO11s": (
        PASTA_TREINOS
        / "YOLO11s_V3_150ep"
        / "weights"
        / "best.pt"
    ),
    "YOLO26n": (
        PASTA_TREINOS
        / "YOLO26n_V3_150ep"
        / "weights"
        / "best.pt"
    )
}

EXTENSOES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff"
}

DEVICE = 0 if torch.cuda.is_available() else "cpu"

CONTADOR_INFERENCIAS = 0


# ================================================================
# 2. FUNCOES DE ARQUIVOS
# ================================================================

def salvar_json(caminho, dados):

    caminho.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        caminho,
        "w",
        encoding="utf-8"
    ) as arquivo:

        json.dump(
            dados,
            arquivo,
            ensure_ascii=False,
            indent=4
        )


def salvar_csv(caminho, registros, campos):

    caminho.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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


def ler_imagem(caminho):

    dados = np.fromfile(
        str(caminho),
        dtype=np.uint8
    )

    imagem = cv2.imdecode(
        dados,
        cv2.IMREAD_COLOR
    )

    if imagem is None:

        raise RuntimeError(
            f"Falha ao ler imagem: {caminho}"
        )

    return imagem


def salvar_imagem(caminho, imagem):

    caminho.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if imagem.size == 0:

        raise ValueError(
            f"Recorte vazio: {caminho}"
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


def localizar_imagens():

    possibilidades = [
        DATASET / "images" / SPLIT,
        DATASET / SPLIT / "images"
    ]

    encontradas = [
        pasta
        for pasta in possibilidades
        if pasta.is_dir()
    ]

    if len(encontradas) != 1:

        raise RuntimeError(
            "Nao foi possivel identificar uma unica "
            f"pasta de imagens do split {SPLIT}.\n"
            f"Pastas encontradas: {encontradas}"
        )

    pasta = encontradas[0]

    imagens = sorted(
        p for p in pasta.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSOES
    )

    if not imagens:

        raise RuntimeError(
            f"Nenhuma imagem encontrada em {pasta}"
        )

    nomes = [p.stem for p in imagens]

    if len(nomes) != len(set(nomes)):

        raise RuntimeError(
            "Existem nomes de imagens repetidos."
        )

    return imagens


# ================================================================
# 3. FUNCOES GEOMETRICAS
# ================================================================

def area(box):

    x1, y1, x2, y2 = box

    return (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )


def intersecao(a, b):

    return max(
        0,
        min(a[2], b[2]) - max(a[0], b[0])
    ) * max(
        0,
        min(a[3], b[3]) - max(a[1], b[1])
    )


def iou(a, b):

    inter = intersecao(a, b)

    uniao = area(a) + area(b) - inter

    if uniao <= 0:
        return 0.0

    return inter / uniao


def cobertura(objeto, referencia):

    a = area(objeto)

    if a <= 0:
        return 0.0

    return intersecao(
        objeto,
        referencia
    ) / a


def centro(box):

    return (
        (box[0] + box[2]) / 2,
        (box[1] + box[3]) / 2
    )


def distancia_caixas(a, b):

    dx = max(
        a[0] - b[2],
        b[0] - a[2],
        0
    )

    dy = max(
        a[1] - b[3],
        b[1] - a[3],
        0
    )

    return math.hypot(dx, dy)


def expandir_box(box, margem, largura, altura):

    x1, y1, x2, y2 = box

    w = x2 - x1
    h = y2 - y1

    return [
        max(0, math.floor(x1 - w * margem)),
        max(0, math.floor(y1 - h * margem)),
        min(largura, math.ceil(x2 + w * margem)),
        min(altura, math.ceil(y2 + h * margem))
    ]


def unir_boxes(boxes):

    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes)
    ]


# ================================================================
# 4. PRE-PROCESSAMENTO
# ================================================================

def aplicar_tratamento(imagem, tratamento):

    if tratamento == "P00":

        return imagem.copy()

    if tratamento == "P01":

        return cv2.GaussianBlur(
            imagem,
            (5, 5),
            0
        )

    if tratamento == "P08":

        # Parametros iniciais desta etapa.
        return cv2.bilateralFilter(
            imagem,
            9,
            75,
            75
        )

    raise ValueError(
        f"Tratamento desconhecido: {tratamento}"
    )


# ================================================================
# 5. CARREGAMENTO DOS MODELOS
# ================================================================

def carregar_modelos():

    modelos = {}

    for nome, caminho in MODELOS.items():

        if not caminho.is_file():

            raise FileNotFoundError(
                f"Peso nao encontrado: {caminho}"
            )

        print(f"Carregando {nome}...")

        modelo = YOLO(str(caminho))

        nomes = modelo.names

        if isinstance(nomes, list):

            nomes = dict(enumerate(nomes))

        if nomes != CLASSES:

            raise RuntimeError(
                f"Classes incompatíveis em {nome}: "
                f"{nomes}"
            )

        modelos[nome] = modelo

    return modelos


# ================================================================
# 6. INFERENCIA INDIVIDUAL
# ================================================================

def inferir_modelo(modelo, imagem):

    global CONTADOR_INFERENCIAS

    altura, largura = imagem.shape[:2]

    resultado = modelo.predict(
        source=imagem,
        imgsz=IMGSZ,
        conf=CONF_INFERENCIA,
        iou=IOU_NMS,
        max_det=MAX_DET,
        device=DEVICE,
        half=False,
        augment=False,
        verbose=False
    )[0]

    CONTADOR_INFERENCIAS += 1

    boxes = []
    scores = []
    labels = []

    if resultado.boxes is None:

        return boxes, scores, labels

    coordenadas = (
        resultado.boxes.xyxy
        .cpu()
        .numpy()
    )

    confiancas = (
        resultado.boxes.conf
        .cpu()
        .numpy()
    )

    classes = (
        resultado.boxes.cls
        .cpu()
        .numpy()
    )

    for box, score, classe in zip(
        coordenadas,
        confiancas,
        classes
    ):

        classe = int(classe)

        if classe not in CLASSES:
            continue

        if not np.isfinite(box).all():
            continue

        if not np.isfinite(score):
            continue

        x1, y1, x2, y2 = box

        normalizada = [
            float(np.clip(x1 / largura, 0, 1)),
            float(np.clip(y1 / altura, 0, 1)),
            float(np.clip(x2 / largura, 0, 1)),
            float(np.clip(y2 / altura, 0, 1))
        ]

        if area(normalizada) <= 0:
            continue

        boxes.append(normalizada)
        scores.append(float(score))
        labels.append(classe)

    return boxes, scores, labels


# ================================================================
# 7. ENSEMBLE WBF
# ================================================================

def executar_wbf(modelos, original, tratamento):

    imagem = aplicar_tratamento(
        original,
        tratamento
    )

    altura, largura = original.shape[:2]

    lista_boxes = []
    lista_scores = []
    lista_labels = []

    for modelo in modelos.values():

        boxes, scores, labels = inferir_modelo(
            modelo,
            imagem
        )

        lista_boxes.append(boxes)
        lista_scores.append(scores)
        lista_labels.append(labels)

    if not any(lista_boxes):

        return []

    boxes, scores, labels = weighted_boxes_fusion(
        lista_boxes,
        lista_scores,
        lista_labels,
        weights=WBF_PESOS,
        iou_thr=WBF_IOU,
        skip_box_thr=WBF_SKIP,
        conf_type="avg",
        allows_overflow=False
    )

    deteccoes = []

    for box, score, classe in zip(
        boxes,
        scores,
        labels
    ):

        classe = int(classe)

        if classe not in CLASSES:
            continue

        x1, y1, x2, y2 = box

        pixels = [
            float(x1 * largura),
            float(y1 * altura),
            float(x2 * largura),
            float(y2 * altura)
        ]

        if area(pixels) <= 0:
            continue

        deteccoes.append({
            "classe_id": classe,
            "classe": CLASSES[classe],
            "confianca": float(score),
            "box": pixels,
            "tratamento": tratamento
        })

    deteccoes.sort(
        key=lambda d: d["confianca"],
        reverse=True
    )

    return deteccoes[:MAX_DET]


# ================================================================
# 8. FILTRAGEM DAS DETECCOES
# ================================================================

def filtrar_deteccoes(deteccoes):

    filtradas = []

    for det in sorted(
        deteccoes,
        key=lambda d: d["confianca"],
        reverse=True
    ):

        classe = det["classe_id"]

        if det["confianca"] < CONF_MINIMA[classe]:
            continue

        duplicada = any(
            anterior["classe_id"] == classe
            and iou(
                anterior["box"],
                det["box"]
            ) >= IOU_DUPLICATA
            for anterior in filtradas
        )

        if duplicada:
            continue

        filtradas.append(dict(det))

    return filtradas


# ================================================================
# 9. IDENTIFICADORES DOS OBJETOS
# ================================================================

def atribuir_ids(deteccoes):

    prefixos = {
        0: "S",
        1: "R",
        2: "N"
    }

    contadores = Counter()

    for det in deteccoes:

        classe = det["classe_id"]

        contadores[classe] += 1

        det["id_objeto"] = (
            f"{prefixos[classe]}"
            f"{contadores[classe]:03d}"
        )

        det["id_suporte"] = ""
        det["id_regua"] = ""
        det["status_associacao"] = ""
        det["score_associacao"] = 0.0
        det["candidatos_associacao"] = []

    return deteccoes


# ================================================================
# 10. ASSOCIACAO ESPACIAL
# ================================================================

def escolher_candidato(candidatos):

    candidatos.sort(
        key=lambda item: item[0],
        reverse=True
    )

    if not candidatos:

        return None, "SEM_ASSOCIACAO", 0.0

    score, objeto = candidatos[0]

    if len(candidatos) > 1:

        segundo = candidatos[1][0]

        if score - segundo < 0.10:

            return None, "AMBIGUA", score

    return objeto, "ASSOCIACAO_PROVISORIA", score


def associar_objetos(deteccoes, largura, altura):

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

    # ------------------------------------------------------------
    # 10.1. Associar cada regua a um suporte.
    # ------------------------------------------------------------

    for regua in reguas:

        candidatos = []

        for suporte in suportes:

            box_expandido = expandir_box(
                suporte["box"],
                0.15,
                largura,
                altura
            )

            cov = cobertura(
                regua["box"],
                box_expandido
            )

            if cov >= 0.50:

                candidatos.append(
                    (cov, suporte)
                )

        regua["candidatos_associacao"] = [
            {
                "id": objeto["id_objeto"],
                "score": float(score)
            }
            for score, objeto in candidatos
        ]

        escolhido, status, score = (
            escolher_candidato(candidatos)
        )

        regua["status_associacao"] = status
        regua["score_associacao"] = score

        if escolhido is not None:

            regua["id_suporte"] = (
                escolhido["id_objeto"]
            )

    # ------------------------------------------------------------
    # 10.2. Associar cada numero a uma regua.
    #
    # Considera numeros dentro ou proximos da regua.
    # Nao exige que estejam obrigatoriamente acima dela.
    # ------------------------------------------------------------

    for numero in numeros:

        candidatos = []

        for regua in reguas:

            box_regua = regua["box"]

            w = box_regua[2] - box_regua[0]
            h = box_regua[3] - box_regua[1]

            escala = max(w, h, 1.0)

            dist = distancia_caixas(
                numero["box"],
                box_regua
            )

            dist_normalizada = dist / escala

            if dist_normalizada > 0.35:
                continue

            cov = cobertura(
                numero["box"],
                box_regua
            )

            cx_n, cy_n = centro(numero["box"])
            cx_r, cy_r = centro(box_regua)

            dist_centros = math.hypot(
                cx_n - cx_r,
                cy_n - cy_r
            ) / escala

            score = (
                0.50 * max(
                    0,
                    1 - dist_normalizada / 0.35
                )
                + 0.25 * cov
                + 0.25 * max(
                    0,
                    1 - dist_centros
                )
            )

            if score >= 0.35:

                candidatos.append(
                    (score, regua)
                )

        numero["candidatos_associacao"] = [
            {
                "id": objeto["id_objeto"],
                "score": float(score)
            }
            for score, objeto in candidatos
        ]

        escolhido, status, score = (
            escolher_candidato(candidatos)
        )

        numero["status_associacao"] = status
        numero["score_associacao"] = score

        if escolhido is not None:

            numero["id_regua"] = (
                escolhido["id_objeto"]
            )

            numero["id_suporte"] = (
                escolhido["id_suporte"]
            )

        # Se nao foi possivel associar o numero
        # a uma regua, tenta identificar o suporte.

        if not numero["id_suporte"]:

            candidatos_suporte = []

            for suporte in suportes:

                box_expandido = expandir_box(
                    suporte["box"],
                    0.20,
                    largura,
                    altura
                )

                cov = cobertura(
                    numero["box"],
                    box_expandido
                )

                if cov >= 0.50:

                    candidatos_suporte.append(
                        (cov, suporte)
                    )

            escolhido_s, _, _ = (
                escolher_candidato(
                    candidatos_suporte
                )
            )

            if escolhido_s is not None:

                numero["id_suporte"] = (
                    escolhido_s["id_objeto"]
                )

    for suporte in suportes:

        suporte["status_associacao"] = (
            "OBJETO_REFERENCIA"
        )

    return deteccoes


def preparar_associacoes(
    deteccoes,
    largura,
    altura
):

    deteccoes = atribuir_ids(deteccoes)

    return associar_objetos(
        deteccoes,
        largura,
        altura
    )


# ================================================================
# 11. VERIFICACAO PRELIMINAR DA DETECCAO
# ================================================================

def motivos_insuficiencia(deteccoes):

    contagem = Counter(
        d["classe_id"]
        for d in deteccoes
    )

    motivos = []

    if contagem[0] == 0:

        motivos.append("SEM_SUPORTE")

    if contagem[1] == 0:

        motivos.append("SEM_REGUA")

    if contagem[2] == 0:

        motivos.append("SEM_NUMERO")

    numeros_associados = [
        d for d in deteccoes
        if d["classe_id"] == 2
        and d["id_regua"]
    ]

    if contagem[2] > 0 and not numeros_associados:

        motivos.append(
            "SEM_NUMERO_ASSOCIADO_A_REGUA"
        )

    reguas_associadas = [
        d for d in deteccoes
        if d["classe_id"] == 1
        and d["id_suporte"]
    ]

    if contagem[1] > 0 and not reguas_associadas:

        motivos.append(
            "SEM_REGUA_ASSOCIADA_A_SUPORTE"
        )

    if any(
        d["status_associacao"] == "AMBIGUA"
        for d in deteccoes
    ):

        motivos.append("ASSOCIACAO_AMBIGUA")

    return motivos


# ================================================================
# 12. COMBINACAO COM TRATAMENTOS ALTERNATIVOS
# ================================================================

def complementar_deteccoes(principais, alternativas):

    combinadas = [
        dict(d) for d in principais
    ]

    for det in alternativas:

        mesma_regiao = any(
            anterior["classe_id"]
            == det["classe_id"]
            and iou(
                anterior["box"],
                det["box"]
            ) >= 0.50
            for anterior in combinadas
        )

        # Preserva a deteccao original.
        # Acrescenta somente candidatos diferentes.

        if not mesma_regiao:

            combinadas.append(dict(det))

    return filtrar_deteccoes(combinadas)


def detectar_imagem(modelos, original):

    altura, largura = original.shape[:2]

    tratamentos_usados = ["P00"]

    brutas = {
        "P00": executar_wbf(
            modelos,
            original,
            "P00"
        )
    }

    deteccoes = filtrar_deteccoes(
        brutas["P00"]
    )

    deteccoes = preparar_associacoes(
        deteccoes,
        largura,
        altura
    )

    motivos_iniciais = motivos_insuficiencia(
        deteccoes
    )

    for tratamento in ["P01", "P08"]:

        if not motivos_insuficiencia(deteccoes):
            break

        tratamentos_usados.append(tratamento)

        brutas[tratamento] = executar_wbf(
            modelos,
            original,
            tratamento
        )

        alternativas = filtrar_deteccoes(
            brutas[tratamento]
        )

        deteccoes = complementar_deteccoes(
            deteccoes,
            alternativas
        )

        deteccoes = preparar_associacoes(
            deteccoes,
            largura,
            altura
        )

    motivos_finais = motivos_insuficiencia(
        deteccoes
    )

    return (
        deteccoes,
        tratamentos_usados,
        motivos_iniciais,
        motivos_finais,
        brutas
    )


# ================================================================
# 13. QUALIDADE DOS RECORTES
# ================================================================

def avaliar_recorte(recorte):

    altura, largura = recorte.shape[:2]

    cinza = cv2.cvtColor(
        recorte,
        cv2.COLOR_BGR2GRAY
    )

    nitidez = float(
        cv2.Laplacian(
            cinza,
            cv2.CV_64F
        ).var()
    )

    brilho = float(np.mean(cinza))
    contraste = float(np.std(cinza))

    alertas = []

    if min(largura, altura) < 24:

        alertas.append("RECORTE_PEQUENO")

    if nitidez < 50:

        alertas.append("POSSIVEL_BAIXA_NITIDEZ")

    if brilho < 40:

        alertas.append("POSSIVEL_IMAGEM_ESCURA")

    if brilho > 220:

        alertas.append("POSSIVEL_IMAGEM_CLARA")

    if contraste < 15:

        alertas.append("POSSIVEL_BAIXO_CONTRASTE")

    return {
        "largura_roi": largura,
        "altura_roi": altura,
        "nitidez_laplaciano": round(nitidez, 4),
        "brilho_medio": round(brilho, 4),
        "contraste": round(contraste, 4),
        "alertas_qualidade": (
            "|".join(alertas)
            if alertas
            else "SEM_ALERTA"
        )
    }


# ================================================================
# 14. EXTRACAO DAS ROIs INDIVIDUAIS
# ================================================================

def extrair_rois(original, caminho, deteccoes):

    altura, largura = original.shape[:2]

    registros = []

    for det in deteccoes:

        classe = det["classe_id"]

        box_roi = expandir_box(
            det["box"],
            MARGENS[classe],
            largura,
            altura
        )

        x1, y1, x2, y2 = box_roi

        recorte = original[y1:y2, x1:x2].copy()

        if recorte.size == 0:
            continue

        nome = (
            f"{caminho.stem}"
            f"__{det['id_objeto']}.png"
        )

        destino = (
            SAIDA
            / "rois"
            / det["classe"]
            / nome
        )

        salvar_imagem(
            destino,
            recorte
        )

        qualidade = avaliar_recorte(
            recorte
        )

        det["arquivo_roi"] = str(destino)
        det["box_roi"] = box_roi

        registro = {
            "imagem": caminho.name,
            "caminho_imagem": str(caminho),
            "split": SPLIT,
            "id_objeto": det["id_objeto"],
            "classe": det["classe"],
            "confianca": round(
                det["confianca"], 6
            ),
            "tratamento": det["tratamento"],
            "id_suporte": det["id_suporte"],
            "id_regua": det["id_regua"],
            "status_associacao": (
                det["status_associacao"]
            ),
            "score_associacao": round(
                det["score_associacao"], 6
            ),
            "largura_original": largura,
            "altura_original": altura,
            "box_x1": det["box"][0],
            "box_y1": det["box"][1],
            "box_x2": det["box"][2],
            "box_y2": det["box"][3],
            "roi_x1": x1,
            "roi_y1": y1,
            "roi_x2": x2,
            "roi_y2": y2,
            "arquivo_roi": str(destino)
        }

        registro.update(qualidade)

        registros.append(registro)

    return registros


# ================================================================
# 15. RECORTES ASSOCIADOS
# ================================================================

def extrair_conjuntos(original, caminho, deteccoes):

    altura, largura = original.shape[:2]

    registros = []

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

    for regua in reguas:

        associados = [
            n for n in numeros
            if n["id_regua"] == regua["id_objeto"]
        ]

        boxes = [regua["box"]]

        boxes.extend(
            n["box"]
            for n in associados
        )

        box_conjunto = unir_boxes(boxes)

        box_conjunto = expandir_box(
            box_conjunto,
            0.15,
            largura,
            altura
        )

        x1, y1, x2, y2 = box_conjunto

        recorte = original[y1:y2, x1:x2].copy()

        if recorte.size == 0:
            continue

        destino = (
            SAIDA
            / "conjuntos_associados"
            / (
                f"{caminho.stem}"
                f"__{regua['id_objeto']}"
                "__conjunto.png"
            )
        )

        salvar_imagem(destino, recorte)

        registros.append({
            "imagem": caminho.name,
            "id_regua": regua["id_objeto"],
            "id_suporte": regua["id_suporte"],
            "ids_numeros": "|".join(
                n["id_objeto"]
                for n in associados
            ),
            "quantidade_numeros": len(associados),
            "roi_x1": x1,
            "roi_y1": y1,
            "roi_x2": x2,
            "roi_y2": y2,
            "arquivo_conjunto": str(destino)
        })

    return registros


# ================================================================
# 16. VISUALIZACAO
# ================================================================

def gerar_visualizacao(original, caminho, deteccoes):

    imagem = original.copy()

    altura, largura = imagem.shape[:2]

    escala = min(
        1.0,
        1600 / max(altura, largura)
    )

    if escala < 1.0:

        imagem = cv2.resize(
            imagem,
            None,
            fx=escala,
            fy=escala,
            interpolation=cv2.INTER_AREA
        )

    objetos = {
        d["id_objeto"]: d
        for d in deteccoes
    }

    # Linhas de associacao entre numero e regua.

    for det in deteccoes:

        if det["classe_id"] != 2:
            continue

        if det["id_regua"] not in objetos:
            continue

        regua = objetos[det["id_regua"]]

        a = centro(det["box"])
        b = centro(regua["box"])

        cv2.line(
            imagem,
            tuple(int(v * escala) for v in a),
            tuple(int(v * escala) for v in b),
            (255, 255, 255),
            2
        )

    for det in deteccoes:

        x1, y1, x2, y2 = [
            int(v * escala)
            for v in det["box"]
        ]

        cor = CORES[det["classe_id"]]

        cv2.rectangle(
            imagem,
            (x1, y1),
            (x2, y2),
            cor,
            2
        )

        texto = (
            f"{det['id_objeto']} "
            f"{det['classe']} "
            f"{det['confianca']:.2f} "
            f"{det['tratamento']}"
        )

        if det["id_regua"]:

            texto += f" -> {det['id_regua']}"

        if det["status_associacao"] == "AMBIGUA":

            texto += " AMBIGUA"

        cv2.putText(
            imagem,
            texto,
            (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            cor,
            1,
            cv2.LINE_AA
        )

    destino = (
        SAIDA
        / "visualizacoes"
        / f"{caminho.stem}.jpg"
    )

    salvar_imagem(
        destino,
        imagem
    )


# ================================================================
# 17. EXECUCAO PRINCIPAL
# ================================================================

def main():

    inicio = time.perf_counter()

    print("=" * 75)
    print("COTAVIS V3 - SCRIPT 25")
    print("ASSOCIACAO ESPACIAL E EXTRACAO DE ROIs")
    print("=" * 75)

    imagens = localizar_imagens()

    modelos = carregar_modelos()

    SAIDA.mkdir(
        parents=True,
        exist_ok=False
    )

    for classe in CLASSES.values():

        (
            SAIDA
            / "rois"
            / classe
        ).mkdir(
            parents=True,
            exist_ok=True
        )

    (
        SAIDA / "conjuntos_associados"
    ).mkdir(exist_ok=True)

    (
        SAIDA / "visualizacoes"
    ).mkdir(exist_ok=True)

    configuracao = {
        "script": 25,
        "dataset": str(DATASET),
        "split": SPLIT,
        "quantidade_imagens": len(imagens),
        "device": str(DEVICE),
        "imgsz": IMGSZ,
        "conf_inferencia": CONF_INFERENCIA,
        "iou_nms": IOU_NMS,
        "max_det": MAX_DET,
        "wbf_iou": WBF_IOU,
        "wbf_skip": WBF_SKIP,
        "wbf_pesos": WBF_PESOS,
        "conf_minima": CONF_MINIMA,
        "margens": MARGENS,
        "iou_duplicata": IOU_DUPLICATA,
        "tratamentos": {
            "P00": "Original",
            "P01": "GaussianBlur 5x5",
            "P08": "Bilateral 9,75,75"
        },
        "modelos": {
            nome: str(caminho)
            for nome, caminho in MODELOS.items()
        },
        "observacao": (
            "Parametros e associacoes preliminares. "
            "Nao representa validacao de OCR ou cota."
        )
    }

    salvar_json(
        SAIDA / "25_configuracao.json",
        configuracao
    )

    print(f"\nDataset: {DATASET}")
    print(f"Split: {SPLIT}")
    print(f"Imagens: {len(imagens)}")
    print(f"Dispositivo: {DEVICE}")
    print(f"Saida: {SAIDA}")

    manifesto = []
    associacoes = []
    resultados = []

    contagem_rois = Counter()
    contagem_tratamentos = Counter()

    arquivo_predicoes = (
        SAIDA / "25_predicoes.jsonl"
    )

    with open(
        arquivo_predicoes,
        "w",
        encoding="utf-8"
    ) as jsonl:

        for indice, caminho in enumerate(
            imagens,
            start=1
        ):

            inicio_imagem = time.perf_counter()

            original = ler_imagem(caminho)

            (
                deteccoes,
                tratamentos,
                motivos_iniciais,
                motivos_finais,
                brutas
            ) = detectar_imagem(
                modelos,
                original
            )

            registros = extrair_rois(
                original,
                caminho,
                deteccoes
            )

            conjuntos = extrair_conjuntos(
                original,
                caminho,
                deteccoes
            )

            gerar_visualizacao(
                original,
                caminho,
                deteccoes
            )

            manifesto.extend(registros)
            associacoes.extend(conjuntos)

            contagem = Counter(
                r["classe"]
                for r in registros
            )

            contagem_rois.update(contagem)
            contagem_tratamentos.update(tratamentos)

            tempo_imagem = (
                time.perf_counter()
                - inicio_imagem
            )

            numeros_associados = sum(
                1 for d in deteccoes
                if d["classe_id"] == 2
                and d["id_regua"]
            )

            ambiguas = sum(
                1 for d in deteccoes
                if d["status_associacao"]
                == "AMBIGUA"
            )

            resultado = {
                "imagem": caminho.name,
                "tratamentos": "|".join(
                    tratamentos
                ),
                "suportes": contagem[
                    "suporte_regua"
                ],
                "reguas": contagem["regua"],
                "numeros": contagem[
                    "numero_regua"
                ],
                "numeros_associados": (
                    numeros_associados
                ),
                "associacoes_ambiguas": ambiguas,
                "conjuntos": len(conjuntos),
                "motivos_iniciais": "|".join(
                    motivos_iniciais
                ),
                "motivos_finais": "|".join(
                    motivos_finais
                ),
                "status": (
                    "REVISAR"
                    if motivos_finais
                    else "CANDIDATA"
                ),
                "tempo_segundos": round(
                    tempo_imagem,
                    4
                )
            }

            resultados.append(resultado)

            jsonl.write(
                json.dumps(
                    {
                        "imagem": caminho.name,
                        "caminho_imagem": str(
                            caminho
                        ),
                        "largura": original.shape[1],
                        "altura": original.shape[0],
                        "tratamentos": tratamentos,
                        "deteccoes_wbf_brutas": brutas,
                        "deteccoes_finais": deteccoes,
                        "resultado": resultado
                    },
                    ensure_ascii=False
                )
                + "\n"
            )

            jsonl.flush()

            print(
                f"[{indice:03d}/{len(imagens):03d}] "
                f"{caminho.name} | "
                f"{'+'.join(tratamentos)} | "
                f"S={contagem['suporte_regua']} "
                f"R={contagem['regua']} "
                f"N={contagem['numero_regua']} | "
                f"{resultado['status']}"
            )

    # ------------------------------------------------------------
    # 17.1. Salvar manifesto dos recortes
    # ------------------------------------------------------------

    campos_manifesto = [
        "imagem",
        "caminho_imagem",
        "split",
        "id_objeto",
        "classe",
        "confianca",
        "tratamento",
        "id_suporte",
        "id_regua",
        "status_associacao",
        "score_associacao",
        "largura_original",
        "altura_original",
        "box_x1",
        "box_y1",
        "box_x2",
        "box_y2",
        "roi_x1",
        "roi_y1",
        "roi_x2",
        "roi_y2",
        "largura_roi",
        "altura_roi",
        "nitidez_laplaciano",
        "brilho_medio",
        "contraste",
        "alertas_qualidade",
        "arquivo_roi"
    ]

    salvar_csv(
        SAIDA / "25_manifesto_rois.csv",
        manifesto,
        campos_manifesto
    )

    campos_associacoes = [
        "imagem",
        "id_regua",
        "id_suporte",
        "ids_numeros",
        "quantidade_numeros",
        "roi_x1",
        "roi_y1",
        "roi_x2",
        "roi_y2",
        "arquivo_conjunto"
    ]

    salvar_csv(
        SAIDA / "25_associacoes.csv",
        associacoes,
        campos_associacoes
    )

    campos_resultados = [
        "imagem",
        "tratamentos",
        "suportes",
        "reguas",
        "numeros",
        "numeros_associados",
        "associacoes_ambiguas",
        "conjuntos",
        "motivos_iniciais",
        "motivos_finais",
        "status",
        "tempo_segundos"
    ]

    salvar_csv(
        SAIDA / "25_resultados_por_imagem.csv",
        resultados,
        campos_resultados
    )

    # ------------------------------------------------------------
    # 17.2. Resumo geral
    # ------------------------------------------------------------

    tempo_total = time.perf_counter() - inicio

    status = Counter(
        r["status"]
        for r in resultados
    )

    alertas = Counter()

    for registro in manifesto:

        for alerta in registro[
            "alertas_qualidade"
        ].split("|"):

            alertas[alerta] += 1

    resumo = {
        "script": 25,
        "imagens_processadas": len(resultados),
        "inferencias_yolo": CONTADOR_INFERENCIAS,
        "total_rois": len(manifesto),
        "rois_por_classe": dict(contagem_rois),
        "conjuntos_associados": len(associacoes),
        "numeros_associados": sum(
            r["numeros_associados"]
            for r in resultados
        ),
        "associacoes_ambiguas": sum(
            r["associacoes_ambiguas"]
            for r in resultados
        ),
        "tratamentos_utilizados": dict(
            contagem_tratamentos
        ),
        "status_imagens": dict(status),
        "alertas_qualidade": dict(alertas),
        "tempo_total_segundos": round(
            tempo_total,
            2
        ),
        "tempo_total_minutos": round(
            tempo_total / 60,
            2
        ),
        "pasta_saida": str(SAIDA),
        "treinamento_realizado": False
    }

    salvar_json(
        SAIDA / "25_resumo.json",
        resumo
    )

    print("\n" + "=" * 75)
    print("COTAVIS V3 - SCRIPT 25 CONCLUIDO")
    print("=" * 75)

    print(
        f"\nImagens processadas: "
        f"{len(resultados)}"
    )

    print(
        f"Inferencias YOLO: "
        f"{CONTADOR_INFERENCIAS}"
    )

    print(f"Total de ROIs: {len(manifesto)}")

    print("\nROIs POR CLASSE:")

    for classe in CLASSES.values():

        print(
            f"  {classe}: "
            f"{contagem_rois[classe]}"
        )

    print(
        f"\nConjuntos associados: "
        f"{len(associacoes)}"
    )

    print(
        f"Numeros associados: "
        f"{resumo['numeros_associados']}"
    )

    print(
        f"Associacoes ambiguas: "
        f"{resumo['associacoes_ambiguas']}"
    )

    print("\nTRATAMENTOS UTILIZADOS:")

    for tratamento in ["P00", "P01", "P08"]:

        print(
            f"  {tratamento}: "
            f"{contagem_tratamentos[tratamento]}"
        )

    print("\nSTATUS DAS IMAGENS:")

    for nome, quantidade in status.items():

        print(f"  {nome}: {quantidade}")

    print("\nALERTAS DE QUALIDADE:")

    for nome, quantidade in alertas.items():

        print(f"  {nome}: {quantidade}")

    print(
        f"\nTempo total: "
        f"{tempo_total / 60:.2f} minutos"
    )

    print(f"\nResultados salvos em:\n{SAIDA}")

    print("\nImagens originais preservadas.")
    print("Dataset original preservado.")
    print("Modelos best.pt preservados.")
    print("Resultados anteriores preservados.")
    print("Nenhum treinamento realizado.")

    print("=" * 75)


# ================================================================
# 18. INICIAR SCRIPT
# ================================================================

if __name__ == "__main__":

    main()
