"""Identificador de metro (V2.6): leitura por OCR com votacao + classificador leve + decisao.

Politica ("acordo"), medida em 284 numeros do gabarito (nao e garantia em campo):
  - o OCR so vale com >= 2 leituras validas concordantes e confianca >= 0.6;
  - o valor so e ACEITO se o classificador leve (HOG+SVM) ler o mesmo digito;
  - 150/250 (regua cortada em 50): o classificador nao se aplica, vale o OCR sozinho;
  - classificador sozinho = hipotese; discordancia = revisar. Hipotese nunca vira cota.

As funcoes de imagem (cv2, skimage, joblib) so sao importadas quando usadas, para que
cada ambiente (YOLO / Paddle) carregue somente o que tem. decidir() e puro (sem imagem).
"""
import math, re
from collections import Counter, defaultdict
from pathlib import Path

CONFIG = {
    'razao_caixa_larga': 1.3,       # w/h >= 1.3 -> numero pintado (largo); senao placa (alta)
    'min_suporte': 2, 'min_confianca': 0.6,
    'max_numeros_por_foto': 6,
    'variantes': ('original', 'clahe', 'otsu_inv', 'fechado', 'vermelho', 'larga', 'clahe_larga'),
    'margem_recorte': 0.15,
}
TRADUCAO = str.maketrans({'O': '0', 'o': '0', 'D': '0', 'Q': '0', 'I': '1', 'l': '1',
                          '|': '1', 'i': '1', 'S': '5', 's': '5', 'B': '8', 'G': '6', 'Z': '2'})
MODELOS_LEVE = {'placa_1_digito': 'modelo_placa_1_digito.joblib',
                'pintado_3_digitos': 'modelo_pintado_3_digitos.joblib'}


def tipo_da_caixa(box):
    w, h = box[2]-box[0], box[3]-box[1]
    return 'pintado_3_digitos' if w/max(h, 1e-6) >= CONFIG['razao_caixa_larga'] else 'placa_1_digito'


def chave_caixa(box):
    return tuple(round(float(v), 1) for v in box)


def caixas_de_numeros(deteccoes):
    """numero_regua (classe_id 2), as mais confiantes primeiro, no maximo max_numeros_por_foto."""
    n = [d for d in deteccoes if d.get('classe_id') == 2 or d.get('classe') == 'numero_regua']
    n.sort(key=lambda d: -float(d.get('confianca') or 0))
    return n[:CONFIG['max_numeros_por_foto']]


# ------------------------------------------------------------------ OCR
def interpretar(texto):
    """Texto bruto -> (valor_cm, peso) ou None; so aceita o que existe nas reguas."""
    t = re.sub(r'[^0-9A-Za-z|]', '', str(texto)).translate(TRADUCAO)
    t = re.sub(r'[^0-9]', '', t)
    if re.fullmatch(r'[1-9]', t):
        return int(t)*100, 1.0
    if re.fullmatch(r'[1-9](00|50)', t):
        return int(t), 1.0
    if re.fullmatch(r'[1-9]0{1,3}', t):
        return int(t[0])*100, 0.5
    return None


def votar(leituras, min_suporte=None, min_confianca=None):
    min_suporte = min_suporte or CONFIG['min_suporte']
    min_confianca = min_confianca or CONFIG['min_confianca']
    soma = defaultdict(float); suporte = Counter()
    for texto, score in leituras:
        r = interpretar(texto)
        if r is None:
            continue
        valor, peso = r
        soma[valor] += peso*score; suporte[valor] += 1
    if not soma:
        return {'valor_cm': None, 'status': 'SEM_LEITURA_VALIDA', 'confianca': 0.0, 'suporte': 0, 'total_validas': 0}
    total = sum(soma.values()); melhor = max(soma, key=soma.get); conf = soma[melhor]/total
    ok = suporte[melhor] >= min_suporte and conf >= min_confianca
    return {'valor_cm': melhor if ok else None, 'melhor_hipotese_cm': melhor,
            'status': 'LIDO' if ok else 'INDETERMINADO', 'confianca': round(conf, 3),
            'suporte': int(suporte[melhor]), 'total_validas': int(sum(suporte.values()))}


def _recortar(im, box):
    H, W = im.shape[:2]
    m = CONFIG['margem_recorte']*max(box[2]-box[0], box[3]-box[1])
    x0, y0 = int(max(0, box[0]-m)), int(max(0, box[1]-m))
    x1, y1 = int(min(W, box[2]+m)), int(min(H, box[3]+m))
    return im[y0:y1, x0:x1]


def _variante(im, nome):
    import cv2, numpy as np
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    cl = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    if nome == 'original':
        return im.copy()
    if nome == 'clahe':
        return cv2.cvtColor(cl, cv2.COLOR_GRAY2BGR)
    if nome in ('larga', 'clahe_larga'):
        # o REC le linhas horizontais: um digito alto e estreito vira uma linha larga
        base = im if nome == 'larga' else cv2.cvtColor(cl, cv2.COLOR_GRAY2BGR)
        h, w = base.shape[:2]
        if w >= 2.5*h:
            return None
        lado = int(np.ceil((2.5*h-w)/2))
        return cv2.copyMakeBorder(base, 0, 0, lado, lado, cv2.BORDER_REPLICATE)
    _, bw = cv2.threshold(cl, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if nome == 'otsu_inv':
        return cv2.cvtColor(255-bw, cv2.COLOR_GRAY2BGR)
    if nome == 'fechado':
        claro = bw if bw.mean() < 127 else 255-bw
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.cvtColor(255-cv2.morphologyEx(claro, cv2.MORPH_CLOSE, k), cv2.COLOR_GRAY2BGR)
    if nome == 'vermelho':
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 55, 45), (12, 255, 255)) | cv2.inRange(hsv, (165, 55, 45), (179, 255, 255))
        if not 0.015 <= np.count_nonzero(mask)/mask.size <= 0.80:
            return None
        return cv2.cvtColor(255-mask, cv2.COLOR_GRAY2BGR)
    raise ValueError(nome)


def _preparar_rec(im):
    import cv2
    h, w = im.shape[:2]
    s = min(4.0, max(1.0, 48/max(1, min(h, w))), 960/max(h, w))
    if s != 1.0:
        im = cv2.resize(im, (max(1, round(w*s)), max(1, round(h*s))), interpolation=cv2.INTER_CUBIC)
    pad = max(2, round(0.08*min(im.shape[:2])))
    return cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REPLICATE)


def gerar_recortes(im, box):
    import cv2
    c = _recortar(im, box)
    if c.size == 0 or min(c.shape[:2]) < 3:
        return []
    giros = (0,) if tipo_da_caixa(box) == 'pintado_3_digitos' else (0, 270)
    out = []
    for v in CONFIG['variantes']:
        t = _variante(c, v)
        if t is None:
            continue
        for g in ((0,) if v.endswith('larga') else giros):
            u = t if g == 0 else cv2.rotate(t, cv2.ROTATE_90_COUNTERCLOCKWISE)
            out.append({'variante': v, 'giro': g, 'img': _preparar_rec(u)})
    return out


def ler_ocr(im, box, reconhecer):
    """reconhecer(lista_de_imagens) -> [(texto, score)]; devolve o resultado da votacao."""
    rec = gerar_recortes(im, box)
    leit = reconhecer([r['img'] for r in rec]) if rec else []
    d = votar(leit)
    d['n_recortes'] = len(rec)
    d['leituras'] = [f"{r['variante']}/{r['giro']}:{t}({s:.2f})" for r, (t, s) in zip(rec, leit)][:24]
    return d


# ------------------------------------------------------- classificador leve
def carregar_leve(pasta):
    """Carrega os .joblib; devolve (modelos, avisos). Falha de versao/arquivo nao derruba o worker."""
    modelos, avisos = {}, []
    try:
        import joblib
    except Exception as e:
        return {}, [f'joblib indisponivel: {type(e).__name__}']
    for tipo, arq in MODELOS_LEVE.items():
        p = Path(pasta)/arq
        if not p.is_file():
            avisos.append(f'modelo ausente: {arq}'); continue
        try:
            modelos[tipo] = joblib.load(p)
        except Exception as e:
            avisos.append(f'{arq}: {type(e).__name__}: {str(e)[:120]}')
    return modelos, avisos


def _caracteristicas(im, box, tipo):
    import cv2, numpy as np
    from skimage.feature import hog
    H, W = im.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    c = im[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if c.size == 0:
        return None
    if tipo == 'pintado_3_digitos':
        c = c[:, :max(2, int(c.shape[1]*0.36))]
    c = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    c = cv2.resize(c, (32, 48), interpolation=cv2.INTER_CUBIC if c.shape[0] < 48 else cv2.INTER_AREA).astype(np.float32)
    c = (c-c.mean())/(c.std()+1e-3)
    if np.mean(c[:, :3]) < np.mean(c[16:32, 12:20]):
        c = -c
    return hog(c, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))


def ler_leve(im, box, modelos):
    """Digito 1-9 lido pelo SVM, ou None. Nunca levanta excecao."""
    tipo = tipo_da_caixa(box)
    m = modelos.get(tipo)
    if m is None:
        return {'tipo': tipo, 'digito': None, 'motivo': 'MODELO_INDISPONIVEL'}
    try:
        f = _caracteristicas(im, box, tipo)
        if f is None:
            return {'tipo': tipo, 'digito': None, 'motivo': 'RECORTE_VAZIO'}
        return {'tipo': tipo, 'digito': int(m.predict([f])[0]), 'motivo': None}
    except Exception as e:
        return {'tipo': tipo, 'digito': None, 'motivo': f'ERRO_{type(e).__name__}'}


# ------------------------------------------------------------------ decisao
def decidir(ocr, leve):
    """Politica de acordo. ocr: saida de votar()/None; leve: saida de ler_leve()/None.

    Devolve dict: status, valor_cm (metro lido em cm: 200, 150...) so quando ACEITO, hipotese_cm, texto.
    """
    ocr = ocr or {}; leve = leve or {}
    tipo = leve.get('tipo')
    ocr_ok = ocr.get('status') == 'LIDO'
    v_ocr = ocr.get('valor_cm') if ocr_ok else None
    d_leve = leve.get('digito')
    hip = v_ocr if v_ocr is not None else (d_leve*100 if d_leve else None)
    saida = {'valor_cm': None, 'hipotese_cm': hip, 'texto': None, 'ocr': ocr or None, 'leve': leve or None}

    def aceitar(valor, status):
        saida.update(valor_cm=valor, hipotese_cm=valor, texto=str(valor//100 if valor % 100 == 0 and tipo == 'placa_1_digito' else valor),
                     status=status)
        return saida

    if v_ocr is not None:
        if v_ocr % 100 == 50:           # 150/250: regua cortada em 50; o classificador nao cobre
            return aceitar(v_ocr, 'METRO_LIDO_OCR_SOZINHO_MEIO_METRO')
        if d_leve is None:
            saida['status'] = 'METRO_OCR_SEM_CONFIRMACAO_REVISAR'
            return saida
        if d_leve == v_ocr//100:
            return aceitar(v_ocr, 'METRO_LIDO_CONFIRMADO')
        saida['status'] = 'METRO_DIVERGENTE_REVISAR'
        saida['hipotese_cm'] = None
        return saida
    saida['status'] = 'METRO_HIPOTESE_SO_CLASSIFICADOR' if d_leve else 'METRO_NAO_LIDO'
    return saida


def casar(caixa, lista):
    """Acha em lista (itens com 'box') o item de mesma caixa (tolerancia 1.5 px)."""
    for x in lista or []:
        b = x.get('box') or []
        if len(b) == 4 and all(abs(float(p)-float(q)) <= 1.5 for p, q in zip(b, caixa)):
            return x
    return None


def aplicar_identificadores(resultado, leituras_ocr, leituras_leve):
    """Preenche identificadores_metricos_v22[*] (texto, valor_cm_metro, status_metro). Sem excecoes."""
    n = 0
    for ident in resultado.get('identificadores_metricos_v22') or []:
        box = ident.get('box_imagem')
        if not box:
            continue
        o = casar(box, leituras_ocr); l = casar(box, leituras_leve)
        d = decidir(o, l) if (o or l) else {'status': 'METRO_NAO_LIDO', 'valor_cm': None, 'hipotese_cm': None, 'texto': None}
        ident['status_metro'] = d['status']
        ident['valor_cm_metro'] = d['valor_cm']          # so preenchido quando ACEITO
        ident['hipotese_cm_metro'] = d['hipotese_cm']
        ident['evidencia_metro'] = {'ocr': (o or {}).get('valor_cm'), 'ocr_confianca': (o or {}).get('confianca'),
                                    'ocr_suporte': (o or {}).get('suporte'), 'leve_digito': (l or {}).get('digito'),
                                    'leve_motivo': (l or {}).get('motivo'), 'tipo_caixa': tipo_da_caixa(box)}
        if d['valor_cm'] is not None:
            ident['texto'] = d['texto']; n += 1
    return n
