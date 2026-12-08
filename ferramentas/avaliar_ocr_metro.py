"""Avalia o OCR dos numeros de metro contra o gabarito do CVAT.

Roda no ambiente do Paddle (.venv_paddleocr). Exemplo (PowerShell):

  python ferramentas\\avaliar_ocr_metro.py ^
     --lote C:\\...\\lote_01\\annotations.xml C:\\...\\lote_01\\imagens_originais ^
     --lote C:\\...\\lote_02\\annotations.xml C:\\...\\lote_02\\imagens_originais ^
     --lote C:\\...\\lote_03\\annotations.xml C:\\...\\lote_03\\imagens_originais ^
     --saida resultados_ocr_metro --limite 40

Teste curto primeiro (--limite 40). Sem --limite avalia todos (~290 numeros).
Cada numero e recortado, preparado em varias versoes (original, CLAHE, binarizada,
binarizada invertida, vermelho, fechamento morfologico) e girado conforme o
formato da caixa; o reconhecedor (PaddleOCR REC) le cada versao e o resultado
sai por VOTACAO restrita ao que existe nas reguas: um digito 1-9 (placa) ou
100..900 / 150, 250... (pintado). Tudo o mais e descartado.
"""
import argparse, csv, json, math, os, re, sys, time
from collections import Counter, defaultdict
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gabarito_metro import ler_gabarito

TRADUCAO = str.maketrans({'O': '0', 'o': '0', 'D': '0', 'Q': '0', 'I': '1', 'l': '1',
                          '|': '1', 'i': '1', 'S': '5', 's': '5', 'B': '8', 'G': '6', 'Z': '2'})
VARIANTES_COMPLETO = ('original', 'clahe', 'otsu', 'otsu_inv', 'vermelho', 'fechado', 'gamma', 'larga', 'clahe_larga')
VARIANTES_RAPIDO = ('original', 'clahe', 'otsu_inv', 'fechado', 'vermelho', 'larga', 'clahe_larga')
FAIXAS_ALTURA = [(0, 8), (8, 14), (14, 20), (20, 30), (30, 50), (50, 100), (100, 99999)]


# ------------------------------------------------------------------ recortes
def recortar(im, box, margem=0.15):
    H, W = im.shape[:2]
    m = margem*max(box[2]-box[0], box[3]-box[1])
    x0, y0 = int(max(0, box[0]-m)), int(max(0, box[1]-m))
    x1, y1 = int(min(W, box[2]+m)), int(min(H, box[3]+m))
    return im[y0:y1, x0:x1]


def variante(im, nome):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    cl = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    if nome == 'original':
        return im.copy()
    if nome == 'clahe':
        return cv2.cvtColor(cl, cv2.COLOR_GRAY2BGR)
    if nome in ('larga', 'clahe_larga'):
        # o REC le linhas de texto horizontais: um digito alto e estreito vira
        # uma linha larga com bordas laterais (so se o recorte for mais alto que 1:2)
        base = im if nome == 'larga' else cv2.cvtColor(cl, cv2.COLOR_GRAY2BGR)
        h, w = base.shape[:2]
        if w >= 2.5*h:
            return None
        lado = int(np.ceil((2.5*h-w)/2))
        return cv2.copyMakeBorder(base, 0, 0, lado, lado, cv2.BORDER_REPLICATE)
    if nome == 'gamma':
        lut = np.array([(i/255.0)**0.65*255 for i in range(256)], np.uint8)
        return cv2.LUT(im, lut)
    _, bw = cv2.threshold(cl, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if nome == 'otsu':
        return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
    if nome == 'otsu_inv':
        return cv2.cvtColor(255-bw, cv2.COLOR_GRAY2BGR)
    if nome == 'fechado':
        # numero claro em fundo escuro: junta as pontes do estencil e volta a texto escuro
        claro = bw if bw.mean() < 127 else 255-bw
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fech = cv2.morphologyEx(claro, cv2.MORPH_CLOSE, k)
        return cv2.cvtColor(255-fech, cv2.COLOR_GRAY2BGR)
    if nome == 'vermelho':
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 55, 45), (12, 255, 255)) | cv2.inRange(hsv, (165, 55, 45), (179, 255, 255))
        if not 0.015 <= np.count_nonzero(mask)/mask.size <= 0.80:
            return None
        return cv2.cvtColor(255-mask, cv2.COLOR_GRAY2BGR)
    raise ValueError(nome)


def girar(im, graus):
    if graus == 0:
        return im
    return cv2.rotate(im, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                           270: cv2.ROTATE_90_COUNTERCLOCKWISE}[graus])


def preparar_rec(im):
    h, w = im.shape[:2]
    s = min(4.0, max(1.0, 48/max(1, min(h, w))), 960/max(h, w))
    if s != 1.0:
        im = cv2.resize(im, (max(1, round(w*s)), max(1, round(h*s))), interpolation=cv2.INTER_CUBIC)
    pad = max(2, round(0.08*min(im.shape[:2])))
    return cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REPLICATE)


GIROS_COMPLETOS = False   # --giros-completos volta a testar 90 e 180 (a rodada completa mostrou que nao ajudam)


def rotacoes(w, h):
    if GIROS_COMPLETOS:
        return (0, 180) if w/max(h, 1e-6) >= 1.3 else (0, 90, 270)
    # medido em 284 numeros: 180 e 90 quase nunca leem (1-28% validas, <57% certas);
    # 0 (caixa larga) e 0/270 (caixa alta) concentram as leituras uteis
    return (0,) if w/max(h, 1e-6) >= 1.3 else (0, 270)


def gerar_recortes(im, box, variantes):
    c = recortar(im, box)
    if c.size == 0 or min(c.shape[:2]) < 3:
        return []
    out = []
    for v in variantes:
        t = variante(c, v)
        if t is None:
            continue
        giros = (0,) if v.endswith('larga') else rotacoes(box[2]-box[0], box[3]-box[1])
        for g in giros:
            out.append({'variante': v, 'giro': g, 'img': preparar_rec(girar(t, g))})
    return out


# ------------------------------------------------------------ decodificacao
def interpretar(texto):
    """Texto bruto -> (valor_cm, peso) ou None. So aceita o que existe nas reguas."""
    t = re.sub(r'[^0-9A-Za-z|]', '', str(texto)).translate(TRADUCAO)
    t = re.sub(r'[^0-9]', '', t)
    if re.fullmatch(r'[1-9]', t):
        return int(t)*100, 1.0
    if re.fullmatch(r'[1-9](00|50)', t):
        return int(t), 1.0
    if re.fullmatch(r'[1-9]0{1,3}', t):       # estencil com perda de digitos: so o 1o digito conta
        return int(t[0])*100, 0.5
    return None


def votar(leituras, min_suporte=2, min_confianca=0.6):
    soma = defaultdict(float); suporte = Counter()
    for texto, score in leituras:
        r = interpretar(texto)
        if r is None:
            continue
        valor, peso = r
        soma[valor] += peso*score; suporte[valor] += 1
    if not soma:
        return {'valor_cm': None, 'status': 'SEM_LEITURA_VALIDA', 'confianca': 0.0, 'suporte': 0, 'total_validas': 0}
    total = sum(soma.values()); melhor = max(soma, key=soma.get)
    conf = soma[melhor]/total
    ok = suporte[melhor] >= min_suporte and conf >= min_confianca
    return {'valor_cm': melhor if ok else None,
            'melhor_hipotese_cm': melhor,
            'status': 'LIDO' if ok else 'INDETERMINADO',
            'confianca': round(conf, 3), 'suporte': suporte[melhor],
            'total_validas': int(sum(suporte.values()))}


# ------------------------------------------------------------------- motores
class MotorPaddle:
    def __init__(self, modelo, threads, lote=8):
        from paddleocr import TextRecognition
        self.lote = lote
        self.rec = TextRecognition(model_name=modelo, device='cpu', enable_mkldnn=False, cpu_threads=threads)

    def reconhecer(self, imagens):
        if not imagens:
            return []
        res = list(self.rec.predict(input=imagens, batch_size=min(self.lote, len(imagens))))
        if len(res) != len(imagens):
            raise RuntimeError('REC: numero de resultados diferente de recortes')
        out = []
        for x in res:
            d = x.json if hasattr(x, 'json') else x
            d = d() if callable(d) else d
            if isinstance(d, str):
                d = json.loads(d)
            d = d.get('res', d)
            s = float(d['rec_score'])
            out.append((str(d['rec_text']), s if math.isfinite(s) else 0.0))
        return out


# ------------------------------------------------------------------ avaliacao
def faixa(h):
    for lo, hi in FAIXAS_ALTURA:
        if lo <= h < hi:
            return f'{lo}-{hi if hi < 99999 else "+"}'


def avaliar(gabarito, motor, variantes, salvar_erros=None, log=print, estat=None):
    linhas = []
    estat = estat if estat is not None else {}
    cache_im = {}
    for k, g in enumerate(gabarito, 1):
        if g['caminho'] is None:
            continue
        if g['caminho'] not in cache_im:
            cache_im.clear(); cache_im[g['caminho']] = cv2.imread(g['caminho'])
        im = cache_im[g['caminho']]
        rec = gerar_recortes(im, g['box'], variantes)
        t0 = time.perf_counter()
        leit = motor.reconhecer([r['img'] for r in rec]) if rec else []
        dec = votar(leit)
        for r, (t, sc) in zip(rec, leit):
            e = estat.setdefault(f"{r['variante']}/{r['giro']}", {'recortes': 0, 'validas': 0, 'certas': 0})
            e['recortes'] += 1
            iv = interpretar(t)
            if iv is not None:
                e['validas'] += 1
                e['certas'] += int(iv[0] == g['valor_cm'])
        pred = dec['valor_cm']
        linhas.append({
            'lote': g['lote'], 'imagem': g['imagem'], 'tipo': g['tipo'],
            'legibilidade': g['legibilidade'], 'altura_px': round(g['h'], 1),
            'faixa_altura': faixa(g['h']), 'gabarito_cm': g['valor_cm'],
            'previsto_cm': pred, 'melhor_hipotese_cm': dec.get('melhor_hipotese_cm'),
            'status': dec['status'], 'confianca': dec['confianca'], 'suporte': dec['suporte'],
            'leituras_validas': dec['total_validas'], 'n_recortes': len(rec),
            'correto': (pred == g['valor_cm']) if pred is not None else None,
            'segundos': round(time.perf_counter()-t0, 2),
            'leituras_brutas': ' | '.join(f"{r['variante']}/{r['giro']}:{t}({s:.2f})" for r, (t, s) in zip(rec, leit))
        })
        if salvar_erros is not None and pred != g['valor_cm'] and g['legibilidade'] == 'legivel':
            os.makedirs(salvar_erros, exist_ok=True)
            c = recortar(im, g['box'])
            if c.size:
                s = 160/max(c.shape[:2]); c = cv2.resize(c, (max(1, int(c.shape[1]*s)), max(1, int(c.shape[0]*s))))
                nome = f"gab{g['valor_cm']}_prev{pred}_{k:03d}.png"
                cv2.imwrite(os.path.join(salvar_erros, nome), c)
        if k % 10 == 0:
            log(f'  {k}/{len(gabarito)}')
    return linhas


def resumo(linhas):
    def met(sub):
        n = len(sub)
        if not n:
            return None
        lidos = [x for x in sub if x['status'] == 'LIDO']
        certos = [x for x in lidos if x['correto']]
        return {'n': n, 'cobertura_%': round(100*len(lidos)/n, 1),
                'precisao_entre_lidos_%': round(100*len(certos)/len(lidos), 1) if lidos else None,
                'acerto_geral_%': round(100*len(certos)/n, 1)}
    r = {'todos': met(linhas)}
    for leg in ('legivel', 'parcial', 'ilegivel'):
        r[f'legibilidade={leg}'] = met([x for x in linhas if x['legibilidade'] == leg])
    for t in ('placa_1_digito', 'pintado_3_digitos', 'pintado_meio_metro'):
        r[f'tipo={t}'] = met([x for x in linhas if x['tipo'] == t and x['legibilidade'] != 'ilegivel'])
    for lo, hi in FAIXAS_ALTURA:
        f = f'{lo}-{hi if hi < 99999 else "+"}'
        r[f'altura={f}px'] = met([x for x in linhas if x['faixa_altura'] == f])
    conf = Counter((x['gabarito_cm'], x['previsto_cm']) for x in linhas if x['status'] == 'LIDO' and not x['correto'])
    r['confusoes_(gabarito,previsto)'] = {f'{a}->{b}': n for (a, b), n in conf.most_common(15)}
    return r


def principal():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lote', nargs=2, action='append', metavar=('XML', 'PASTA_IMAGENS'), required=True)
    ap.add_argument('--saida', default='resultados_ocr_metro')
    ap.add_argument('--modelo', default=os.environ.get('COTAVIS_OCR_REC', 'PP-OCRv5_server_rec'))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--limite', type=int, default=0, help='avalia so os N primeiros (teste curto)')
    ap.add_argument('--rapido', action='store_true', help='menos versoes por recorte')
    ap.add_argument('--giros-completos', action='store_true', help='testa tambem 90 e 180 (lento, sem ganho medido)')
    a = ap.parse_args()
    global GIROS_COMPLETOS
    GIROS_COMPLETOS = a.giros_completos

    gab = [g for g in ler_gabarito([tuple(p) for p in a.lote]) if g['valor_cm'] is not None and g['caminho']]
    if a.limite:
        # amostra espalhada: pega de forma regular, nao so o comeco
        passo = max(1, len(gab)//a.limite); gab = gab[::passo][:a.limite]
    print(f'{len(gab)} numeros de metro com valor no gabarito')
    os.makedirs(a.saida, exist_ok=True)
    motor = MotorPaddle(a.modelo, a.threads)
    t0 = time.perf_counter()
    estat = {}
    linhas = avaliar(gab, motor, VARIANTES_RAPIDO if a.rapido else VARIANTES_COMPLETO,
                     salvar_erros=os.path.join(a.saida, 'erros'), estat=estat)
    res = resumo(linhas)
    res['por_variante_giro'] = {k: {**v, 'precisao_%_das_validas': round(100*v['certas']/v['validas'], 1) if v['validas'] else None,
                                    'leitura_valida_%': round(100*v['validas']/v['recortes'], 1)}
                                for k, v in sorted(estat.items())}
    res['modelo_rec'] = a.modelo; res['segundos_total'] = round(time.perf_counter()-t0, 1)
    with open(os.path.join(a.saida, 'por_numero.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)
    with open(os.path.join(a.saida, 'resumo.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print('Arquivos em', os.path.abspath(a.saida))


if __name__ == '__main__':
    principal()
