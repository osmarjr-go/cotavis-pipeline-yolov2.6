"""Metricas do CotaVis (ver METRICAS.md). Quatro subcomandos:

  deteccao   (ambiente do YOLO)  precisao, recall, F1, AP50 e mAP50-95 de suporte_regua / regua /
             numero_regua + erro da linha d'agua (borda inferior da regua) contra o CVAT.
  metro      le o por_numero.csv do avaliar_ocr_metro.py: cobertura, precisao, recall, F1 por digito.
  resultados le pastas resultado.json da API: consistencia dos centimetros, status do metro, linha
             d'agua e, SE houver referencia_cota.csv, o erro da cota (MAE, RMSE, vies, % dentro de +-2 cm).
  (centimetros) sem gabarito por marca nao ha acuracia real: usa-se so a consistencia interna.

Exemplos (PowerShell, na pasta do pacote):
  C:\\CotaVis\\.venv\\Scripts\\python.exe ferramentas\\metricas_cotavis.py deteccao --modo pesos ^
      --lote C:\\...\\lote_01\\anotacoes\\annotations.xml C:\\...\\lote_01\\imagens_originais ^
      --lote ... --saida metricas_deteccao
  python ferramentas\\metricas_cotavis.py metro --csv resultados_ocr_metro_completo\\por_numero.csv
  python ferramentas\\metricas_cotavis.py resultados --pasta resultados [--referencia referencia_cota.csv]
"""
import argparse, csv, glob, json, os, sys, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
import numpy as np

CLASSES = ('suporte_regua', 'regua', 'numero_regua')
IOUS = [round(0.5+0.05*i, 2) for i in range(10)]


# ------------------------------------------------------------------ utilidades
def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1-x0)*max(0, y1-y0)
    u = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i
    return i/u if u > 0 else 0.0


def achar(pasta, nome):
    p = os.path.join(pasta, nome)
    if os.path.exists(p):
        return p
    base = os.path.splitext(nome)[0]
    for f in os.listdir(pasta):
        if os.path.splitext(f)[0] == base:
            return os.path.join(pasta, f)


def ler_cvat(xml, pasta):
    """-> lista de {nome, caminho, gt:{classe:[box]}, agua:[[(x,y),(x,y)]]}"""
    out = []
    for im in ET.parse(xml).getroot().findall('image'):
        gt = defaultdict(list); agua = []
        for e in im:
            if e.tag == 'box' and e.get('label') in CLASSES:
                gt[e.get('label')].append([float(e.get(k)) for k in ('xtl', 'ytl', 'xbr', 'ybr')])
            elif e.tag == 'polyline' and e.get('label') == 'linha_agua':
                agua.append([tuple(map(float, p.split(','))) for p in e.get('points').split(';')])
        c = achar(pasta, im.get('name'))
        if c:
            out.append({'nome': im.get('name'), 'caminho': c, 'gt': gt, 'agua': agua})
    return out


def ap_e_pontos(preds, gts, thr):
    """preds: [(img, conf, box)]; gts: {img: [box]}. AP (todos os pontos) e contagens no limiar conf>=0.25."""
    npos = sum(len(v) for v in gts.values())
    if npos == 0:
        return None
    usados = {k: [False]*len(v) for k, v in gts.items()}
    tp = []
    for img, conf, box in sorted(preds, key=lambda p: -p[1]):
        melhor, j = 0.0, -1
        for k, g in enumerate(gts.get(img, [])):
            if usados[img][k]:
                continue
            v = iou(box, g)
            if v > melhor:
                melhor, j = v, k
        if melhor >= thr:
            usados[img][j] = True; tp.append(1)
        else:
            tp.append(0)
    tp = np.array(tp); fp = 1-tp
    if len(tp) == 0:
        return {'ap': 0.0, 'npos': npos}
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    rec = ctp/npos; prec = ctp/np.maximum(ctp+cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre)-2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i+1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return {'ap': float(np.sum((mrec[idx+1]-mrec[idx])*mpre[idx+1])), 'npos': npos}


def metricas_deteccao(previsoes, gt_por_img, conf_min=0.25):
    """previsoes: {img: [(classe, conf, box)]}; gt_por_img: {img: {classe: [box]}}."""
    res = {}
    for c in CLASSES:
        P = [(i, cf, b) for i, L in previsoes.items() for (cl, cf, b) in L if cl == c]
        G = {i: g.get(c, []) for i, g in gt_por_img.items()}
        aps = {t: ap_e_pontos(P, G, t) for t in IOUS}
        if aps[0.5] is None:
            continue
        Pc = [p for p in P if p[1] >= conf_min]
        # ponto de operacao: IoU 0.5, conf >= conf_min
        usados = {k: [False]*len(v) for k, v in G.items()}; tp = 0; ious = []
        for img, cf, b in sorted(Pc, key=lambda p: -p[1]):
            m, j = 0, -1
            for k, g in enumerate(G.get(img, [])):
                if not usados[img][k] and iou(b, g) > m:
                    m, j = iou(b, g), k
            if m >= 0.5:
                usados[img][j] = True; tp += 1; ious.append(m)
        fp = len(Pc)-tp; fn = aps[0.5]['npos']-tp
        pr = tp/(tp+fp) if tp+fp else 0.0; rc = tp/(tp+fn) if tp+fn else 0.0
        res[c] = {'n_anotados': aps[0.5]['npos'], 'TP': tp, 'FP': fp, 'FN': fn,
                  'precisao': round(pr, 3), 'recall': round(rc, 3),
                  'F1': round(2*pr*rc/(pr+rc), 3) if pr+rc else 0.0,
                  'IoU_medio_dos_acertos': round(float(np.mean(ious)), 3) if ious else 0.0,
                  'AP50': round(aps[0.5]['ap'], 3), 'AP75': round(aps[0.75]['ap'], 3),
                  'mAP50-95': round(float(np.mean([aps[t]['ap'] for t in IOUS])), 3)}
    if res:
        res['media_classes'] = {k: round(float(np.mean([v[k] for v in res.values()])), 3)
                                for k in ('precisao', 'recall', 'F1', 'IoU_medio_dos_acertos', 'AP50', 'mAP50-95')}
    return res


def erro_linha_agua(amostras, previsoes, vies=0.06):
    """Borda inferior da regua prevista (corrigida pelo vies) contra a polilinha linha_agua do CVAT."""
    err, rel, sem = [], [], 0
    for a in amostras:
        for pts in a['agua']:
            cx = float(np.mean([p[0] for p in pts])); cy = float(np.mean([p[1] for p in pts]))
            cand = [g for g in a['gt'].get('regua', [])
                    if g[0]-.5*(g[2]-g[0]) <= cx <= g[2]+.5*(g[2]-g[0]) and g[1]-20 <= cy <= g[3]+20]
            if len(cand) != 1:
                continue
            P = [(cf, b) for (c, cf, b) in previsoes.get(a['nome'], []) if c == 'regua' and cf >= 0.25]
            P = [p for p in P if iou(p[1], cand[0]) >= 0.4]
            if not P:
                sem += 1; continue
            b = max(P, key=lambda p: iou(p[1], cand[0]))[1]; w = b[2]-b[0]
            e = (b[3]-vies*w)-cy; err.append(e); rel.append(e/w)
    if not err:
        return None
    e = np.array(err); ae = np.abs(e)
    return {'n': len(e), 'sem_deteccao': sem, 'vies_px': round(float(e.mean()), 2), 'MAE_px': round(float(ae.mean()), 2),
            'RMSE_px': round(float(np.sqrt((e**2).mean())), 2), 'mediana_px': round(float(np.median(ae)), 2),
            'p90_px': round(float(np.percentile(ae, 90)), 1),
            'dentro_de_5px_%': round(100*float((ae <= 5).mean()), 1), 'dentro_de_10px_%': round(100*float((ae <= 10).mean()), 1),
            'MAE_fracao_da_largura': round(float(np.abs(rel).mean()), 3)}


# -------------------------------------------------------------------- deteccao
def cmd_deteccao(a):
    amostras = []
    for xml, pasta in a.lote:
        amostras += ler_cvat(xml, pasta)
    if a.lista_teste:
        nomes = {l.strip() for l in open(a.lista_teste, encoding='utf-8') if l.strip()}
        amostras = [x for x in amostras if x['nome'] in nomes or os.path.splitext(x['nome'])[0] in nomes]
        print(f'--lista-teste: {len(amostras)} imagens')
    if a.limite:
        passo = max(1, len(amostras)//a.limite); amostras = amostras[::passo][:a.limite]
    print(f'{len(amostras)} imagens ({sum(1 for x in amostras if not x["gt"])} sem nenhum objeto anotado)')
    gt = {x['nome']: dict(x['gt']) for x in amostras}
    saidas = {}
    if a.modo == 'pesos':
        from ultralytics import YOLO
        for peso in a.pesos:
            nome = os.path.splitext(os.path.basename(peso))[0]; m = YOLO(peso); prev = {}
            for k, x in enumerate(amostras, 1):
                r = m.predict(x['caminho'], imgsz=a.imgsz, conf=0.001, iou=0.7, device=a.device, verbose=False)[0]
                prev[x['nome']] = [(CLASSES[int(c)], float(s), [float(v) for v in b])
                                   for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
                if k % 50 == 0:
                    print(f'  {nome} {k}/{len(amostras)}', flush=True)
            saidas[f'{nome}@{a.imgsz}'] = prev
    else:   # ensemble = o mesmo conjunto (3 pesos + WBF + tratamentos) usado no pipeline
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from pathlib import Path
        from nucleo import deteccao25 as mod
        mod.MODELOS = {n: Path(a.modelos)/(n+'.pt') for n in ('YOLO11n', 'YOLO11s', 'YOLO26n')}
        if a.device == 'cpu':
            mod.DEVICE = 'cpu'
        from nucleo.qualidade_v2 import detectar_avancado
        from nucleo.qualidade_v22 import consolidar_numeros
        modelos = mod.carregar_modelos(); prev = {}
        for k, x in enumerate(amostras, 1):
            im = mod.ler_imagem(Path(x['caminho']))
            if a.lado_max and max(im.shape[:2]) > a.lado_max:
                import cv2
                f = a.lado_max/max(im.shape[:2]); im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            else:
                f = 1.0
            det, *_ = detectar_avancado(mod, modelos, im); det, _a = consolidar_numeros(det)
            prev[x['nome']] = [(d['classe'], float(d['confianca']), [v/f for v in d['box']]) for d in det]
            print(f'  ensemble {k}/{len(amostras)}', flush=True)
        saidas['ensemble_pipeline'] = prev
    relatorio = {}
    os.makedirs(a.saida, exist_ok=True)
    for nome, prev in saidas.items():
        com = {k for k, v in gt.items() if v}
        # ATENCAO: no seu conjunto, ~2/3 das fotos NAO tem anotacao mas TEM regua (verificado a olho):
        # 'todas_as_imagens' conta essas reguas como falso positivo e subestima a precisao. O numero valido
        # e 'so_imagens_anotadas'. Ambos ficam no arquivo para voce ver a diferenca.
        relatorio[nome] = {
            'imagens': {'total': len(gt), 'com_anotacao': len(com)},
            'todas_as_imagens': metricas_deteccao(prev, gt),
            'so_imagens_anotadas': metricas_deteccao({k: v for k, v in prev.items() if k in com}, {k: gt[k] for k in com}),
            'linha_agua': erro_linha_agua(amostras, prev)}
        json.dump({k: v for k, v in prev.items()}, open(os.path.join(a.saida, f'previsoes_{nome}.json'), 'w'))
    json.dump(relatorio, open(os.path.join(a.saida, 'metricas_deteccao.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))


# ----------------------------------------------------------------------- metro
def cmd_metro(a):
    linhas = list(csv.DictReader(open(a.csv, encoding='utf-8')))
    n = len(linhas)
    lidos = [x for x in linhas if x['status'] == 'LIDO']
    certos = [x for x in lidos if x['correto'] == 'True']
    classes = sorted({x['gabarito_cm'] for x in linhas if x['gabarito_cm']}, key=lambda v: int(v))
    por = {}
    for c in classes:
        tp = sum(1 for x in lidos if x['previsto_cm'] == c and x['gabarito_cm'] == c)
        fp = sum(1 for x in lidos if x['previsto_cm'] == c and x['gabarito_cm'] != c)
        fn = sum(1 for x in linhas if x['gabarito_cm'] == c and not (x['status'] == 'LIDO' and x['previsto_cm'] == c))
        pr = tp/(tp+fp) if tp+fp else 0.0; rc = tp/(tp+fn) if tp+fn else 0.0
        por[c] = {'n': tp+fn, 'precisao': round(pr, 3), 'recall': round(rc, 3), 'F1': round(2*pr*rc/(pr+rc), 3) if pr+rc else 0.0}
    r = {'n': n, 'cobertura_%': round(100*len(lidos)/n, 1),
         'precisao_entre_lidos_%': round(100*len(certos)/len(lidos), 1) if lidos else None,
         'acerto_geral_%': round(100*len(certos)/n, 1),
         'F1_macro': round(float(np.mean([v['F1'] for v in por.values()])), 3), 'por_valor_cm': por,
         'confusoes': dict(Counter(f"{x['gabarito_cm']}->{x['previsto_cm']}" for x in lidos if x['correto'] != 'True').most_common(10))}
    print(json.dumps(r, ensure_ascii=False, indent=2))


# ------------------------------------------------------------------ resultados
def _quantis(v):
    v = np.array(v, float)
    return {'MAE': round(float(np.abs(v).mean()), 2), 'RMSE': round(float(np.sqrt((v**2).mean())), 2),
            'vies': round(float(v.mean()), 2), 'mediana_abs': round(float(np.median(np.abs(v))), 2),
            'p90_abs': round(float(np.percentile(np.abs(v), 90)), 2),
            'dentro_de_1cm_%': round(100*float((np.abs(v) <= 1).mean()), 1),
            'dentro_de_2cm_%': round(100*float((np.abs(v) <= 2).mean()), 1),
            'dentro_de_5cm_%': round(100*float((np.abs(v) <= 5).mean()), 1)}


def cmd_resultados(a):
    arqs = sorted(glob.glob(os.path.join(a.pasta, '**', 'resultado.json'), recursive=True))
    ref = {}
    if a.referencia:
        for l in csv.DictReader(open(a.referencia, encoding='utf-8')):
            ref[l['id'].strip()] = float(l['cota_cm_referencia'])
    st = Counter(); cm = defaultdict(list); linhas_agua = 0; cotas = []; tempos = []; erros = []; com_regua = 0
    for f in arqs:
        r = json.load(open(f, encoding='utf-8')); com_regua += bool(r.get('tem_regua'))
        for i in r.get('identificadores_metricos_v22') or []:
            st[i.get('status_metro', 'SEM_STATUS')] += 1
        d = r.get('diagnostico_v22') or {}
        for k in ('ancoras_ocr', 'valores_inferidos_aritmetica', 'ocr_confirmado_contagem', 'tracos_fisicos_candidatos'):
            cm[k].append(d.get(k) or 0)
        cm['conflitos_ocr'].append(sum(1 for m in r.get('marcadores_fisicos_v22') or [] if m.get('status') == 'CONFLITO_OCR_REVISAR'))
        linhas_agua += bool(r.get('linha_agua'))
        tempos.append((r.get('tempos') or {}).get('total_s') or 0)
        c = r.get('cota_cm')
        if c is not None:
            cotas.append(c)
            idr = r.get('id')
            if idr in ref:
                erros.append(c-ref[idr])
    n = len(arqs)
    rel = {'n_resultados': n, 'com_regua': com_regua, 'com_linha_dagua_%': round(100*linhas_agua/max(n, 1), 1),
           'com_cota_%': round(100*len(cotas)/max(n, 1), 1), 'status_do_metro': dict(st),
           'centimetros_consistencia_interna (nao e acuracia)': {k: {'media': round(float(np.mean(v)), 1), 'max': int(max(v))} for k, v in cm.items()} if n else {},
           'tempo_total_s': {'media': round(float(np.mean(tempos)), 1), 'max': round(float(max(tempos)), 1)} if n else {}}
    if ref:
        rel['cota_vs_referencia'] = ({'n_comparadas': len(erros), **_quantis(erros)} if erros else
                                      'nenhuma cota emitida coincide com ids da referencia (cobertura da cota = 0)')
        rel['cota_cobertura_sobre_referencia_%'] = round(100*len(erros)/len(ref), 1)
    print(json.dumps(rel, ensure_ascii=False, indent=2))


# ------------------------------------------------------------------- relatorio
def _f(v, nd=3):
    return '—' if v is None else (f'{v:.{nd}f}' if isinstance(v, float) else str(v))


def cmd_relatorio(a):
    """Junta tudo em UMA tabela para os 5 itens: suporte, regua, numero metrico, linha d'agua e cota."""
    L = ['# Relatorio de metricas CotaVis', '']
    det = None
    if a.deteccao_json and os.path.exists(a.deteccao_json):
        det = json.load(open(a.deteccao_json, encoding='utf-8'))
        chave = a.chave or ('ensemble_pipeline' if 'ensemble_pipeline' in det else list(det)[0])
        d = det[chave]; sec = d.get('so_imagens_anotadas') or d.get('deteccao')
        L += [f'## 1. Deteccao (YOLO) — fonte: `{chave}`, {d.get("imagens", {}).get("com_anotacao", "?")} fotos anotadas', '',
              '| Item | n | Precisao | Recall | F1 | IoU medio | AP50 | mAP50-95 |', '|---|---|---|---|---|---|---|---|']
        for c, nome in (('suporte_regua', 'Suporte da regua'), ('regua', 'Regua'), ('numero_regua', 'Numero metrico (caixa)')):
            m = sec.get(c)
            if m:
                L.append(f"| {nome} | {m['n_anotados']} | {_f(m['precisao'])} | {_f(m['recall'])} | {_f(m['F1'])} | "
                         f"{_f(m.get('IoU_medio_dos_acertos'))} | {_f(m['AP50'])} | {_f(m['mAP50-95'])} |")
        w = d.get('linha_agua')
        L += ['', "## 2. Linha d'agua (borda inferior da regua vs CVAT)", '']
        if w:
            L += ['| n | vies (px) | MAE (px) | RMSE (px) | mediana (px) | p90 (px) | <=5 px | <=10 px |', '|---|---|---|---|---|---|---|---|',
                  f"| {w['n']} | {_f(w['vies_px'], 2)} | {_f(w['MAE_px'], 2)} | {_f(w['RMSE_px'], 2)} | {_f(w['mediana_px'], 2)} | "
                  f"{_f(w['p90_px'], 1)} | {w['dentro_de_5px_%']}% | {w['dentro_de_10px_%']}% |",
                  '', f"Reguas sem deteccao (cobertura): {w['sem_deteccao']} de {w['n']+w['sem_deteccao']}."]
    else:
        L += ['## 1-2. Deteccao e linha d\'agua: **nao calculado** (falta `--deteccao-json`; rode antes o subcomando `deteccao` no ambiente do YOLO).']
    L += ['', '## 3. Numero metrico — leitura (OCR) vs gabarito', '']
    if a.metro_csv and os.path.exists(a.metro_csv):
        linhas = list(csv.DictReader(open(a.metro_csv, encoding='utf-8')))
        lidos = [x for x in linhas if x['status'] == 'LIDO']; certos = [x for x in lidos if x['correto'] == 'True']
        vals = sorted({x['gabarito_cm'] for x in linhas if x['gabarito_cm']}, key=int)
        f1s = []
        for c in vals:
            tp = sum(1 for x in lidos if x['previsto_cm'] == c and x['gabarito_cm'] == c)
            fp = sum(1 for x in lidos if x['previsto_cm'] == c and x['gabarito_cm'] != c)
            fn = sum(1 for x in linhas if x['gabarito_cm'] == c) - tp
            pr = tp/(tp+fp) if tp+fp else 0.0; rc = tp/(tp+fn) if tp+fn else 0.0
            f1s.append((c, tp+fn, pr, rc, 2*pr*rc/(pr+rc) if pr+rc else 0.0))
        pt = len(certos)/len(lidos) if lidos else 0.0
        L += ['| n | Cobertura | Precisao entre os lidos | Acerto geral | F1 macro |', '|---|---|---|---|---|',
              f"| {len(linhas)} | {100*len(lidos)/len(linhas):.1f}% | {100*pt:.1f}% | {100*len(certos)/len(linhas):.1f}% | {np.mean([x[4] for x in f1s]):.3f} |",
              '', '| Valor (cm) | n | Precisao | Recall | F1 |', '|---|---|---|---|---|']
        L += [f'| {c} | {n} | {p:.3f} | {r:.3f} | {f:.3f} |' for c, n, p, r, f in f1s]
        L += ['', '(OCR sozinho; a politica de acordo OCR+classificador da V2.6 aceitou 70,4% com 0 erros no mesmo gabarito.)']
    else:
        L += ['**nao calculado** (falta `--metro-csv`, o `por_numero.csv` do `avaliar_ocr_metro.py`).']
    L += ['', '## 4. Cota encontrada', '']
    arqs = sorted(glob.glob(os.path.join(a.pasta, '**', 'resultado.json'), recursive=True)) if a.pasta else []
    ref = {}
    if a.referencia and os.path.exists(a.referencia):
        for l in csv.DictReader(open(a.referencia, encoding='utf-8')):
            if l.get('cota_cm_referencia', '').strip():
                ref[l['id'].strip()] = float(l['cota_cm_referencia'].replace(',', '.'))
    cotas, erros, tempos, linhas_ag = {}, [], [], 0
    for f in arqs:
        r = json.load(open(f, encoding='utf-8')); idr = r.get('id') or os.path.basename(os.path.dirname(f))
        tempos.append((r.get('tempos') or {}).get('total_s') or 0); linhas_ag += bool(r.get('linha_agua'))
        if r.get('cota_cm') is not None:
            cotas[idr] = r['cota_cm']
            if idr in ref:
                erros.append(r['cota_cm']-ref[idr])
    n = len(arqs)
    L += [f'Fotos processadas: {n}; com linha d\'agua: {linhas_ag}; **cobertura da cota** (cota emitida): {len(cotas)}/{n} = {100*len(cotas)/max(n, 1):.1f}%.']
    if cotas:
        L += ['', '| id | cota emitida (cm) | referencia (cm) | erro (cm) |', '|---|---|---|---|']
        L += [f"| {k[:12]} | {v:.2f} | {_f(ref.get(k), 2)} | {_f(v-ref[k], 2) if k in ref else '—'} |" for k, v in cotas.items()]
    if erros:
        q = _quantis(erros)
        L += ['', '| n | vies (cm) | MAE (cm) | RMSE (cm) | p90 (cm) | <=1 cm | <=2 cm | <=5 cm |', '|---|---|---|---|---|---|---|---|',
              f"| {len(erros)} | {q['vies']} | {q['MAE']} | {q['RMSE']} | {q['p90_abs']} | {q['dentro_de_1cm_%']}% | {q['dentro_de_2cm_%']}% | {q['dentro_de_5cm_%']}% |",
              '', f"Precisao entre as cotas emitidas (erro <= 2 cm): {q['dentro_de_2cm_%']}%."]
    else:
        L += ['', '**Erro da cota (MAE, RMSE, vies, p90): nao calculavel sem a leitura de campo.** Preencha o arquivo '
              '`referencia_cota_modelo.csv` (gerado ao lado) e rode de novo com `--referencia`.']
    if arqs:
        ids = [(json.load(open(f, encoding='utf-8')).get('id') or os.path.basename(os.path.dirname(f))) for f in arqs]
        os.makedirs(a.saida, exist_ok=True)
        with open(os.path.join(a.saida, 'referencia_cota_modelo.csv'), 'w', encoding='utf-8', newline='') as fh:
            fh.write('id,cota_cm_referencia\n' + ''.join(f'{i},\n' for i in ids))
    L += ['', f'Tempo medio por foto: {np.mean(tempos):.0f} s' if tempos else '']
    texto = '\n'.join(L)
    os.makedirs(a.saida, exist_ok=True)
    open(os.path.join(a.saida, 'relatorio_metricas.md'), 'w', encoding='utf-8').write(texto)
    print(texto); print(f"\n[salvo em {os.path.join(a.saida, 'relatorio_metricas.md')}]")


def principal():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    d = sp.add_parser('deteccao')
    d.add_argument('--lote', nargs=2, action='append', metavar=('XML', 'PASTA'), required=True)
    d.add_argument('--modo', choices=['pesos', 'ensemble'], default='pesos')
    d.add_argument('--pesos', nargs='+', default=['modelos/YOLO11n.pt', 'modelos/YOLO11s.pt', 'modelos/YOLO26n.pt'])
    d.add_argument('--modelos', default='modelos'); d.add_argument('--imgsz', type=int, default=640)
    d.add_argument('--lista-teste', help='txt com 1 nome de imagem por linha: so as imagens que o YOLO NAO viu no treino');
    d.add_argument('--device', default='cpu'); d.add_argument('--limite', type=int, default=0)
    d.add_argument('--lado-max', type=int, default=1600); d.add_argument('--saida', default='metricas_deteccao')
    m = sp.add_parser('metro'); m.add_argument('--csv', required=True)
    r = sp.add_parser('resultados'); r.add_argument('--pasta', required=True); r.add_argument('--referencia')
    g = sp.add_parser('relatorio', help='tabela unica com TODAS as metricas dos 5 itens')
    g.add_argument('--deteccao-json'); g.add_argument('--chave'); g.add_argument('--metro-csv')
    g.add_argument('--pasta'); g.add_argument('--referencia'); g.add_argument('--saida', default='metricas_relatorio')
    a = ap.parse_args()
    {'deteccao': cmd_deteccao, 'metro': cmd_metro, 'resultados': cmd_resultados, 'relatorio': cmd_relatorio}[a.cmd](a)


if __name__ == '__main__':
    principal()
