"""Mede o erro da linha d'agua (borda inferior da regua do YOLO) contra a
anotacao `linha_agua` do CVAT. Roda no ambiente do YOLO (ultralytics).

Uso (PowerShell, ambiente do YOLO):
  python ferramentas\\avaliar_linha_agua.py --xml annotations.xml --imagens PASTA_IMAGENS ^
      --peso modelos\\YOLO11s.pt --imgsz 640 --saida erro_linha_agua.csv

Para cada linha d'agua ligada a uma regua anotada, procura a caixa `regua`
prevista com maior IoU (>=0,4) e mede (borda inferior - vies) - linha anotada.
Imprime vies, MAE, mediana e p90 em pixels e em fracao da largura da regua.
"""
import argparse, csv, os, xml.etree.ElementTree as ET
import numpy as np

VIES = 0.06


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1-x0)*max(0, y1-y0)
    u = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i
    return i/u if u > 0 else 0


def achar(pasta, nome):
    p = os.path.join(pasta, nome)
    if os.path.exists(p):
        return p
    base = os.path.splitext(nome)[0]
    for f in os.listdir(pasta):
        if os.path.splitext(f)[0] == base:
            return os.path.join(pasta, f)


def pares(xml):
    for im in ET.parse(xml).getroot().findall('image'):
        reg, agua = [], []
        for e in im:
            if e.tag == 'box' and e.get('label') == 'regua':
                reg.append([float(e.get(k)) for k in ('xtl', 'ytl', 'xbr', 'ybr')])
            elif e.tag == 'polyline' and e.get('label') == 'linha_agua':
                pts = [tuple(map(float, p.split(','))) for p in e.get('points').split(';')]
                agua.append(pts)
        for a in agua:
            cx, cy = np.mean([p[0] for p in a]), np.mean([p[1] for p in a])
            h = [g for g in reg if g[0]-.5*(g[2]-g[0]) <= cx <= g[2]+.5*(g[2]-g[0]) and g[1]-20 <= cy <= g[3]+20]
            if len(h) == 1:
                yield im.get('name'), h[0], cy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xml', required=True); ap.add_argument('--imagens', required=True)
    ap.add_argument('--peso', required=True); ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--saida', default='erro_linha_agua.csv')
    a = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(a.peso); cache = {}; linhas = []
    for nome, box, y in pares(a.xml):
        p = achar(a.imagens, nome)
        if not p:
            continue
        if p not in cache:
            r = m.predict(p, imgsz=a.imgsz, conf=0.05, iou=0.7, verbose=False)[0]
            cache[p] = [(c, b) for c, b in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist()) if int(c) == 1]
        c = [b for _, b in cache[p]]
        if not c:
            linhas.append((nome, None, None)); continue
        d = max(c, key=lambda b: iou(b, box))
        if iou(d, box) < .4:
            linhas.append((nome, None, None)); continue
        w = d[2]-d[0]
        linhas.append((nome, d[3]-VIES*w-y, w))
    ok = [(n, e, w) for n, e, w in linhas if e is not None]
    e = np.array([x[1] for x in ok]); w = np.array([x[2] for x in ok])
    with open(a.saida, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows([('imagem', 'erro_px', 'largura_regua_px')]+linhas)
    print(f'pares {len(linhas)}  sem deteccao {len(linhas)-len(ok)}')
    print(f'erro px: vies {e.mean():.2f}  MAE {np.abs(e).mean():.2f}  mediana {np.median(np.abs(e)):.2f}  p90 {np.percentile(np.abs(e), 90):.1f}')
    print(f'fracao da largura: MAE {(np.abs(e)/w).mean():.3f}  p90 {np.percentile(np.abs(e)/w, 90):.3f}')


if __name__ == '__main__':
    main()
