"""Classificador leve (HOG + SVM) do numero de metro, treinado com o seu gabarito.

Serve de comparacao com o OCR: nao precisa de Paddle, so de scikit-image e
scikit-learn (pip install scikit-image scikit-learn). Le o DIGITO do metro
(1-9): na placa, o recorte inteiro; no numero pintado (100, 200...), o terco
esquerdo da caixa (o 1o digito). Pintado com 50 (150, 250) fica de fora: pouco
dado; o '50' vem da regua.

Validacao cruzada AGRUPADA POR IMAGEM. Atencao: varias fotos da mesma estacao
parecem entre si, entao a acuracia pode estar otimista para estacoes novas.

  python ferramentas\\classificador_metro_leve.py ^
     --lote ...\\lote_01\\annotations.xml ...\\lote_01\\imagens_originais ^
     --lote ...\\lote_02\\annotations.xml ...\\lote_02\\imagens_originais ^
     --lote ...\\lote_03\\annotations.xml ...\\lote_03\\imagens_originais ^
     --saida resultados_metro_leve
"""
import argparse, json, os, sys
from collections import Counter
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gabarito_metro import ler_gabarito


def caracteristicas(g):
    from skimage.feature import hog
    im = cv2.imread(g['caminho'])
    if im is None:
        return None
    H, W = im.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in g['box']]
    c = im[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if c.size == 0:
        return None
    if g['tipo'] == 'pintado_3_digitos':
        c = c[:, :max(2, int(c.shape[1]*0.36))]
    c = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    c = cv2.resize(c, (32, 48), interpolation=cv2.INTER_CUBIC if c.shape[0] < 48 else cv2.INTER_AREA).astype(np.float32)
    c = (c-c.mean())/(c.std()+1e-3)
    if np.mean(c[:, :3]) < np.mean(c[16:32, 12:20]):      # normaliza polaridade
        c = -c
    return hog(c, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))


def principal():
    from sklearn.svm import SVC
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    import joblib
    ap = argparse.ArgumentParser()
    ap.add_argument('--lote', nargs=2, action='append', metavar=('XML', 'PASTA_IMAGENS'), required=True)
    ap.add_argument('--saida', default='resultados_metro_leve')
    a = ap.parse_args()
    gab = ler_gabarito([tuple(p) for p in a.lote])
    os.makedirs(a.saida, exist_ok=True)
    resumo = {}
    for tipo in ('placa_1_digito', 'pintado_3_digitos'):
        S = [g for g in gab if g['tipo'] == tipo and g['legibilidade'] in ('legivel', 'parcial')
             and g['valor_cm'] and g['caminho']]
        X, y, grp, alt = [], [], [], []
        for g in S:
            f = caracteristicas(g)
            if f is not None:
                X.append(f); y.append(g['valor_cm']//100); grp.append(g['imagem']); alt.append(g['h'])
        X, y, grp, alt = np.array(X), np.array(y), np.array(grp), np.array(alt)
        pr = np.zeros_like(y)
        for tr, te in GroupKFold(5).split(X, y, grp):
            m = make_pipeline(StandardScaler(), SVC(C=10, kernel='rbf', gamma='scale', class_weight='balanced'))
            m.fit(X[tr], y[tr]); pr[te] = m.predict(X[te])
        grande = alt >= 20
        resumo[tipo] = {
            'n': int(len(y)), 'classes': {int(k): int(v) for k, v in sorted(Counter(y).items())},
            'acuracia_%': round(100*float((pr == y).mean()), 1),
            'acuracia_altura>=20px_%': round(100*float((pr == y)[grande].mean()), 1) if grande.any() else None,
            'acuracia_altura<20px_%': round(100*float((pr == y)[~grande].mean()), 1) if (~grande).any() else None,
            'baseline_classe_mais_comum_%': round(100*float((y == Counter(y).most_common(1)[0][0]).mean()), 1)}
        final = make_pipeline(StandardScaler(), SVC(C=10, kernel='rbf', gamma='scale', class_weight='balanced')).fit(X, y)
        joblib.dump(final, os.path.join(a.saida, f'modelo_{tipo}.joblib'))
    with open(os.path.join(a.saida, 'resumo_leve.json'), 'w', encoding='utf-8') as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    principal()
