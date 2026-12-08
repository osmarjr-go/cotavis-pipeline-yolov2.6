"""Teste de integracao sem pesos: geometria real, YOLO e OCR simulados (V2.3).

Corrigido: a V2.2 usava um falso modulo YOLO sem IMGSZ e falhava desde a V2.
Agora substitui apenas detectar_avancado, deixando o restante do fluxo real.
"""
import io, json, sys, tempfile
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nucleo import geometria26 as geo, ocr2742 as ocr, qualidade_v2
from worker import run_ocr, run_yolo, write
from pipeline import prepare


class FakeOCR:
    batch = 8

    def detect(self, img):
        h, w = img.shape[:2]
        return [(np.array([[w*.25, h*.2], [w*.65, h*.2], [w*.65, h*.35], [w*.25, h*.35]]), .95)]

    def recognize(self, imgs):
        return [('4', .96) for _ in imgs]


class FakeYOLO:
    @staticmethod
    def ler_imagem(path):
        return cv2.imread(str(path))


DET = [dict(id_objeto='S001', classe_id=0, classe='suporte_regua', box=[30., 20., 145., 280.], confianca=.9, id_suporte='', id_regua=''),
       dict(id_objeto='R001', classe_id=1, classe='regua', box=[60., 70., 110., 260.], confianca=.9, id_suporte='S001', id_regua=''),
       dict(id_objeto='N001', classe_id=2, classe='numero_regua', box=[65., 25., 95., 55.], confianca=.9, id_suporte='S001', id_regua='R001')]


def test():
    geo.gerar_visualizacao = lambda *a, **k: None
    geo.gerar_painel_comparativo = lambda *a, **k: None
    original = qualidade_v2.detectar_avancado
    try:
        for det in ([], DET):
            qualidade_v2.detectar_avancado = lambda mod, m, im, d=det: ([dict(x) for x in d], ['P00'], [], [], {})
            with tempfile.TemporaryDirectory() as td:
                job = Path(td); buf = io.BytesIO()
                Image.new('RGB', (200, 300), 'white').save(buf, format='PNG')
                assert prepare(buf.getvalue(), job/'entrada.png') == (200, 300)
                rec = run_yolo(FakeYOLO(), None, job/'entrada.png', job)
                write(job/'yolo.json', {'ok': True, 'resultado': rec})
                r = run_ocr(geo, ocr, FakeOCR(), rec, job)
                write(job/'ocr.json', {'ok': True, 'resultado': r})
                assert r['cota_cm'] is None and not r['linha_agua_detectada']
                assert len(r['reguas_detectadas']) == (1 if det else 0)
                assert not r['erros'], r['erros']
                assert (job/'visualizacoes/04_todos/entrada.png').is_file()
                assert 'ocr_v21_s' in r['tempos_etapas']
                print('Integracao simulada OK:', len(det), 'deteccoes;', len(r['candidatos']), 'candidatos')
    finally:
        qualidade_v2.detectar_avancado = original
    try:
        with tempfile.TemporaryDirectory() as td:
            prepare(b'not image', Path(td)/'x.png')
    except Exception:
        pass
    else:
        raise AssertionError('arquivo invalido aceito')
    ocr.selftest()


if __name__ == '__main__':
    test()
