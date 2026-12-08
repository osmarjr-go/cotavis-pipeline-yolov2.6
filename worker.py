"""Processo persistente: cada ambiente importa somente suas bibliotecas (V2.3)."""
import sys, json, time, traceback, os
from pathlib import Path


def write(p, data):
    from nucleo.ocr2742 import json_text
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json_text(data), encoding='utf-8')
    os.replace(tmp, p)


def run_yolo(mod, models, path, job, leve=None):
    from nucleo.qualidade_v2 import detectar_avancado
    from nucleo.qualidade_v22 import consolidar_numeros
    im = mod.ler_imagem(path)
    detections, treatments, initial, final, raw = detectar_avancado(mod, models, im)
    # V2.2: une caixas de numeral duplicadas antes do OCR.
    uniao, auditoria = consolidar_numeros(detections)
    # V2.6: leitura leve (HOG+SVM) do numero de metro; nunca derruba o worker.
    metro_leve, metro_avisos = [], []
    try:
        from nucleo import metro_v26 as mv
        modelos, metro_avisos = leve if leve is not None else ({}, ['modelos leves nao carregados'])
        for d in mv.caixas_de_numeros(uniao):
            metro_leve.append({'box': d['box'], **mv.ler_leve(im, d['box'], modelos)})
    except Exception as e:
        metro_avisos = list(metro_avisos)+[f'metro_leve: {type(e).__name__}: {str(e)[:120]}']
    return dict(metro_leve=metro_leve, metro_leve_avisos=metro_avisos, imagem=path.name, caminho_imagem=str(path),
                largura=int(im.shape[1]), altura=int(im.shape[0]),
                tratamentos=treatments, deteccoes_finais=uniao,
                deteccoes_anteriores_v22=detections, unioes_metricas_v22=auditoria,
                deteccoes_wbf_brutas=raw,
                resultado={'motivos_iniciais': initial, 'motivos_finais': final})


def run_ocr(geo, ocr, engine, record, job):
    from nucleo.qualidade_v2 import reconhecer_avancado
    from nucleo.qualidade_v22 import aprimorar_ocr
    t0 = time.perf_counter()
    r = reconhecer_avancado(geo, ocr, engine, record, job)
    t1 = time.perf_counter()
    r = aprimorar_ocr(record, r, engine, job)
    t2 = time.perf_counter()
    # V2.6: leitura do numero de metro por votacao de variantes (REC do Paddle).
    r['metro_ocr'] = []
    try:
        import cv2
        from nucleo import metro_v26 as mv
        im = cv2.imread(str(job/'entrada.png'))
        for d in mv.caixas_de_numeros(record.get('deteccoes_finais') or []):
            try:
                r['metro_ocr'].append({'box': d['box'], **mv.ler_ocr(im, d['box'], engine.recognize)})
            except Exception as e:
                r['metro_ocr'].append({'box': d['box'], 'status': 'ERRO_OCR_METRO', 'valor_cm': None,
                                       'erro': f'{type(e).__name__}: {str(e)[:120]}'})
    except Exception as e:
        r['metro_ocr_erro'] = f'{type(e).__name__}: {str(e)[:120]}'
    r['tempos_etapas'] = {'ocr_v21_s': round(t1-t0, 3),
                          'ocr_v22_s': round(t2-t1, 3),
                          'ocr_metro_s': round(time.perf_counter()-t2, 3)}
    return r


def main():
    role = sys.argv[1]; ready = Path(sys.argv[2]); model_dir = Path(sys.argv[3]); device = sys.argv[4]
    try:
        if role == 'yolo':
            from nucleo import deteccao25 as mod
            mod.MODELOS = {n: model_dir/(n+'.pt') for n in ('YOLO11n', 'YOLO11s', 'YOLO26n')}
            if device == 'cpu':
                mod.DEVICE = 'cpu'
            models = mod.carregar_modelos()
            try:
                from nucleo import metro_v26 as mv
                leve = mv.carregar_leve(Path(os.environ.get('COTAVIS_MODELOS_METRO', str(model_dir/'metro'))))
            except Exception as e:
                leve = ({}, [f'carregar_leve: {type(e).__name__}'])
        elif role == 'ocr':
            from nucleo import geometria26 as geo, ocr2742 as ocr
            engine = ocr.Paddle(int(os.environ.get('COTAVIS_OCR_THREADS', '4')), 8)
            # Os paineis experimentais nao sao necessarios para a API.
            geo.gerar_visualizacao = lambda *a, **k: None
            geo.gerar_painel_comparativo = lambda *a, **k: None
        else:
            raise ValueError('Worker desconhecido')
        write(ready, {'ok': True})
    except Exception as e:
        traceback.print_exc(); write(ready, {'ok': False, 'erro': str(e)}); return 1
    for line in sys.stdin:
        if not line.strip():
            continue
        cmd = json.loads(line)
        if cmd.get('stop'):
            break
        job = Path(cmd['job']); out = job/(role+'.json'); start = time.perf_counter()
        try:
            if role == 'yolo':
                result = run_yolo(mod, models, job/'entrada.png', job, leve)
            else:
                rec = json.loads((job/'yolo.json').read_text(encoding='utf-8'))['resultado']
                result = run_ocr(geo, ocr, engine, rec, job)
            write(out, {'ok': True, 'resultado': result, 'tempo_segundos': time.perf_counter()-start})
        except Exception as e:
            traceback.print_exc(); write(out, {'ok': False, 'erro': str(e)})
    return 0


if __name__ == '__main__':
    sys.exit(main())
