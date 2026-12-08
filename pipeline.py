"""CotaVis PI-I V2.3: interface operacional para uma imagem nova, sem dataset.

Dois processos persistentes (YOLO e OCR) em ambientes Python separados.
Nao treina, nao detecta linha d'agua e nao calcula cota.
"""
from __future__ import annotations
import argparse, io, json, os, subprocess, sys, threading, time, uuid
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

VERSAO = 'PI1-operacional-2.6.7'
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
MAX_BYTES = 20*1024*1024
MAX_PIXELS = 20_000_000
MODELOS = ('YOLO11n', 'YOLO11s', 'YOLO26n')
CORES = {'suporte_regua': '#2288ff', 'regua': '#00aa55', 'numero_regua': '#ff9900'}
CAMPOS_CANDIDATO = ('id_candidato', 'texto', 'confianca_maxima', 'categoria', 'box_imagem',
                    'poligono_imagem', 'precisao_espacial', 'id_regua', 'associacao_status',
                    'alertas', 'texto_ocr_original', 'confianca_ocr_original',
                    'metodo_decisao', 'alternativas')
CAMPOS_DET = ('id_objeto', 'classe_id', 'classe', 'confianca', 'box', 'id_suporte',
              'id_regua', 'status_associacao')

sys.path.insert(0, str(BASE))


# Lado maior (px) da imagem usada em TODO o processamento. 1280-1600 e o regime em que o
# YOLO, o OCR e o metro foram medidos; fotos de 8 MP levaram 37 min so no OCR (V2.6).
# COTAVIS_LADO_MAX=0 desliga. Coordenadas do resultado ficam na imagem processada
# (imagem.escala_processamento converte para a original).
LADO_MAX = int(os.environ.get('COTAVIS_LADO_MAX', '1600'))


def prepare(data, path):
    """Valida a imagem, aplica a orientacao EXIF, reduz se maior que LADO_MAX e grava PNG sem metadados.
    Devolve (largura, altura) da imagem processada; os dados da original ficam em prepare.ultima."""
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Imagem vazia ou superior a 20 MiB')
    with Image.open(io.BytesIO(data)) as im:
        if im.format not in ('JPEG', 'PNG', 'WEBP'):
            raise ValueError('Formato permitido: JPEG, PNG, WEBP')
        if im.width*im.height > MAX_PIXELS:
            raise ValueError('Imagem superior a 20 megapixels')
        im = ImageOps.exif_transpose(im).convert('RGB')
        original = im.size
        if LADO_MAX and max(im.size) > LADO_MAX:
            f = LADO_MAX/max(im.size)
            im = im.resize((max(1, round(im.width*f)), max(1, round(im.height*f))), Image.LANCZOS)
        im.save(path, format='PNG')
    prepare.ultima = {'original': original, 'processada': im.size,
                      'escala': round(im.width/original[0], 6)}
    return im.size


def wait_json(path, proc, timeout):
    until = time.monotonic()+timeout
    while time.monotonic() < until:
        if path.is_file():
            obj = json.loads(path.read_text(encoding='utf-8'))
            if not obj.get('ok'):
                raise RuntimeError(obj.get('erro', 'Falha no worker'))
            return obj
        if proc.poll() is not None:
            raise RuntimeError(f'Worker encerrou ({proc.returncode}); consulte logs')
        time.sleep(.1)
    raise TimeoutError('Tempo limite excedido; consulte logs do worker')


class Worker:
    def __init__(self, role, python, models, logs, device, timeout, log_nome=None):
        self.role = role; self.timeout = timeout; self.proc = None
        self.log = (logs/((log_nome or role)+'.log')).open('wb')
        try:
            ready = logs/((log_nome or role)+'_ready.json')
            self.proc = subprocess.Popen(
                [str(python), '-u', str(BASE/'worker.py'), role, str(ready), str(models), device],
                stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', cwd=BASE)
            wait_json(ready, self.proc, timeout)
        except BaseException:
            self.close(); raise

    def run(self, job):
        out = job/(self.role+'.json')
        if out.exists():
            out.unlink()
        self.proc.stdin.write(json.dumps({'job': str(job)})+'\n'); self.proc.stdin.flush()
        return wait_json(out, self.proc, self.timeout)

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.write('{"stop":true}\n'); self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill(); self.proc.wait()
        if self.proc is not None and self.proc.stdin:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        self.log.close()


def default_python(name):
    exe = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
    for base in (ROOT, ROOT.parent):
        p = base/name/exe
        if p.is_file():
            return p
    return ROOT/name/exe


class Pipeline:
    """Criar uma vez; processar(bytes) e bloqueante e serializado por lock."""

    def __init__(self, python_yolo, python_ocr, model_dir, output, device='auto', timeout=3600):
        self.output = Path(output).resolve(); self.output.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock(); self.workers = []; self.closed = False
        model_dir = Path(model_dir).resolve()
        for n in MODELOS:
            if not (model_dir/(n+'.pt')).is_file():
                raise FileNotFoundError(model_dir/(n+'.pt'))
        logs = self.output/('sessao_'+uuid.uuid4().hex); logs.mkdir()
        self._cfg = (Path(python_ocr).resolve(), model_dir, logs, device, timeout)
        try:
            for role, py in (('yolo', python_yolo), ('ocr', python_ocr)):
                self.workers.append(Worker(role, Path(py).resolve(), model_dir, logs, device, timeout))
        except BaseException:
            self.close(); raise

    def close(self):
        self.closed = True
        for w in reversed(self.workers):
            w.close()
        self.workers = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def processar(self, data: bytes):
        with self.lock:
            if self.closed:
                raise RuntimeError('Pipeline encerrado')
            job = self.output/uuid.uuid4().hex; job.mkdir(); start = time.perf_counter()
            try:
                width, height = prepare(data, job/'entrada.png')
            except Exception:
                import shutil; shutil.rmtree(job, ignore_errors=True); raise
            try:
                y = self.workers[0].run(job)
                try:
                    if not tem_regua_forte(y):
                        # foto sem regua (teclado, mesa...): nao gasta ~15 min de OCR e nao expoe o Paddle a entradas
                        # sem sentido (as fotos 8 e 9 do app derrubaram o OCR).
                        o = ocr_vazio()
                    else:
                        o = self.workers[1].run(job)
                except (BrokenPipeError, RuntimeError) as e:
                    # O OCR (Paddle) as vezes cai com 0xC0000005 no Windows. Reinicia SO o worker do OCR,
                    # com menos threads, e repete a etapa uma vez (o resultado do YOLO e reaproveitado).
                    if 'Worker encerrou' not in str(e) and not isinstance(e, BrokenPipeError):
                        raise
                    py, model_dir, logs, device, timeout = self._cfg
                    self.workers[1].close()
                    antigo = os.environ.get('COTAVIS_OCR_THREADS')
                    os.environ['COTAVIS_OCR_THREADS'] = '2'
                    try:
                        self.workers[1] = Worker('ocr', py, model_dir, logs, device, timeout, log_nome='ocr_retry')
                    finally:
                        if antigo is None:
                            os.environ.pop('COTAVIS_OCR_THREADS', None)
                        else:
                            os.environ['COTAVIS_OCR_THREADS'] = antigo
                    o = self.workers[1].run(job)
            except (TimeoutError, BrokenPipeError, RuntimeError):
                # Um worker travado ou morto nao pode ser reutilizado.
                self.close(); raise
            info = dict(prepare.ultima)
            result = montar_resultado(job, y, o, width, height, time.perf_counter()-start, info)
            desenhar_deteccoes(job, result)
            salvar_resultado(job/'resultado.json', result)
            return result


CONF_MIN_REGUA = float(os.environ.get('COTAVIS_CONF_MIN_REGUA', '0.35'))


def tem_regua_forte(y):
    """True se o YOLO achou ao menos uma regua com confianca >= COTAVIS_CONF_MIN_REGUA."""
    d = (y.get('resultado') or {}).get('deteccoes_finais') or []
    return any(x.get('classe_id') == 1 and float(x.get('confianca') or 0) >= CONF_MIN_REGUA for x in d)


def ocr_vazio():
    """Saida do OCR quando ele e dispensado (nenhuma regua confiavel)."""
    return {'ok': True, 'tempo_segundos': 0.0, 'resultado': {
        'status': 'PROCESSADA_NAO_VALIDADA', 'candidatos': [], 'reguas_creditadas': [], 'reguas_pendentes': [],
        'sequencias_centimetricas': [], 'hipoteses_contextuais': [], 'transicoes': [],
        'erros': ['OCR_DISPENSADO_SEM_REGUA_CONFIAVEL'], 'tempos_etapas': {}, 'metro_ocr': [],
        'decisoes_contextuais_v2': [], 'comparacao_antes_contexto_v2': {}, 'reguas_caixas_agregadas': []}}


def montar_resultado(job, y, o, width, height, total_s, info_entrada=None):
    from nucleo.consolidacao_v23 import consolidar_reguas, resumo_para_app
    r = o['resultado']; d = y['resultado']['deteccoes_finais']
    tem = any(x['classe_id'] == 1 for x in d)
    cands = r['candidatos']

    def simples(c):
        return {k: c.get(k) for k in CAMPOS_CANDIDATO}

    def cat(nome):
        return [simples(c) for c in cands if c['categoria'] == nome]

    result = {
        'versao': VERSAO, 'id': job.name, 'status': r['status'], 'validacao': 'NAO_VALIDADO',
        'tem_regua': tem,
        'status_deteccao': 'REGUA_DETECTADA_CANDIDATA' if tem else 'SEM_REGUA_DETECTADA',
        'imagem': {'largura': width, 'altura': height,
                   'referencial': 'pixels da imagem processada (apos EXIF e reducao), origem superior esquerda, xyxy',
                   'largura_original': (info_entrada or {}).get('original', (width, height))[0],
                   'altura_original': (info_entrada or {}).get('original', (width, height))[1],
                   'escala_processamento': (info_entrada or {}).get('escala', 1.0)},
        'deteccoes': [{k: x.get(k) for k in CAMPOS_DET} for x in d],
        'identificadores_metricos': cat('IDENTIFICADOR_METRICO_CANDIDATO'),
        'marcacoes_centimetricas': cat('MARCACAO_CENTIMETRICA_CANDIDATA'),
        'hipoteses_metricas': cat('HIPOTESE_METRICA_RECUPERADA_REVISAR'),
        'marcacoes_inferidas': inferidas(r),
        'reguas_creditadas': r['reguas_creditadas'], 'reguas_pendentes': r['reguas_pendentes'],
        'sequencias_centimetricas': r['sequencias_centimetricas'],
        'hipoteses_contextuais': r['hipoteses_contextuais'], 'transicoes': r['transicoes'],
        'erros_parciais': r['erros'], 'linha_agua': None, 'cota_cm': None,
        'tempos': {'yolo_s': y['tempo_segundos'], 'geometria_ocr_s': o['tempo_segundos'],
                   **r.get('tempos_etapas', {}), 'total_s': round(total_s, 3)},
        'arquivos': {'imagem_normalizada': 'entrada.png', 'ocr': 'visualizacoes/04_todos/entrada.png',
                     'deteccoes': 'deteccoes.png', 'consolidado': 'visualizacoes/05_consolidado/entrada.png',
                     'v22': 'visualizacoes/06_v22/entrada.png'},
        'decisoes_contextuais_v2': r.get('decisoes_contextuais_v2', []),
        'comparacao_antes_contexto_v2': r.get('comparacao_antes_contexto_v2', {}),
        'reguas_caixas_agregadas': r.get('reguas_caixas_agregadas', []),
    }
    for chave in ('regioes_escala_v22', 'marcadores_fisicos_v22', 'sequencias_fisicas_v22',
                  'identificadores_metricos_v22', 'unioes_metricas_v22', 'diagnostico_v22'):
        result[chave] = r.get(chave)
    consolidar_reguas(result)
    try:
        from nucleo import metro_v26
        lidos = metro_v26.aplicar_identificadores(result, r.get('metro_ocr'), y['resultado'].get('metro_leve'))
        result['metro_v26'] = {'aceitos': lidos, 'avisos': (y['resultado'].get('metro_leve_avisos') or [])
                               +([r['metro_ocr_erro']] if r.get('metro_ocr_erro') else [])}
    except Exception as e:
        result['erros_parciais'] = list(result.get('erros_parciais') or [])+[f'metro_v26: {type(e).__name__}']
    try:
        from nucleo.nivel_v25 import estimar_nivel
        linhas, niveis, cota, motivos = estimar_nivel(result)
        result['linha_agua'] = linhas or None
        result['niveis_na_regua'] = niveis
        result['cota_cm'] = cota
        result['motivos_sem_cota_v25'] = motivos
    except Exception as e:
        result['niveis_na_regua'] = []
        result['motivos_sem_cota_v25'] = ['ERRO_NO_CALCULO_DO_NIVEL']
        result['erros_parciais'] = list(result.get('erros_parciais') or [])+[f'nivel_v25: {type(e).__name__}']
    result['resumo'] = resumo_para_app(result)
    return result


def inferidas(r):
    """Valores obtidos por contagem de 2 cm a partir de ancoras lidas; nao sao leituras."""
    saida = []
    for m in r.get('marcadores_fisicos_v22') or []:
        if m.get('status') != 'VALOR_INFERIDO_ARITMETICA':
            continue
        saida.append({
            'id_marcador': m['id_marcador'], 'texto': m['hipotese'], 'box_imagem': m['box_imagem'],
            'poligono_imagem': m['poligono_imagem'], 'precisao_espacial': m['precisao_espacial'],
            'id_regua': m.get('id_regua'), 'id_sequencia': m.get('id_sequencia'),
            'passos_da_ancora': m.get('passos_da_ancora'), 'lance_relativo': m.get('lance_relativo', 0),
            'ancoras': m.get('ancoras'),
            'leitura_ocr_concorda': m.get('suporte_ocr_fraco', False),
            'metodo': 'CONTAGEM_ARITMETICA_2CM', 'validacao': 'NAO_VALIDADO',
            'alertas': ['VALOR_INFERIDO_NAO_LIDO_PELO_OCR', 'NAO_VALIDADO']})
    return saida


def desenhar_deteccoes(job, result):
    with Image.open(job/'entrada.png') as im:
        draw = ImageDraw.Draw(im); w = result['imagem']['largura']
        for x in result['deteccoes']:
            b = x['box']; c = CORES.get(x['classe'], 'white')
            draw.rectangle(b, outline=c, width=max(2, w//500))
            draw.text((b[0], max(0, b[1]-14)), f"{x['classe']} {x['id_objeto']}", fill=c)
        im.save(job/'deteccoes.png')


def salvar_resultado(path, result):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def args_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--python-yolo', default=default_python('.venv'))
    p.add_argument('--python-ocr', default=default_python('.venv_paddleocr'))
    p.add_argument('--modelos', default=BASE/'modelos'); p.add_argument('--saida', default=BASE/'resultados')
    p.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    p.add_argument('--timeout', type=int, default=3600)
    return p


def build(a):
    return Pipeline(a.python_yolo, a.python_ocr, a.modelos, a.saida, a.device, a.timeout)


if __name__ == '__main__':
    p = args_parser(); p.add_argument('imagem', type=Path); a = p.parse_args()
    with build(a) as pipe:
        res = pipe.processar(a.imagem.read_bytes())
        print(json.dumps({'id': res['id'], 'status': res['status'], 'deteccoes': len(res['deteccoes']),
                          'reguas': res['resumo']['reguas_distintas'],
                          'metricos': len(res['identificadores_metricos']),
                          'cm': len(res['marcacoes_centimetricas']), 'tempos': res['tempos'],
                          'resultado': str(Path(a.saida).resolve()/res['id']/'resultado.json')},
                         ensure_ascii=False, indent=2))
