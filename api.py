"""API de referencia CotaVis V2.3 para o app (FastAPI).

Fluxo assincrono: POST /v1/analises -> 202 com id; GET /v1/analises/{id} ate CONCLUIDO.
Uma analise leva de segundos a varios minutos em CPU; o app nunca deve esperar na requisicao.

Variaveis de ambiente: COTAVIS_API_KEY, COTAVIS_PYTHON_YOLO, COTAVIS_PYTHON_OCR,
COTAVIS_MODELOS, COTAVIS_SAIDA, COTAVIS_DEVICE (auto|cpu), COTAVIS_TIMEOUT (s por etapa),
COTAVIS_RETENCAO_H (horas de retencao dos resultados), COTAVIS_FILA_MAX.
Execucao: uvicorn api:app --host 0.0.0.0 --port 8000   (um unico processo/worker uvicorn)
"""
from __future__ import annotations
import hmac, json, logging, os, re, shutil, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
import pipeline as pl

log = logging.getLogger('cotavis.api')
ID_RE = re.compile(r'^[0-9a-f]{32}$')
IMAGENS = {'original': 'entrada.png', 'deteccoes': 'deteccoes.png',
           'ocr': 'visualizacoes/04_todos/entrada.png',
           'consolidado': 'visualizacoes/05_consolidado/entrada.png',
           'v22': 'visualizacoes/06_v22/entrada.png'}
ATIVOS = ('NA_FILA', 'PROCESSANDO')


def criar_pipeline():
    e = os.environ
    return pl.Pipeline(e.get('COTAVIS_PYTHON_YOLO', str(pl.default_python('.venv'))),
                       e.get('COTAVIS_PYTHON_OCR', str(pl.default_python('.venv_paddleocr'))),
                       e.get('COTAVIS_MODELOS', str(pl.BASE/'modelos')),
                       e.get('COTAVIS_SAIDA', str(pl.BASE/'resultados')),
                       e.get('COTAVIS_DEVICE', 'auto'), int(e.get('COTAVIS_TIMEOUT', '3600')))


class Estado:
    """Fila, pipeline e persistencia de status em disco (sobrevive a reinicios)."""

    def __init__(self, fabrica):
        self.fabrica = fabrica; self.pipe = None; self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1); self.jobs = {}
        self.saida = Path(os.environ.get('COTAVIS_SAIDA', str(pl.BASE/'resultados'))).resolve()
        self.dir_jobs = self.saida/'_jobs'; self.dir_jobs.mkdir(parents=True, exist_ok=True)
        self.fila_max = int(os.environ.get('COTAVIS_FILA_MAX', '2'))
        self.retencao_s = float(os.environ.get('COTAVIS_RETENCAO_H', '24'))*3600
        self._recuperar()

    def _recuperar(self):
        for f in self.dir_jobs.glob('*.json'):
            try:
                j = json.loads(f.read_text(encoding='utf-8'))
                if j.get('status') in ATIVOS:
                    j.update(status='INTERROMPIDO', erro='Servidor reiniciado durante a analise.')
                    self._gravar(f.stem, j)
                self.jobs[f.stem] = j
            except Exception:
                log.exception('job ilegivel %s', f)

    def _gravar(self, jid, j):
        tmp = self.dir_jobs/(jid+'.tmp')
        tmp.write_text(json.dumps(j, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, self.dir_jobs/(jid+'.json'))

    def set(self, jid, **kw):
        with self.lock:
            j = dict(self.jobs.get(jid, {})); j.update(kw); self.jobs[jid] = j; self._gravar(jid, j)

    def limpar_antigos(self):
        agora = time.time()
        with self.lock:
            velhos = [k for k, j in self.jobs.items()
                      if j.get('status') not in ATIVOS and agora-j.get('fim_ts', agora) > self.retencao_s]
        for k in velhos:
            self.remover(k)

    def remover(self, jid):
        with self.lock:
            j = self.jobs.pop(jid, None)
        (self.dir_jobs/(jid+'.json')).unlink(missing_ok=True)
        pid = (j or {}).get('id_pipeline')
        if pid and ID_RE.match(pid):
            shutil.rmtree(self.saida/pid, ignore_errors=True)

    def pipeline(self):
        if self.pipe is None or self.pipe.closed:
            self.pipe = self.fabrica()
        return self.pipe

    def executar(self, jid, data):
        self.set(jid, status='PROCESSANDO', inicio_ts=time.time())
        try:
            r = self.pipeline().processar(data)
            falha = r['status'] == 'FALHA_TOTAL'
            self.set(jid, status='FALHA' if falha else 'CONCLUIDO', id_pipeline=r['id'],
                     resultado=r, fim_ts=time.time(),
                     **({'erro': 'Falha total do OCR/geometria.'} if falha else {}))
        except Exception:
            log.exception('Falha na analise %s', jid)
            self.set(jid, status='FALHA', fim_ts=time.time(),
                     erro='Falha no processamento; consulte os logs do servidor.')

    def encerrar(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        if self.pipe is not None:
            self.pipe.close()


def criar_app(fabrica=criar_pipeline):
    @asynccontextmanager
    async def lifespan(app):
        app.state.e = Estado(fabrica)
        try:
            yield
        finally:
            app.state.e.encerrar()

    app = FastAPI(title='CotaVis PI-I', version=pl.VERSAO, lifespan=lifespan)

    def auth(x_api_key: str | None = Header(default=None)):
        chave = os.environ.get('COTAVIS_API_KEY')
        if chave and not hmac.compare_digest(x_api_key or '', chave):
            raise HTTPException(401, 'Chave de API ausente ou invalida')

    def job_ou_404(jid):
        if not ID_RE.match(jid):
            raise HTTPException(404, 'Analise nao encontrada')
        with app.state.e.lock:
            j = app.state.e.jobs.get(jid)
        if j is None:
            raise HTTPException(404, 'Analise nao encontrada')
        return j

    @app.get('/health')
    def health():
        e = app.state.e
        with e.lock:
            ativos = sum(j.get('status') in ATIVOS for j in e.jobs.values())
        return {'status': 'ok', 'versao': pl.VERSAO, 'motores_prontos': e.pipe is not None and not e.pipe.closed,
                'analises_ativas': ativos, 'linha_agua': False, 'cota': False}

    @app.post('/v1/analises', status_code=202, dependencies=[Depends(auth)])
    async def enviar(imagem: UploadFile = File(...)):
        e = app.state.e
        data = await imagem.read(pl.MAX_BYTES+1); await imagem.close()
        if not data or len(data) > pl.MAX_BYTES:
            raise HTTPException(413, 'Imagem vazia ou maior que 20 MiB')
        try:  # rejeita arquivo invalido ja na submissao (400), nao depois de 20 min na fila
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data)) as im:
                if im.format not in ('JPEG', 'PNG', 'WEBP'):
                    raise ValueError
                if im.width*im.height > pl.MAX_PIXELS:
                    raise ValueError
        except Exception:
            raise HTTPException(400, 'Imagem invalida. Use JPEG, PNG ou WEBP de ate 20 megapixels.')
        e.limpar_antigos()
        jid = uuid.uuid4().hex
        with e.lock:
            if sum(j.get('status') in ATIVOS for j in e.jobs.values()) >= e.fila_max:
                raise HTTPException(429, 'Fila cheia; tente novamente depois')
            e.jobs[jid] = {'status': 'NA_FILA', 'criado_ts': time.time()}
        e._gravar(jid, e.jobs[jid])
        e.pool.submit(e.executar, jid, data)
        return {'id': jid, 'status': 'NA_FILA', 'consulta': f'/v1/analises/{jid}'}

    @app.get('/v1/analises/{jid}', dependencies=[Depends(auth)])
    def consultar(jid: str):
        j = dict(job_ou_404(jid))
        if j.get('status') == 'PROCESSANDO' and 'inicio_ts' in j:
            j['decorrido_s'] = round(time.time()-j['inicio_ts'], 1)
        return {k: v for k, v in j.items() if not k.endswith('_ts')}

    @app.get('/v1/analises/{jid}/imagem/{tipo}', dependencies=[Depends(auth)])
    def imagem_resultado(jid: str, tipo: str):
        j = job_ou_404(jid)
        if tipo not in IMAGENS:
            raise HTTPException(404, 'Tipo inexistente')
        pid = j.get('id_pipeline')
        if not pid or not ID_RE.match(pid):
            raise HTTPException(404, 'Resultado indisponivel')
        p = app.state.e.saida/pid/IMAGENS[tipo]
        if not p.is_file():
            raise HTTPException(404, 'Imagem indisponivel')
        return FileResponse(p, media_type='image/png')

    @app.delete('/v1/analises/{jid}', status_code=204, dependencies=[Depends(auth)])
    def apagar(jid: str):
        j = job_ou_404(jid)
        if j.get('status') in ATIVOS:
            raise HTTPException(409, 'Analise em andamento')
        app.state.e.remover(jid)

    return app


app = criar_app()
