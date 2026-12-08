"""Testes V2.3 (sem pesos e sem Paddle): python testes/test_v23.py  (ou pytest)."""
import io, json, os, sys, tempfile, time
from pathlib import Path
import cv2, numpy as np
from PIL import Image
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
FIX = RAIZ/'testes'/'fixtures'


def test_consolidar_reguas_foto_real():
    from nucleo.consolidacao_v23 import consolidar_reguas, resumo_para_app
    r = json.load(open(FIX/'resultado_v22_foto_nova_02.json', encoding='utf-8'))
    assert sum(d['classe_id'] == 1 for d in r['deteccoes']) == 4
    consolidar_reguas(r); r['resumo'] = resumo_para_app(r)
    reguas = [d for d in r['deteccoes'] if d['classe_id'] == 1]
    assert [d['id_objeto'] for d in reguas] == ['R002', 'R003', 'R004']
    assert reguas[0]['ids_fundidos'] == ['R001']
    assert r['reguas_pendentes'] == ['R002', 'R003', 'R004']
    assert {m['id_regua'] for m in r['marcacoes_centimetricas']} == {'R002'}
    def valores(o):
        if isinstance(o, dict):
            for v in o.values(): yield from valores(v)
        elif isinstance(o, list):
            for v in o: yield from valores(v)
        else:
            yield o
    assert 'R001' not in set(valores({k: v for k, v in r.items() if k not in ('reguas_fundidas', 'deteccoes')}))
    assert r['resumo']['reguas_distintas'] == 3 and r['resumo']['cota_disponivel'] is False
    # regua em suportes diferentes ou sem sobreposicao nunca funde
    r2 = {'deteccoes': [dict(id_objeto='R1', classe_id=1, confianca=.9, box=[0, 0, 10, 100], id_suporte='S1'),
                        dict(id_objeto='R2', classe_id=1, confianca=.8, box=[0, 90, 10, 190], id_suporte='S1'),
                        dict(id_objeto='R3', classe_id=1, confianca=.8, box=[0, 0, 10, 100], id_suporte='S2')]}
    consolidar_reguas(r2)
    assert len(r2['deteccoes']) == 3 and r2['reguas_fundidas'] == []


def test_periodicidade_espectral():
    from nucleo import qualidade_v22 as q
    p = cv2.imread(str(FIX/'G001_retificada.png'))
    d = q.detectar_tracos(p)
    assert d is not None and d['metodo'] == 'ESPECTRAL_V23' and 7 <= d['passo'] <= 8.5 and len(d['tracos']) >= 60
    rng = np.random.default_rng(1)
    assert all(q.estimar_periodicidade_espectral(rng.random(781)) is None for _ in range(20))
    assert q.estimar_periodicidade_espectral(np.ones(781)) is None
    s = (np.sin(2*np.pi*np.arange(781)/8) > .5).astype(float)
    assert abs(q.estimar_periodicidade_espectral(s)['passo']-8) < .2
    q.autoteste()


def _g001():
    import copy
    d = json.load(open(FIX/'g001_marcadores_v23.json', encoding='utf-8'))
    return copy.deepcopy(d['marcadores']), copy.deepcopy(d['sequencias'])


def _valor(m):
    if m.get('valor_cm') is not None:
        return m['valor_cm']
    return int(m['hipotese']) if m.get('hipotese') else None


def test_aritmetica_foto_real():
    from nucleo import qualidade_v22 as q
    mm, seq = _g001()
    q.propagar_aritmetica(mm, seq)
    a = seq[0]['aritmetica']
    # a contagem atravessa o 00 e segue pelo lance de baixo ate o fim do painel
    assert a['inferidos'] >= 85 and a['conflitos'] == 0
    assert a['lances_atravessados'] == 1
    com = sorted((m for m in mm if m.get('id_sequencia') and _valor(m) is not None),
                 key=lambda m: m['posicao_painel'])
    u = [_valor(m)+100*m.get('lance_relativo', 0) for m in com]
    assert all(x-y == 2 for x, y in zip(u, u[1:]))            # sempre -2 cm por marca
    d = a['alinhamento_dezenas']
    assert d['forca_acima_da_mediana_das_demais'] >= 0.9*d['dezenas']
    # dezenas vermelhas vistas na imagem do painel (posicao aproximada em px)
    ref = {60: 555, 50: 592, 40: 627, 30: 666, 20: 706, 10: 743}
    for m in com:
        if m.get('lance_relativo', 0) == -1 and _valor(m) in ref:
            assert abs(m['posicao_painel']-ref[_valor(m)]) <= 6, (_valor(m), m['posicao_painel'])
    # nada vira "leitura" sem OCR: inferidos ficam so em 'hipotese'
    assert all(m['valor_cm'] is None for m in mm if m['status'] == 'VALOR_INFERIDO_ARITMETICA')


def test_aritmetica_sem_atravessar_lance():
    from nucleo import qualidade_v22 as q
    q.CONFIG['aritmetica_atravessar_lances'] = False
    try:
        mm, seq = _g001()
        q.propagar_aritmetica(mm, seq)
    finally:
        q.CONFIG['aritmetica_atravessar_lances'] = True
    assert {x['motivo'] for x in seq[0]['aritmetica']['paradas']} == {'FIM_DA_FAIXA_0_98'}
    assert seq[0]['aritmetica']['inferidos'] >= 35


def test_nivel_linha_dagua_foto_real():
    from nucleo import qualidade_v22 as q, nivel_v25 as n
    res = json.load(open(FIX/'resultado_v24_foto_nova_02.json', encoding='utf-8'))
    mm, seq = _g001()
    q.propagar_aritmetica(mm, seq)
    res['marcadores_fisicos_v22'], res['sequencias_fisicas_v22'] = mm, seq
    linhas, niveis, cota, motivos = n.estimar_nivel(res)
    assert len(linhas) == 3 and all(l['validacao'] == 'NAO_VALIDADO' for l in linhas)
    g1 = next(x for x in niveis if x['id_grupo'] == 'G001')
    assert g1['lance_relativo'] == -1 and abs(g1['cm_no_lance']) < 3      # base da regua perto do 00 do 2o lance
    assert g1['cota_cm'] is None and cota is None                        # sem identificador de metro lido
    assert 'G001:IDENTIFICADOR_DE_METRO_NAO_LIDO' in motivos
    # com identificador lido ligado ao 00 do topo (lance +1): cota = E*100 + (u - 100*lance_da_marca)
    res['identificadores_metricos_v22'] = [{
        'id_numero': 'N001', 'id_regua': 'R002', 'texto': '5', 'valor_cm_metro': 500,
        'box_imagem': [846, 101, 860, 124]}]
    linhas, niveis, cota, motivos = n.estimar_nivel(res)
    g1 = next(x for x in niveis if x['id_grupo'] == 'G001')
    assert g1['identificador_metrico']['marca_ligada'] == 'G001_T001'
    assert g1['identificador_metrico']['lance_da_marca'] == 1
    assert abs(g1['cota_cm']-(500+(g1['nivel_cm_relativo']-100))) < 1e-6
    assert cota == g1['cota_cm']


def test_aritmetica_independe_da_escala():
    from nucleo import qualidade_v22 as q
    base = None
    for fator in (1.0, 0.6, 3.0):
        mm, seq = _g001()
        for m in mm:
            m['posicao_painel'] *= fator
        q.propagar_aritmetica(mm, seq)
        mapa = {m['id_marcador']: _valor(m) for m in mm if m.get('id_sequencia')}
        base = base or mapa
        assert mapa == base, fator


def test_aritmetica_para_em_conflito_e_em_falta_de_traco():
    from nucleo import qualidade_v22 as q
    mm, seq = _g001()
    q.propagar_aritmetica(mm, seq)
    alvo = next(m for m in mm if m.get('hipotese') == '60')
    mm, seq = _g001()
    m60 = next(m for m in mm if m['id_marcador'] == alvo['id_marcador'])
    m60['leituras'].append({'orientacao': 0, 'texto_numerico': '44', 'confianca': .99,
                            'hash_recorte': 'x', 'id': m60['id_marcador'], 'origem': 'TESTE',
                            'variante': 'original_0.95', 'texto_bruto': '44'})
    q.propagar_aritmetica(mm, seq)
    assert m60['status'] == 'CONFLITO_OCR_REVISAR'
    abaixo = [m for m in mm if m['posicao_painel'] > m60['posicao_painel'] and m.get('id_sequencia')]
    assert not abaixo and seq[0]['aritmetica']['conflitos'] == 1
    mm, seq = _g001()
    y0 = alvo['posicao_painel']
    mm = [m for m in mm if not (y0-12 <= m['posicao_painel'] <= y0+12)]  # some 2 tracos seguidos
    q.propagar_aritmetica(mm, seq)
    assert 'SEM_TRACO_NA_POSICAO_ESPERADA' in {x['motivo'] for x in seq[0]['aritmetica']['paradas']}


def test_api():
    from fastapi.testclient import TestClient
    tmp = tempfile.mkdtemp()
    os.environ.update(COTAVIS_SAIDA=tmp, COTAVIS_API_KEY='segredo', COTAVIS_FILA_MAX='2')
    import api, pipeline as pl

    class Fake:
        closed = False
        n = 0
        def processar(self, data):
            Fake.n += 1
            time.sleep(.3)
            if Fake.n == 2:
                raise RuntimeError('boom')
            jid = f'{Fake.n:032x}'; d = Path(tmp)/jid; d.mkdir()
            Image.open(io.BytesIO(data)).save(d/'entrada.png')
            return {'id': jid, 'status': 'PROCESSADA_NAO_VALIDADA', 'cota_cm': None}
        def close(self): self.closed = True

    buf = io.BytesIO(); Image.new('RGB', (40, 40), 'white').save(buf, format='PNG'); png = buf.getvalue()
    H = {'X-API-Key': 'segredo'}
    with TestClient(api.criar_app(Fake)) as c:
        assert c.get('/health').json()['status'] == 'ok'
        assert c.post('/v1/analises', files={'imagem': ('a.png', png)}).status_code == 401
        assert c.post('/v1/analises', headers=H, files={'imagem': ('a.txt', b'nao e imagem')}).status_code == 400
        assert c.get('/v1/analises/../../etc', headers=H).status_code in (404, 405)
        assert c.get('/v1/analises/' + 'z'*32, headers=H).status_code == 404
        r = c.post('/v1/analises', headers=H, files={'imagem': ('a.png', png)}); assert r.status_code == 202
        j1 = r.json()['id']
        j2 = c.post('/v1/analises', headers=H, files={'imagem': ('b.png', png)}).json()['id']
        assert c.post('/v1/analises', headers=H, files={'imagem': ('c.png', png)}).status_code == 429
        for _ in range(40):
            s1, s2 = c.get(f'/v1/analises/{j1}', headers=H).json(), c.get(f'/v1/analises/{j2}', headers=H).json()
            if s1['status'] not in ('NA_FILA', 'PROCESSANDO') and s2['status'] not in ('NA_FILA', 'PROCESSANDO'):
                break
            time.sleep(.2)
        assert s1['status'] == 'CONCLUIDO' and s1['resultado']['cota_cm'] is None
        assert s2['status'] == 'FALHA' and 'boom' not in json.dumps(s2)
        assert c.get(f'/v1/analises/{j1}/imagem/original', headers=H).status_code == 200
        assert c.get(f'/v1/analises/{j1}/imagem/xyz', headers=H).status_code == 404
        assert c.delete(f'/v1/analises/{j1}', headers=H).status_code == 204
        assert c.get(f'/v1/analises/{j1}', headers=H).status_code == 404
    # reinicio: status persistido em disco
    with TestClient(api.criar_app(Fake)) as c:
        assert c.get(f'/v1/analises/{j2}', headers=H).json()['status'] == 'FALHA'


if __name__ == '__main__':
    for nome, fn in list(globals().items()):
        if nome.startswith('test_'):
            fn(); print('OK', nome)


def test_metro_politica_de_acordo():
    from nucleo import metro_v26 as mv
    ok = {'status': 'LIDO', 'valor_cm': 300, 'confianca': 0.9, 'suporte': 4}
    d = mv.decidir(ok, {'tipo': 'placa_1_digito', 'digito': 3})
    assert d['status'] == 'METRO_LIDO_CONFIRMADO' and d['valor_cm'] == 300 and d['texto'] == '3'
    d = mv.decidir(ok, {'tipo': 'placa_1_digito', 'digito': 8})
    assert d['status'] == 'METRO_DIVERGENTE_REVISAR' and d['valor_cm'] is None
    d = mv.decidir(ok, {'tipo': 'placa_1_digito', 'digito': None, 'motivo': 'MODELO_INDISPONIVEL'})
    assert d['status'] == 'METRO_OCR_SEM_CONFIRMACAO_REVISAR' and d['valor_cm'] is None
    d = mv.decidir({'status': 'LIDO', 'valor_cm': 250}, {'tipo': 'pintado_3_digitos', 'digito': None})
    assert d['status'].startswith('METRO_LIDO_OCR_SOZINHO') and d['valor_cm'] == 250
    d = mv.decidir({'status': 'INDETERMINADO', 'valor_cm': None}, {'tipo': 'placa_1_digito', 'digito': 4})
    assert d['status'] == 'METRO_HIPOTESE_SO_CLASSIFICADOR' and d['valor_cm'] is None and d['hipotese_cm'] == 400
    assert mv.decidir(None, None)['status'] == 'METRO_NAO_LIDO'


def test_metro_votacao_e_interpretacao():
    from nucleo import metro_v26 as mv
    assert mv.interpretar('O') is None and mv.interpretar('2') == (200, 1.0)
    assert mv.interpretar('l50') == (150, 1.0) and mv.interpretar('37') is None
    v = mv.votar([('2', .9), ('2', .8), ('7', .3), ('xx', .9)])
    assert v['valor_cm'] == 200 and v['suporte'] == 2
    assert mv.votar([('2', .9), ('5', .9)])['status'] == 'INDETERMINADO'
    assert mv.tipo_da_caixa([0, 0, 10, 24]) == 'placa_1_digito' and mv.tipo_da_caixa([0, 0, 40, 20]) == 'pintado_3_digitos'


def test_metro_leitura_com_motores_falsos():
    import numpy as np
    from nucleo import metro_v26 as mv
    im = np.full((200, 300, 3), 120, np.uint8); im[40:80, 100:112] = 250
    box = [95, 35, 118, 85]
    d = mv.ler_ocr(im, box, lambda imgs: [('4', .9) for _ in imgs])
    assert d['valor_cm'] == 400 and d['n_recortes'] >= 8
    class M:
        def predict(self, X): return [4]
    try:
        l = mv.ler_leve(im, box, {'placa_1_digito': M()})
        assert l['digito'] == 4 or l['motivo'].startswith('ERRO_')     # sem skimage o erro e contido
    except Exception:
        raise AssertionError('ler_leve nao pode levantar excecao')
    assert mv.ler_leve(im, box, {})['motivo'] == 'MODELO_INDISPONIVEL'
    res = {'identificadores_metricos_v22': [{'id_numero': 'N001', 'box_imagem': box}]}
    n = mv.aplicar_identificadores(res, [dict(d, box=box)], [{'box': box, 'tipo': 'placa_1_digito', 'digito': 4}])
    i = res['identificadores_metricos_v22'][0]
    assert n == 1 and i['valor_cm_metro'] == 400 and i['texto'] == '4' and i['status_metro'] == 'METRO_LIDO_CONFIRMADO'


def test_nivel_com_metro_150_liga_marca_50():
    from nucleo import nivel_v25 as n
    marcas = [{'id': 'A', 'v': 50, 'lance': 0, 'y': 100.0}, {'id': 'B', 'v': 0, 'lance': 1, 'y': 20.0}]
    reg = {'matriz_imagem_para_painel': [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 'ids_reguas': ['R1']}
    res = {'identificadores_metricos_v22': [{'id_numero': 'N1', 'id_regua': 'R1', 'valor_cm_metro': 150,
                                             'box_imagem': [0, 95, 4, 105]}]}
    lig = n._identificador_ligado(res, reg, marcas)
    assert lig and lig[0]['marca_ligada'] == 'A' and lig[0]['valor_marca_cm'] == 50


def test_nivel_regiao_sem_matriz_nao_quebra():
    import glob
    from nucleo import nivel_v25 as n
    res = json.load(open(FIX/'resultado_v24_foto_nova_02.json', encoding='utf-8'))
    for g in res['regioes_escala_v22']:
        g.pop('matriz_imagem_para_painel', None)
    linhas, niveis, cota, motivos = n.estimar_nivel(res)
    assert linhas and all(l['y_painel'] is None for l in linhas) and not niveis and cota is None
    assert any('SEM_RETIFICACAO_DO_PAINEL' in m for m in motivos)


def test_metricas_deteccao_e_cota():
    import importlib.util
    spec = importlib.util.spec_from_file_location('mc', str(Path(__file__).resolve().parents[1]/'ferramentas'/'metricas_cotavis.py'))
    mc = importlib.util.module_from_spec(spec); spec.loader.exec_module(mc)
    gt = {'a': {'regua': [[0, 0, 10, 100]]}, 'b': {'regua': [[0, 0, 10, 100]]}}
    perfeito = {'a': [('regua', .9, [0, 0, 10, 100])], 'b': [('regua', .8, [0, 0, 10, 100])]}
    m = mc.metricas_deteccao(perfeito, gt)['regua']
    assert m['precisao'] == 1 and m['recall'] == 1 and m['AP50'] == 1 and m['mAP50-95'] == 1
    ruim = {'a': [('regua', .9, [0, 0, 10, 100]), ('regua', .8, [50, 50, 60, 90])], 'b': []}
    m = mc.metricas_deteccao(ruim, gt)['regua']
    assert m['TP'] == 1 and m['FP'] == 1 and m['FN'] == 1 and m['precisao'] == .5 and m['recall'] == .5
    q = mc._quantis([1, -1, 3])
    assert q['MAE'] == 1.67 and q['dentro_de_2cm_%'] == 66.7


def test_cota_foto_real_v262_placa_3():
    """Foto real: placa 3 = limite superior do trecho (2,00-3,00 m); nivel 56-58 cm no trecho; cota confirmada pelo observador no app: 256 cm."""
    from nucleo import nivel_v25 as n
    res = json.load(open(FIX/'resultado_v262_foto_nova_02_1600.json', encoding='utf-8'))
    linhas, niveis, cota, motivos = n.estimar_nivel(res)
    g1 = [x for x in niveis if x['id_grupo'] == 'G001'][0]
    assert g1['identificador_metrico']['regra_ligacao'] == 'PLACA_DO_TRECHO_DA_REGUA'
    assert 256.0 <= g1['cota_cm'] <= 257.0 and 'EXTRAPOLADO_ALEM_DA_ULTIMA_MARCA' in g1['alertas']
    assert g1['validacao'] == 'NAO_VALIDADO'


def test_ponte_resumir_e_html():
    import importlib.util, tempfile
    spec = importlib.util.spec_from_file_location('ponte', str(Path(__file__).resolve().parents[1]/'ponte_cotavis.py'))
    pt = importlib.util.module_from_spec(spec); spec.loader.exec_module(pt)
    from nucleo import nivel_v25 as n
    res = json.load(open(FIX/'resultado_v262_foto_nova_02_1600.json', encoding='utf-8'))
    linhas, niveis, cota, motivos = n.estimar_nivel(res)
    res.update(linha_agua=linhas, niveis_na_regua=niveis, cota_cm=cota)
    r = pt.resumir(res, {'id': 7})
    assert r['id_leitura'] == 7 and 256 <= r['cota_cm'] <= 257 and r['metro_lido_cm'] == 300 and r['validacao'] == 'NAO_VALIDADO'
    assert pt.resumir({}, None)['cota_cm'] is None                      # nunca quebra
    with tempfile.TemporaryDirectory() as d:
        assert '2.57 m' in pt.gerar_html([r], Path(d)) or '2.56 m' in pt.gerar_html([r], Path(d))


def test_retry_do_ocr_quando_o_worker_cai(tmp_path, monkeypatch):
    import threading
    import pipeline as pl
    chamadas = []

    class Fake:
        def __init__(self, role, falha=False): self.role, self.falha = role, falha
        def run(self, job):
            chamadas.append((self.role, self.falha))
            if self.falha:
                raise RuntimeError('Worker encerrou (3221225477); consulte logs')
            return {'ok': True, 'resultado': {'deteccoes_finais': [dict(classe_id=1, confianca=.9)]}}
        def close(self): pass

    def novo(role, py, md, logs, dev, to, log_nome=None):
        chamadas.append(('novo', log_nome))
        return Fake(role)

    p = pl.Pipeline.__new__(pl.Pipeline)
    p.output = tmp_path; p.lock = threading.Lock(); p.closed = False
    p._cfg = ('py', 'm', tmp_path, 'auto', 5)
    p.workers = [Fake('yolo'), Fake('ocr', falha=True)]
    monkeypatch.setattr(pl, 'Worker', novo)
    monkeypatch.setattr(pl, 'prepare', type('P', (), {'ultima': {'original': (10, 10), 'processada': (10, 10), 'escala': 1.0}})())
    pl.prepare.__call__ = None
    monkeypatch.setattr(pl, 'prepare', lambda data, path: (pl.prepare_info_fake(), None)[0])
    monkeypatch.setattr(pl, 'montar_resultado', lambda *a, **k: {'ok': 1})
    monkeypatch.setattr(pl, 'desenhar_deteccoes', lambda *a: None)
    monkeypatch.setattr(pl, 'salvar_resultado', lambda *a: None)
    pl.prepare_info_fake = lambda: (10, 10)
    pl.prepare.ultima = {'original': (10, 10), 'processada': (10, 10), 'escala': 1.0}
    assert p.processar(b'x') == {'ok': 1}
    assert ('novo', 'ocr_retry') in chamadas and not p.closed


def test_foto_sem_regua_pula_o_ocr(tmp_path):
    import pipeline as pl
    d = [dict(id_objeto='N001', classe='numero_regua', classe_id=2, confianca=.9, box=[1, 2, 30, 60], id_suporte=None, id_regua=None)]
    y = {'tempo_segundos': 1.0, 'resultado': {'deteccoes_finais': d, 'metro_leve': [], 'metro_leve_avisos': []}}
    assert pl.tem_regua_forte(y) is False
    y['resultado']['deteccoes_finais'].append(dict(id_objeto='R001', classe='regua', classe_id=1, confianca=.2, box=[0, 0, 5, 50]))
    assert pl.tem_regua_forte(y) is False                      # regua fraca nao conta
    y['resultado']['deteccoes_finais'].append(dict(id_objeto='R002', classe='regua', classe_id=1, confianca=.8, box=[0, 0, 5, 50]))
    assert pl.tem_regua_forte(y) is True
    y['resultado']['deteccoes_finais'] = [d[0]]
    job = tmp_path/'abc'; job.mkdir()
    res = pl.montar_resultado(job, y, pl.ocr_vazio(), 100, 100, 1.0, {'original': (100, 100), 'escala': 1.0})
    assert res['cota_cm'] is None and res['tem_regua'] is False and res['validacao'] == 'NAO_VALIDADO'
    assert 'OCR_DISPENSADO_SEM_REGUA_CONFIAVEL' in res['erros_parciais']
    json.dumps(res, allow_nan=False)
