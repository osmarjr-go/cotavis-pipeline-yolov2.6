"""CotaVis V2.3: consolidacao final do resultado para consumo pelo app.

Funcoes puras sobre o dicionario de resultado. Nao ha inferencia aqui.
"""
from __future__ import annotations
import copy

LIMITE_FUSAO = 0.50  # intersecao / area da menor caixa
CHAVES_LISTA = ('ids_reguas', 'reguas_pendentes', 'reguas_creditadas',
                'reguas_alternativas')


def _area(b):
    return max(0.0, b[2]-b[0])*max(0.0, b[3]-b[1])


def _inter(a, b):
    return _area([max(a[0], b[0]), max(a[1], b[1]),
                  min(a[2], b[2]), min(a[3], b[3])])


def _grupos_duplicados(reguas):
    pai = list(range(len(reguas)))

    def raiz(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    for i in range(len(reguas)):
        for j in range(i+1, len(reguas)):
            a, b = reguas[i], reguas[j]
            if not a.get('id_suporte') or a['id_suporte'] != b.get('id_suporte'):
                continue
            menor = min(_area(a['box']), _area(b['box']))
            if menor > 0 and _inter(a['box'], b['box'])/menor >= LIMITE_FUSAO:
                pai[raiz(j)] = raiz(i)
    grupos = {}
    for i in range(len(reguas)):
        grupos.setdefault(raiz(i), []).append(reguas[i])
    return [g for g in grupos.values() if len(g) > 1]


def _remapear(obj, mapa):
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            if k == 'id_regua' and isinstance(v, str):
                obj[k] = mapa.get(v, v)
            elif k in CHAVES_LISTA and isinstance(v, list):
                novo = []
                for x in v:
                    x = mapa.get(x, x) if isinstance(x, str) else x
                    if x not in novo:
                        novo.append(x)
                obj[k] = novo
            else:
                _remapear(v, mapa)
    elif isinstance(obj, list):
        for x in obj:
            _remapear(x, mapa)


def consolidar_reguas(resultado):
    """Une caixas de regua sobrepostas no mesmo suporte (uma regua fisica).

    Mantem o id da caixa de maior confianca, usa a uniao das caixas e
    reescreve as referencias. Registra o que foi feito em
    resultado['reguas_fundidas'].
    """
    reguas = [d for d in resultado.get('deteccoes', []) if d.get('classe_id') == 1]
    fundidas = []
    mapa = {}
    for grupo in _grupos_duplicados(reguas):
        base = max(grupo, key=lambda d: d['confianca'])
        ids = [d['id_objeto'] for d in grupo]
        caixas = [d['box'] for d in grupo]
        inter_menor = min(
            _inter(a['box'], b['box'])/max(1e-9, min(_area(a['box']), _area(b['box'])))
            for i, a in enumerate(grupo) for b in grupo[i+1:])
        base['box'] = [min(c[0] for c in caixas), min(c[1] for c in caixas),
                       max(c[2] for c in caixas), max(c[3] for c in caixas)]
        base['ids_fundidos'] = sorted(i for i in ids if i != base['id_objeto'])
        for d in grupo:
            if d is not base:
                mapa[d['id_objeto']] = base['id_objeto']
        fundidas.append({'id_final': base['id_objeto'], 'ids_originais': sorted(ids),
                         'motivo': 'CAIXAS_SOBREPOSTAS_NO_MESMO_SUPORTE',
                         'intersecao_sobre_menor_min': round(inter_menor, 3)})
    if mapa:
        resultado['deteccoes'] = [d for d in resultado['deteccoes']
                                  if d.get('id_objeto') not in mapa]
        _remapear(resultado, mapa)
    resultado['reguas_fundidas'] = fundidas
    return resultado


def resumo_para_app(resultado):
    classes = {}
    for d in resultado.get('deteccoes', []):
        classes[d['classe']] = classes.get(d['classe'], 0)+1
    sequencias = resultado.get('sequencias_centimetricas', [])
    cota_ok = resultado.get('cota_cm') is not None
    motivos = []
    if not classes.get('regua'):
        motivos.append('SEM_REGUA_DETECTADA')
    if not resultado.get('reguas_creditadas'):
        motivos.append('NENHUMA_REGUA_COM_IDENTIFICADOR_METRICO_E_SEQUENCIA')
    if not resultado.get('linha_agua'):
        motivos.append('LINHA_DAGUA_NAO_DETECTADA')
    motivos += [m for m in resultado.get('motivos_sem_cota_v25', []) if m not in motivos]
    return {
        'reguas_distintas': classes.get('regua', 0),
        'deteccoes_por_classe': classes,
        'marcacoes_centimetricas': len(resultado.get('marcacoes_centimetricas', [])),
        'marcacoes_inferidas': len(resultado.get('marcacoes_inferidas', [])),
        'identificadores_metricos_lidos': sum(1 for i in (resultado.get('identificadores_metricos_v22') or []) if i.get('valor_cm_metro') is not None),
        'sequencias_centimetricas': len(sequencias),
        'cota_disponivel': cota_ok,
        'motivos_sem_cota': [] if cota_ok else motivos,
        'linha_agua_detectada': bool(resultado.get('linha_agua')),
        'niveis_na_regua': len(resultado.get('niveis_na_regua', [])),
        'validacao': 'NAO_VALIDADO'}
