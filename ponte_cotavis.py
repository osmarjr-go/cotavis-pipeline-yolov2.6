"""Ponte App -> Pipeline: baixa as fotos que o app CotaVis enviou para a API (Render), roda o pipeline
em cada uma e gera um resumo (JSON, CSV e uma pagina HTML para a demonstracao).

Roda com o Python do Paddle (so usa biblioteca padrao), na pasta do pacote:
  C:\\CotaVis\\CotaVis_V3\\.venv_paddleocr\\Scripts\\python.exe ponte_cotavis.py --ids 7 8
Opcoes: --limite N (ultimas N leituras), --so-baixar (nao processa), --reprocessar,
        --enviar-url "https://.../leituras/{id}/analise" [--metodo PATCH]  (devolve o resumo para a API;
        so use quando o Osmar criar essa rota).
O pipeline leva ~15 min por foto em CPU: processe as fotos ANTES da demonstracao; o que ja foi processado
fica guardado em ponte_cotavis/estado.json e nao e refeito.
"""
import argparse, csv, html, json, shutil, subprocess, sys, urllib.request
from pathlib import Path

BASE_PADRAO = 'https://cotavis-api.onrender.com'
AQUI = Path(__file__).resolve().parent


def http_json(url, dados=None, metodo=None):
    req = urllib.request.Request(url, data=None if dados is None else json.dumps(dados).encode(),
                                 headers={'Content-Type': 'application/json'}, method=metodo)
    with urllib.request.urlopen(req, timeout=60) as r:
        corpo = r.read()
    return json.loads(corpo) if corpo else {}


def resumir(res, leitura=None):
    """Resultado do pipeline -> dicionario simples para o app/relatorio. Nunca levanta excecao."""
    ident = res.get('identificadores_metricos_v22') or []
    niveis = res.get('niveis_na_regua') or []
    n0 = next((n for n in niveis if n.get('cota_cm') is not None), niveis[0] if niveis else {})
    metro = next((i for i in ident if i.get('valor_cm_metro') is not None), None)
    alertas = sorted({a for l in (res.get('linha_agua') or []) for a in (l.get('alertas') or [])}
                     | {a for n in niveis for a in (n.get('alertas') or [])})
    cota = res.get('cota_cm')
    lv = leitura or {}
    conf = lv.get('cota_confirmada')
    return {
        'id_leitura': (leitura or {}).get('id'),
        'id_analise': res.get('id'),
        'versao_pipeline': res.get('versao'),
        'status_pipeline': res.get('status'),
        'validacao': 'NAO_VALIDADO',
        'cota_cm': cota,
        'cota_m': None if cota is None else round(cota/100, 2),
        'nivel_no_trecho_cm': n0.get('cm_no_lance'),
        'incerteza_cm_aprox': n0.get('incerteza_cm_aprox_p90'),
        'metro_lido_cm': (metro or {}).get('valor_cm_metro'),
        'status_metro': ', '.join(sorted({i.get('status_metro', '') for i in ident})) or None,
        'regua_detectada': bool(res.get('tem_regua')) and 'OCR_DISPENSADO_SEM_REGUA_CONFIAVEL' not in (res.get('erros_parciais') or []),
        'reguas': (res.get('resumo') or {}).get('reguas_distintas'),
        'linha_dagua_detectada': bool(res.get('linha_agua')),
        'motivos_sem_cota': res.get('motivos_sem_cota_v25') or (res.get('resumo') or {}).get('motivos_sem_cota'),
        'alertas': alertas,
        'tempo_s': (res.get('tempos') or {}).get('total_s'),
        'cota_confirmada_observador_cm': conf,
        'cota_sugerida_app_cm': lv.get('cota_sugerida'),
        'erro_pipeline_vs_observador_cm': (round(cota-conf, 2) if (cota is not None and conf is not None) else None),
        'leitura_do_app': leitura,
    }


def rodar_pipeline(foto, a):
    cmd = [sys.executable, str(AQUI/'pipeline.py'), str(foto), '--python-yolo', a.python_yolo,
           '--python-ocr', a.python_ocr, '--device', 'auto', '--timeout', '7200']
    p = subprocess.run(cmd, cwd=AQUI, capture_output=True, text=True)
    ini = p.stdout.find('{')
    if p.returncode != 0 or ini < 0:
        raise RuntimeError((p.stderr or p.stdout)[-600:])
    saida = json.loads(p.stdout[ini:])
    return Path(saida['resultado'])


def gerar_html(resumos, pasta):
    linhas = []
    for r in resumos:
        img = f"<img src='imagens/{r['id_leitura']}.png' width='260'>" if (pasta/'imagens'/f"{r['id_leitura']}.png").exists() else ''
        cota = '<b>foto sem régua detectada</b>' if not r.get('regua_detectada', True) else '<b>sem cota</b>' if r['cota_cm'] is None else f"<b>{r['cota_m']:.2f} m</b> ({r['cota_cm']:.1f} cm)"
        linhas.append(
            f"<tr><td>{r['id_leitura']}</td><td>{img}</td><td>{cota}<br>nível no trecho: {r['nivel_no_trecho_cm']} cm"
            f"<br>incerteza ≈ {r['incerteza_cm_aprox']} cm</td><td>{html.escape(str(r['metro_lido_cm']))}<br>"
            f"<small>{html.escape(str(r['status_metro']))}</small></td><td>confirmada: {r['cota_confirmada_observador_cm']} cm<br>sugerida: {r['cota_sugerida_app_cm']} cm<br>erro do pipeline: {r['erro_pipeline_vs_observador_cm']} cm</td><td>{html.escape(', '.join(r['alertas']) or '—')}"
            f"<br><small>{html.escape(str(r['motivos_sem_cota'] or ''))}</small></td><td>{r['tempo_s']} s</td></tr>")
    return ("<!doctype html><meta charset='utf-8'><title>CotaVis – resultados</title><style>body{font-family:Arial;margin:20px}"
            "table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:6px;vertical-align:top}th{background:#eef}</style>"
            "<h2>CotaVis – fotos do app processadas pelo pipeline</h2><p>Todos os valores são <b>hipóteses NÃO VALIDADAS</b>, "
            "para conferência humana.</p><table><tr><th>Leitura</th><th>Detecções</th><th>Cota</th><th>Metro</th>"
            "<th>Observador (app)</th><th>Alertas</th><th>Tempo</th></tr>" + ''.join(linhas) + '</table>')


def principal():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default=BASE_PADRAO); ap.add_argument('--saida', default='ponte_cotavis')
    ap.add_argument('--ids', nargs='*', type=int); ap.add_argument('--limite', type=int, default=20)
    ap.add_argument('--so-baixar', action='store_true'); ap.add_argument('--reprocessar', action='store_true')
    ap.add_argument('--python-yolo', default=r'C:\CotaVis\.venv\Scripts\python.exe')
    ap.add_argument('--python-ocr', default=r'C:\CotaVis\CotaVis_V3\.venv_paddleocr\Scripts\python.exe')
    ap.add_argument('--enviar-url'); ap.add_argument('--metodo', default='PATCH')
    a = ap.parse_args()
    pasta = Path(a.saida); (pasta/'fotos').mkdir(parents=True, exist_ok=True); (pasta/'imagens').mkdir(exist_ok=True)
    estado_f = pasta/'estado.json'
    estado = json.loads(estado_f.read_text(encoding='utf-8')) if estado_f.exists() else {}
    leituras = http_json(f"{a.base}/leituras?limit={a.limite}")
    if isinstance(leituras, dict):
        leituras = leituras.get('itens') or leituras.get('leituras') or []
    if a.ids:
        leituras = [l for l in leituras if l['id'] in a.ids]
    print(f'{len(leituras)} leitura(s) na API.')
    for l in leituras:
        foto = pasta/'fotos'/f"leitura_{l['id']}.jpg"
        if not foto.exists():
            urllib.request.urlretrieve(f"{a.base}/leituras/{l['id']}/foto", foto); print('  baixada', foto.name)
        if a.so_baixar:
            continue
        chave = str(l['id'])
        if chave not in estado or a.reprocessar:
            print(f"  processando leitura {l['id']} (~15 min)...", flush=True)
            try:
                estado[chave] = str(rodar_pipeline(foto.resolve(), a))
            except Exception as e:
                print('  FALHOU:', e); continue
            estado_f.write_text(json.dumps(estado, indent=1), encoding='utf-8')
    resumos = []
    for l in leituras:
        rj = estado.get(str(l['id']))
        if not rj or not Path(rj).exists():
            continue
        res = json.loads(Path(rj).read_text(encoding='utf-8'))
        r = resumir(res, l); resumos.append(r)
        d = Path(rj).parent/'deteccoes.png'
        if d.exists():
            shutil.copy(d, pasta/'imagens'/f"{l['id']}.png")
        if a.enviar_url:
            try:
                http_json(a.enviar_url.format(id=l['id']), r, a.metodo); print('  enviado para a API:', l['id'])
            except Exception as e:
                print('  envio falhou:', e)
    ref = [(r['id_analise'], r['cota_confirmada_observador_cm']) for r in resumos if r['cota_confirmada_observador_cm'] is not None]
    if ref:   # pronto para: metricas_cotavis.py relatorio --pasta ... --referencia ponte_cotavis/referencia_cota.csv
        (pasta/'referencia_cota.csv').write_text('id,cota_cm_referencia\n'+''.join(f'{i},{c}\n' for i, c in ref), encoding='utf-8')
    (pasta/'resumos.json').write_text(json.dumps(resumos, ensure_ascii=False, indent=1), encoding='utf-8')
    if resumos:
        cols = [k for k in resumos[0] if k != 'leitura_do_app']
        with open(pasta/'resumos.csv', 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, cols, delimiter=';'); w.writeheader()
            w.writerows({k: (json.dumps(r[k], ensure_ascii=False) if isinstance(r[k], (list, dict)) else r[k]) for k in cols} for r in resumos)
    (pasta/'relatorio_demo.html').write_text(gerar_html(resumos, pasta), encoding='utf-8')
    print(f'Pronto: {pasta/"relatorio_demo.html"}')


if __name__ == '__main__':
    principal()
