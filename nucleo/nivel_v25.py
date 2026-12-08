"""Linha d'agua e nivel na regua (V2.5).

Ideia, validada nos dados anotados (255 pares, validacao cruzada): na base
rotulada, a linha d'agua coincide com a borda inferior da caixa `regua`
(mediana 2 px; 90% dentro de ~7 px apos corrigir um vies sistematico de
~6% da largura da regua, a caixa fica um pouco abaixo da agua).

Este modulo:
  1. toma a borda inferior da regua detectada como linha d'agua (corrigida);
  2. leva esse ponto ao painel retificado (homografia da regiao);
  3. le o nivel por interpolacao entre as marcas vizinhas (contadas de 2 em
     2 cm, inclusive atravessando lances de 1 m);
  4. so calcula a cota absoluta se um identificador de metro for LIDO e
     estiver ligado a uma marca "00".

Nada aqui e validado: tudo sai com validacao NAO_VALIDADO. A borda inferior
tambem pode ser o fim fisico da regua ou uma oclusao; isso e sinalizado.
"""

import numpy as np

CONFIG = {
    "vies_largura": 0.06,          # caixa fica ~6% da largura abaixo da agua
    "incerteza_p90_px": 7.0,       # p90 do erro medido (px, imagem original)
    "margem_borda_imagem": 0.01,   # caixa encostada na borda da foto
    "max_extrapolacao_passos": 4.0,
    "tolerancia_ident_passos": 1.5,
}


def _aplicar_h(m, x, y):
    p = np.array(m, dtype=float) @ np.array([x, y, 1.0])
    return float(p[0]/p[2]), float(p[1]/p[2])


def _valor(m):
    if m.get("valor_cm") is not None:
        return int(m["valor_cm"])
    if m.get("hipotese") not in (None, ""):
        try:
            return int(m["hipotese"])
        except ValueError:
            return None
    return None


def _marcas(marcadores, id_grupo):
    out = []
    for m in marcadores:
        if m.get("id_grupo") != id_grupo:
            continue
        v = _valor(m)
        if v is None or m.get("status") == "CONFLITO_OCR_REVISAR":
            continue
        out.append({
            "id": m["id_marcador"], "y": float(m["posicao_painel"]),
            "u": v+100*int(m.get("lance_relativo", 0)),
            "v": v, "lance": int(m.get("lance_relativo", 0)),
            "inferida": m.get("valor_cm") is None
        })
    out.sort(key=lambda a: a["y"])
    return out


def _nivel_na_posicao(marcas, y):
    """u (cm relativos ao 00 do lance das ancoras) em y do painel."""
    if len(marcas) < 3:
        return None, "MARCAS_INSUFICIENTES"

    ys = np.array([m["y"] for m in marcas])
    us = np.array([m["u"] for m in marcas], dtype=float)

    passo_px = float(np.median(np.diff(ys[-9:])))

    if ys[0] <= y <= ys[-1]:
        i = int(np.searchsorted(ys, y))
        i = min(max(i, 1), len(ys)-1)
        a, b = i-1, i
        u = us[a]+(y-ys[a])*(us[b]-us[a])/(ys[b]-ys[a])
        return {
            "u": float(u), "metodo": "INTERPOLACAO_ENTRE_MARCAS",
            "marca_a": marcas[a]["id"], "marca_b": marcas[b]["id"],
            "passo_px": float(ys[b]-ys[a])
        }, None

    lado = -1 if y < ys[0] else 1
    ref = (0, 1) if lado < 0 else (-1, -2)
    ya, yb = ys[ref[0]], ys[ref[1]]
    ua, ub = us[ref[0]], us[ref[1]]
    passo = abs(passo_px) if passo_px else abs(yb-ya)
    dist = abs(y-ya)

    if dist > CONFIG["max_extrapolacao_passos"]*passo:
        return None, "LINHA_FORA_DA_FAIXA_DE_MARCAS"

    u = ua+(y-ya)*(ub-ua)/(yb-ya)

    return {
        "u": float(u), "metodo": "EXTRAPOLACAO_LINEAR_ALEM_DA_MARCA",
        "passos_extrapolados": round(float(dist/passo), 2),
        "marca_a": marcas[ref[0]]["id"], "marca_b": marcas[ref[1]]["id"],
        "passo_px": float(passo)
    }, None


def _identificador_ligado(res, regiao, marcas):
    """Liga o identificador de metro ACEITO a marca do painel com cm = valor_cm % 100.

    valor_cm_metro: 200 (placa 2 / pintado 200), 150 (regua cortada em 50)... Marca 00 para N00, 50 para N50.
    """
    ligados = []
    m = regiao["matriz_imagem_para_painel"]
    for ident in res.get("identificadores_metricos_v22", []):
        valor = ident.get("valor_cm_metro")
        if valor is None:
            continue
        if ident.get("id_regua") not in regiao.get("ids_reguas", []):
            continue
        b = ident["box_imagem"]
        _, yp = _aplicar_h(m, (b[0]+b[2])/2, (b[1]+b[3])/2)
        alvo = int(valor) % 100
        placa = (ident.get("evidencia_metro") or {}).get("tipo_caixa") == "placa_1_digito" and alvo == 0
        if placa and marcas:
            # placa de 1 digito = LIMITE SUPERIOR do trecho de regua (confirmado pelo app/observador:
            # placa 3, trecho 2,00-3,00 m, nivel 56 cm no trecho -> cota 2,56 m). Usa a marca mais proxima
            # so para saber em que lance esta a placa; o 00 que ela nomeia e o do lance seguinte (+1).
            ys = [a["y"] for a in marcas]
            passo = abs(np.median(np.diff(ys))) if len(ys) > 1 else 8
            z = min(marcas, key=lambda a: abs(a["y"]-yp))
            if abs(z["y"]-yp) <= 3*passo or ys[0]-3*passo <= yp <= ys[-1]+3*passo:
                ligados.append({
                    "id_numero": ident["id_numero"], "valor_cm_metro": int(valor),
                    "regra_ligacao": "PLACA_DO_TRECHO_DA_REGUA", "marca_ligada": z["id"],
                    "valor_marca_cm": 0, "lance_da_marca": z["lance"]+1,
                    "distancia_px": abs(z["y"]-yp)})
                continue
        candidatas = [a for a in marcas if a["v"] == alvo]
        if not candidatas:
            continue
        passo = np.median(np.diff([a["y"] for a in marcas])) if len(marcas) > 1 else 8
        z = min(candidatas, key=lambda a: abs(a["y"]-yp))
        if abs(z["y"]-yp) <= CONFIG["tolerancia_ident_passos"]*abs(passo)*3:
            ligados.append({
                "id_numero": ident["id_numero"], "valor_cm_metro": int(valor),
                "marca_ligada": z["id"], "valor_marca_cm": alvo, "lance_da_marca": z["lance"],
                "distancia_px": abs(z["y"]-yp)
            })
    return ligados


def estimar_nivel(res):
    """Devolve (linha_agua[], nivel[], cota_cm|None, motivos[])."""
    deteccoes = {d["id_objeto"]: d for d in res.get("deteccoes", [])}
    marcadores = res.get("marcadores_fisicos_v22", [])
    linhas, niveis, motivos = [], [], []
    cotas = []

    largura_img = None

    for reg in res.get("regioes_escala_v22", []):
        caixas = [
            deteccoes[i]["box"] for i in reg.get("ids_reguas", [])
            if i in deteccoes
        ]
        if not caixas:
            continue

        # a regua que toca a agua e a de borda inferior mais baixa
        box = max(caixas, key=lambda b: b[3])
        w = box[2]-box[0]
        cx = (box[0]+box[2])/2
        y_img = box[3]-CONFIG["vies_largura"]*w
        tem_matriz = bool(reg.get("matriz_imagem_para_painel"))
        y_pn = _aplicar_h(reg["matriz_imagem_para_painel"], cx, y_img)[1] if tem_matriz else None

        alertas = []
        altura = res.get("imagem", {}).get("altura") if isinstance(
            res.get("imagem"), dict) else None
        if altura and box[3] >= altura*(1-CONFIG["margem_borda_imagem"]):
            alertas.append("REGUA_ENCOSTADA_NA_BORDA_DA_FOTO")
        alertas.append("BORDA_INFERIOR_PODE_SER_FIM_FISICO_OU_OCLUSAO")

        linha = {
            "id_grupo": reg["id_grupo"], "ids_reguas": reg.get("ids_reguas"),
            "metodo": "BORDA_INFERIOR_DA_REGUA_CORRIGIDA",
            "vies_aplicado_largura": CONFIG["vies_largura"],
            "x_imagem": float(cx), "y_imagem": float(y_img),
            "y_painel": float(y_pn) if y_pn is not None else None,
            "incerteza_px_p90": CONFIG["incerteza_p90_px"],
            "alertas": alertas, "validacao": "NAO_VALIDADO"
        }
        linhas.append(linha)

        if not tem_matriz:
            motivos.append(f"{reg['id_grupo']}:SEM_RETIFICACAO_DO_PAINEL")
            continue

        marcas = _marcas(marcadores, reg["id_grupo"])
        est, erro = _nivel_na_posicao(marcas, y_pn)

        if est is None:
            motivos.append(f"{reg['id_grupo']}:{erro}")
            continue

        u = est["u"]
        lance = int(np.floor(u/100.0))
        cm_lance = u-100*lance
        # incerteza em cm: erro em px da imagem -> painel -> cm
        esc = float(np.hypot(*reg["matriz_imagem_para_painel"][0][0:2]))
        inc_px_painel = CONFIG["incerteza_p90_px"]*float(esc)
        inc_cm = 2.0*inc_px_painel/max(est["passo_px"], 1e-6)
        inc_cm += 0.5*float(est.get("passos_extrapolados", 0))   # extrapolar custa precisao

        niv = {
            "id_grupo": reg["id_grupo"],
            "nivel_cm_relativo": round(u, 2),
            "lance_relativo": lance,
            "cm_no_lance": round(cm_lance, 2),
            "incerteza_cm_aprox_p90": round(inc_cm, 1),
            "metodo": est["metodo"],
            "marcas_de_referencia": [est["marca_a"], est["marca_b"]],
            "depende_de_valores_inferidos": any(
                a["inferida"] for a in marcas
                if a["id"] in (est["marca_a"], est["marca_b"])
            ),
            "alertas": (["EXTRAPOLADO_ALEM_DA_ULTIMA_MARCA"] if est.get("passos_extrapolados") else []),
            "passos_extrapolados": est.get("passos_extrapolados", 0),
            "cota_cm": None, "validacao": "NAO_VALIDADO"
        }

        ligados = _identificador_ligado(res, reg, marcas)

        if ligados:
            i = ligados[0]
            # a marca 00 do identificador vale metro*100 (cm)
            niv["cota_cm"] = round(
                i["valor_cm_metro"]+(u-(i["valor_marca_cm"]+i["lance_da_marca"]*100)), 2
            )
            niv["identificador_metrico"] = i
        else:
            motivos.append(
                f"{reg['id_grupo']}:IDENTIFICADOR_DE_METRO_NAO_LIDO"
            )

        if niv["cota_cm"] is not None:
            cotas.append(niv["cota_cm"])

        niveis.append(niv)

    cota = None
    if cotas:
        if max(cotas)-min(cotas) <= 5.0:
            cota = float(np.median(cotas))
        else:
            motivos.append("REGUAS_DIVERGEM_NA_COTA")

    return linhas, niveis, cota, motivos
