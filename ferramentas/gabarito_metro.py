"""Leitura e padronizacao do gabarito de numeros de metro (CVAT `numero_regua`).

Padrao unico: `valor_cm` = valor total em centimetros que o numero representa.
  placa de 1 digito  '2'   -> 200      pintado '200' -> 200
  pintado '150'/'250' -> 150/250 (reguas cortadas em 50 cm, confirmado)
  '?' ou vazio -> sem valor (nao entra na avaliacao)
"""
import os, re, xml.etree.ElementTree as ET

# correcoes de anotacao confirmadas pelo autor
CORRECOES = {'Foto_600 (1).jpeg': '200'}


def normalizar(raw):
    if raw is None:
        return None, 'ausente'
    raw = raw.strip()
    if re.fullmatch(r'[1-9]', raw):
        return int(raw)*100, 'placa_1_digito'
    if re.fullmatch(r'[1-9]00', raw):
        return int(raw), 'pintado_3_digitos'
    if re.fullmatch(r'[1-9]50', raw):
        return int(raw), 'pintado_meio_metro'
    return None, 'sem_valor'


def achar_imagem(pasta, nome):
    p = os.path.join(pasta, nome)
    if os.path.exists(p):
        return p
    base = os.path.splitext(nome)[0]
    for f in os.listdir(pasta):
        if os.path.splitext(f)[0] == base:
            return os.path.join(pasta, f)


def ler_gabarito(pares_xml_pasta, correcoes=None):
    """pares_xml_pasta: lista de (annotations.xml, pasta_das_imagens)."""
    corr = dict(CORRECOES)
    corr.update(correcoes or {})
    saida = []
    for lote, (xml, pasta) in enumerate(pares_xml_pasta, 1):
        for im in ET.parse(xml).getroot().findall('image'):
            nome = im.get('name')
            caminho = achar_imagem(pasta, nome)
            for i, e in enumerate(im):
                if e.tag != 'box' or e.get('label') != 'numero_regua':
                    continue
                at = {a.get('name'): a.text for a in e.findall('attribute')}
                raw = corr.get(nome, at.get('valor'))
                v, tipo = normalizar(raw)
                b = [float(e.get(k)) for k in ('xtl', 'ytl', 'xbr', 'ybr')]
                saida.append({
                    'lote': lote, 'imagem': nome, 'caminho': caminho, 'idx': i,
                    'raw': raw, 'valor_cm': v, 'tipo': tipo,
                    'legibilidade': at.get('legibilidade'),
                    'box': b, 'w': b[2]-b[0], 'h': b[3]-b[1]
                })
    return saida
