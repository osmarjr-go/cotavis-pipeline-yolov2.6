#!/usr/bin/env python3
"""CotaVis V3 | 27.4.2_PADDLEOCR_GLOBAL
OCR independente: Script 26.2 -> PaddleOCR DET + REC -> candidatos auditaveis.
Referencias: Zhou e Yang (2026), DOI 10.6180/jase.202612_35.031 (principal);
Wang et al. (2023), DOI 10.1002/rvr2.69 (complementar). As heuristicas abaixo
sao adaptacoes experimentais CotaVis, nao implementacoes literais dos artigos.
Nao importa EasyOCR/PyTorch/YOLO, nao treina, nao calcula cota, nao altera entradas.
Ambiente alvo: Python 3.12, PaddlePaddle 3.2.0, PaddleOCR 3.3.0, OpenCV 4.10.
"""
from __future__ import annotations
import os
import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PureWindowsPath
from itertools import combinations
import numpy as np
import cv2

VERSAO = '27.4.2_PADDLEOCR_GLOBAL'
MODELO_DET = os.environ.get('COTAVIS_OCR_DET', 'PP-OCRv5_server_det')  # V2.3: ex.: PP-OCRv5_mobile_det
MODELO_REC = os.environ.get('COTAVIS_OCR_REC', 'PP-OCRv5_server_rec')  # V2.3: ex.: PP-OCRv5_mobile_rec
EXEC26 = 'execucao_20261124_212431_116047'
HASH26 = '9832b7b698f8a91567363ba54773d1c3a565d147ebbee2f8513547e2baac0dbc'
PASTA26 = '26_tratamento_geometrico_hibrido_v3'
PASTA27 = '27_4_2_paddleocr_global_v3'
DIRETOS = {'ocr_numero', 'ocr_hipotese_uniao'}
BUSCA = {'ocr_fallback_suporte', 'ocr_fallback_regua', 'ocr_fallback_extremidade', 'ocr_fallback_lateral', 'ocr_centimetrico'}
P = dict(rec_min=.75, rec_forte=.90, rec_registro=.20, det_box=.35, det_pixel=.25,
         iou=.45, cobertura=.80, razao_area=.50, margem_assoc=.15,
         max_det_lado=1600, min_det_curto=220, max_ampliacao=4., batch_rec=8,
         tile_ratio=5., tile_overlap=.20,
         seq_min=4, seq_tol=.23, seq_gap_max=12, seq_lat=.50, max_unioes=12)
MET = 'IDENTIFICADOR_METRICO_CANDIDATO'
CM = 'MARCACAO_CENTIMETRICA_CANDIDATA'
HIP = 'HIPOTESE_METRICA_RECUPERADA_REVISAR'
IND = 'INDETERMINADO'
FRAG = 'FRAGMENTO_NUMERICO_POSSIVEL'
IRR = 'TEXTO_NAO_NUMERICO_OU_IRRELEVANTE'

# 1. Arquivos e rastreabilidade

def raiz_projeto():
    for p in [Path.cwd(), *Path(__file__).resolve().parents]:
        if (p/'08_resultados').is_dir(): return p
    return Path(__file__).resolve().parent.parent

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def ler_json(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def json_numpy(obj):
    # Converter tipos NumPy sem transformar numeros ou booleanos em strings.
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, np.bool_): return bool(obj)
    if isinstance(obj, np.integer): return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    raise TypeError(f'Tipo nao serializavel: {type(obj).__module__}.{type(obj).__name__}')

def json_text(v, **kwargs):
    # NaN/Infinity continuam proibidos para preservar JSON valido.
    return json.dumps(v, ensure_ascii=False, allow_nan=False, default=json_numpy, **kwargs)

def gravar_json(p,v):
    Path(p).write_text(json_text(v,indent=2),encoding='utf-8')
def csv_out(p,rows,fields):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter=';',extrasaction='ignore');w.writeheader()
        for r in rows: w.writerow({k:json_text(v) if isinstance(v,(dict,list,tuple,np.ndarray)) else json_numpy(v) if isinstance(v,np.generic) else v for k,v in r.items() if k in fields})
def ler_jsonl(p):
    with Path(p).open(encoding='utf-8-sig') as f: return [json.loads(s) for s in f if s.strip()]
def ler_imagem(p):
    a=cv2.imdecode(np.fromfile(str(p),dtype=np.uint8),cv2.IMREAD_COLOR)
    if a is None: raise ValueError(f'Imagem ilegivel: {p}')
    return a
def salvar_imagem(p,im):
    p.parent.mkdir(parents=True,exist_ok=True); ok,b=cv2.imencode('.png',im)
    if not ok: raise RuntimeError(f'Falha ao gravar {p}')
    b.tofile(str(p))
def resolver_imagem(r,raiz,alternativa):
    # Nao procurar por nome em todo o disco: evita imagem homonima de outro split.
    p=Path(r['caminho_imagem']); win=PureWindowsPath(r['caminho_imagem'])
    choices=[p]
    if alternativa: choices.insert(0,Path(alternativa)/r['imagem'])
    parts=list(win.parts)
    if '04_dataset_yolo' in parts: choices.append(raiz.joinpath(*parts[parts.index('04_dataset_yolo'):]))
    for q in choices:
        if q.is_file(): return q
    raise FileNotFoundError(f'Imagem original ausente: {p}. Use --imagens para indicar a pasta correta.')

# 2. Geometria: xyxy com limite superior exclusivo; matrizes de centros de pixels.

def valid(b): return isinstance(b,(list,tuple)) and len(b)==4 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in b) and b[2]>b[0] and b[3]>b[1]
def area(b): return (b[2]-b[0])*(b[3]-b[1]) if valid(b) else 0.
def inter(a,b):
    if not valid(a) or not valid(b): return 0.
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def cov(a,b): return inter(a,b)/max(area(a),1e-9)
def iou(a,b): return inter(a,b)/max(area(a)+area(b)-inter(a,b),1e-9)
def eq(a,b):
    return iou(a,b)>=P['iou'] or (min(area(a),area(b))/max(area(a),area(b),1e-9)>=P['razao_area'] and max(cov(a,b),cov(b,a))>=P['cobertura'])
def center(b): return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2],float)
def polybox(b): return [[b[0],b[1]],[b[2]-1,b[1]],[b[2]-1,b[3]-1],[b[0],b[3]-1]]
def bbox(p):
    a=np.asarray(p,float); return [float(a[:,0].min()),float(a[:,1].min()),float(a[:,0].max()+1),float(a[:,1].max()+1)]
def transform(p,m):
    a=np.asarray(p,float).reshape(-1,2); m=np.asarray(m,float)
    if m.shape!=(3,3) or not np.isfinite(m).all() or abs(np.linalg.det(m))<1e-12: raise ValueError('Matriz invalida')
    q=np.column_stack([a,np.ones(len(a))])@m.T
    if np.any(abs(q[:,2])<1e-12): raise ValueError('Projecao singular')
    q=q[:,:2]/q[:,2,None]
    if not np.isfinite(q).all(): raise ValueError('Projecao nao finita')
    return q.tolist()
def clip(b,w,h):
    if not valid(b): raise ValueError(f'Caixa invalida: {b}')
    q=[max(0,math.floor(b[0])),max(0,math.floor(b[1])),min(w,math.ceil(b[2])),min(h,math.ceil(b[3]))]
    if not valid(q): raise ValueError('Caixa vazia apos clipping')
    return q
def crop(im,b):
    x,y,X,Y=clip(b,im.shape[1],im.shape[0]); return im[y:Y,x:X].copy(),np.array([[1,0,x],[0,1,y],[0,0,1]],float)
def resize(im,m,scale):
    h,w=im.shape[:2]; W=max(1,round(w*scale)); H=max(1,round(h*scale)); sx,sy=W/w,H/h
    n=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]],float)
    return cv2.resize(im,(W,H),interpolation=cv2.INTER_CUBIC if scale>=1 else cv2.INTER_AREA),m@np.linalg.inv(n)
def rotate(im,m,k):
    h,w=im.shape[:2]; k%=4
    mats=[np.eye(3),np.array([[0,-1,h-1],[1,0,0],[0,0,1]]),np.array([[-1,0,w-1],[0,-1,h-1],[0,0,1]]),np.array([[0,1,0],[-1,0,w-1],[0,0,1]])]
    if k==0:return im,m
    return cv2.rotate(im,[None,cv2.ROTATE_90_CLOCKWISE,cv2.ROTATE_180,cv2.ROTATE_90_COUNTERCLOCKWISE][k]),m@np.linalg.inv(mats[k])
def warp_text(im,poly):
    # DET fornece quadrilatero; ordenar pelo casco e retificar apenas o recorte de texto.
    q=np.asarray(poly,np.float32).reshape(-1,2)
    if len(q)<3 or not np.isfinite(q).all(): raise ValueError('Poligono invalido')
    hull=cv2.convexHull(q).reshape(-1,2)
    if len(hull)<3 or cv2.contourArea(hull)<4: raise ValueError('Quadrilatero de texto degenerado: recorte rejeitado')
    if len(hull)!=4: q=cv2.boxPoints(cv2.minAreaRect(hull))
    else: q=hull
    c=q.mean(axis=0); q=q[np.argsort(np.arctan2(q[:,1]-c[1],q[:,0]-c[0]))]; q=np.roll(q,-int(np.argmin(q.sum(axis=1))),axis=0)
    W=max(2,round(max(np.linalg.norm(q[1]-q[0]),np.linalg.norm(q[2]-q[3]))));H=max(2,round(max(np.linalg.norm(q[3]-q[0]),np.linalg.norm(q[2]-q[1]))))
    if W*H<8 or W>5000 or H>5000: raise ValueError('Quadrilatero de texto degenerado')
    dst=np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]])
    return cv2.warpPerspective(im,cv2.getPerspectiveTransform(q,dst),(W,H),borderMode=cv2.BORDER_REPLICATE)
def roi_key(roi): return f"{roi['tipo']}:{roi['id_roi']}"
def numeric(t):
    t=str(t).strip(); return t if re.fullmatch(r'[0-9]{1,6}',t) else None

def validar_entrada(regs):
    seen=set(); counts=Counter()
    for r in regs:
        for k in ('imagem','caminho_imagem','largura','altura','rois','deteccoes_script25','eixos','associacoes'): 
            if k not in r: raise ValueError(f'Campo ausente: {k}')
        name=r['imagem']
        if name in seen or Path(name).name!=name or PureWindowsPath(name).name!=name: raise ValueError(f'Nome duplicado/invalido: {name}')
        seen.add(name); w,h=r['largura'],r['altura']
        if w<=0 or h<=0: raise ValueError('Dimensao invalida')
        ids=set(); keys=set()
        for d in r['deteccoes_script25']:
            if d['id_objeto'] in ids or not valid(d['box']): raise ValueError(f'Deteccao invalida: {name}')
            ids.add(d['id_objeto']); counts['deteccoes']+=1
        for roi in r['rois']:
            if roi_key(roi) in keys: raise ValueError(f'ROI duplicada: {name} {roi_key(roi)}')
            keys.add(roi_key(roi)); clip(roi['box'],w,h); counts[roi['tipo']]+=1
            for v in roi['variantes']:
                a=np.asarray(v['matriz_imagem_para_roi'],float); b=np.asarray(v['matriz_roi_para_imagem'],float)
                if a.shape!=(3,3) or b.shape!=(3,3) or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a@b,np.eye(3),atol=1e-6): raise ValueError(f'Matrizes inconsistentes: {name} {roi_key(roi)}')
                counts['variantes']+=1
    return dict(counts)

# 3. Preparacao adaptativa. Variantes nao equivalem a observacoes independentes.

def treatment(im,name):
    if name=='original': return im.copy()
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); cl=cv2.createCLAHE(2.,(8,8)).apply(g)
    if name=='clahe': return cv2.cvtColor(cl,cv2.COLOR_GRAY2BGR)
    if name=='gamma': return cv2.LUT(im,np.array([(i/255.)**.65*255 for i in range(256)],np.uint8))
    if name=='sharp': return cv2.addWeighted(im,1.5,cv2.GaussianBlur(im,(0,0),1),-.5,0)
    if name=='otsu': return cv2.cvtColor(cv2.threshold(cl,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)[1],cv2.COLOR_GRAY2BGR)
    if name=='hsv_vermelho':
        hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); mask=cv2.inRange(hsv,(0,55,45),(12,255,255))|cv2.inRange(hsv,(165,55,45),(179,255,255))
        if not .015<=np.count_nonzero(mask)/mask.size<=.80: return None
        return cv2.cvtColor(255-mask,cv2.COLOR_GRAY2BGR)
    raise ValueError(name)
def prep_rec(im):
    h,w=im.shape[:2]; s=min(4.,max(1.,48/min(h,w)),960/max(h,w)); im,_=resize(im,np.eye(3),s)
    pad=max(2,round(.08*min(im.shape[:2]))); return cv2.copyMakeBorder(im,pad,pad,pad,pad,cv2.BORDER_REPLICATE)

def load_aligned(roi,raiz,entrada):
    # Usa variante geometrica do 26 apenas se arquivo e matriz puderem ser conferidos.
    for v in roi['variantes']:
        if v['variante']!='alinhada_A': continue
        p=Path(v['arquivo']); win=PureWindowsPath(v['arquivo']); parts=list(win.parts)
        choices=[p]
        if EXEC26 in parts: choices.append(entrada.joinpath(*parts[parts.index(EXEC26)+1:]))
        if '08_resultados' in parts: choices.append(raiz.joinpath(*parts[parts.index('08_resultados'):]))
        for q in choices:
            if q.is_file():
                im=ler_imagem(q)
                if im.shape[:2]!=(v['altura'],v['largura']): raise ValueError(f'Variante com tamanho incorreto: {q}')
                return im,np.asarray(v['matriz_roi_para_imagem'],float),v.get('poligono_valido_roi')
    return None

# 4. Interface oficial PaddleOCR 3.3.0, separando DET e REC.

def result_dict(x):
    if hasattr(x,'json'):
        d=x.json; d=d() if callable(d) else d
    else: d=x
    if isinstance(d,str): d=json.loads(d)
    if not isinstance(d,dict): d=dict(d)
    return d.get('res',d)
class Paddle:
    def __init__(self,threads,batch):
        import paddle,paddleocr
        from paddleocr import TextDetection,TextRecognition
        self.batch=batch
        self.env={'paddle':paddle.__version__,'paddleocr':paddleocr.__version__,'device':'cpu','cpu_threads':threads,'batch_rec':batch}
        if paddleocr.__version__!='3.3.0': print('AVISO: API desenvolvida para PaddleOCR 3.3.0',flush=True)
        self.det=TextDetection(model_name=MODELO_DET,device='cpu',enable_mkldnn=False,cpu_threads=threads)
        self.rec=TextRecognition(model_name=MODELO_REC,device='cpu',enable_mkldnn=False,cpu_threads=threads)
    def detect(self,im):
        res=list(self.det.predict(input=im,batch_size=1,limit_side_len=P['max_det_lado'],limit_type='max',thresh=P['det_pixel'],box_thresh=P['det_box']))
        if len(res)!=1: raise RuntimeError('DET: numero inesperado de resultados')
        d=result_dict(res[0]); polys=d['dt_polys'];scores=d['dt_scores']
        if len(polys)!=len(scores): raise RuntimeError('DET: caixas e scores incompativeis')
        return [(np.asarray(q,float),float(s)) for q,s in zip(polys,scores)]
    def recognize(self,images):
        if not images:return []
        res=list(self.rec.predict(input=images,batch_size=min(self.batch,len(images))))
        if len(res)!=len(images):raise RuntimeError('REC: numero de resultados diferente de recortes')
        out=[]
        for x in res:
            d=result_dict(x); t=str(d['rec_text']); s=float(d['rec_score'])
            if not math.isfinite(s) or not 0<=s<=1: raise ValueError('Score REC invalido')
            out.append((t,s))
        return out

# 5. Evidencias e tentativas. A caixa de REC direto e somente ROI, nunca glifo localizado.
class ImageOCR:
    def __init__(self,r,im,engine,raiz,entrada,modo):
        self.r=r;self.im=im;self.engine=engine;self.raiz=raiz;self.entrada=entrada;self.modo=modo
        self.readings=[];self.attempts=[];self.errors=[];self.done=set();self.det_done=set();self.jobs=[];self.det_boxes=[];self.cache={}
    def log_error(self,stage,key,e):self.errors.append(dict(imagem=self.r['imagem'],etapa=stage,roi=key,erro=str(e)))
    def queue(self,im,roi,poly,prec,source,variant,angle,det_score=None,orig_box=None,parents=None):
        q=prep_rec(im); box=bbox(poly)
        key=(roi_key(roi),source,variant,angle,tuple(round(x,2) for x in box))
        if key in self.done:return
        self.done.add(key)
        meta=dict(imagem=self.r['imagem'],id_roi=roi['id_roi'],tipo_roi=roi['tipo'],ids_objetos=roi.get('ids_objetos',[]),origem=source,tratamento=variant,orientacao=angle,box_imagem=box,poligono_imagem=poly,precisao_espacial=prec,confianca_det=det_score,box_roi=orig_box or roi['box'],pais_uniao=parents or [])
        # Cache por pixels reais, sem apagar a proveniencia de cada leitura.
        digest=hashlib.sha256(str(q.shape).encode()+q.tobytes()).hexdigest()
        self.jobs.append((q,meta,digest))
    def flush(self):
        jobs,self.jobs=self.jobs,[]
        step=getattr(self.engine,'batch',8)
        for i in range(0,len(jobs),step):
            batch=jobs[i:i+step]; missing={k:im for im,_,k in batch if k not in self.cache};t=time.perf_counter()
            try:
                if missing:
                    vals=self.engine.recognize(list(missing.values()));self.cache.update(zip(missing,vals))
                ms=round((time.perf_counter()-t)*1000,3)
                self.attempts.append(dict(imagem=self.r['imagem'],etapa='REC_BATCH',roi='',tratamento='',quantidade=len(batch),inferencias=len(missing),tempo_ms=ms,status='OK'))
                for _,meta,k in batch:
                    text,score=self.cache[k];self.readings.append(dict(**meta,id_leitura=f'L{len(self.readings)+1:05d}',hash_recorte=k,texto_bruto=text,texto_numerico=numeric(text),confianca=score))
            except Exception as e:
                self.log_error('REC_BATCH',str(i),e);self.attempts.append(dict(imagem=self.r['imagem'],etapa='REC_BATCH',roi='',quantidade=len(batch),inferencias=len(missing),status='ERRO'))
    def direct(self,roi,variants,angles=(0,),parents=None):
        try:
            im,m=crop(self.im,roi['box']); h,w=im.shape[:2];poly=transform(polybox([0,0,w,h]),m)
            for name in variants:
                v=treatment(im,name)
                if v is None:continue
                for k in angles:
                    q,_=rotate(v,m,k);self.queue(q,roi,poly,'ROI_INTEIRA','REC_DIRETO',name,k*90,parents=parents)
        except Exception as e:self.log_error('REC_DIRETO',roi_key(roi),e)
    def detect(self,roi,variant='original',aligned=False,k=0,tiles=True):
        key=(tuple(roi['box']),variant,aligned,k)
        if key in self.det_done:return
        self.det_done.add(key);t=time.perf_counter()
        try:
            validpoly=None
            if aligned:
                got=load_aligned(roi,self.raiz,self.entrada)
                if got is None:
                    self.attempts.append(dict(imagem=self.r['imagem'],etapa='DET',roi=roi_key(roi),tratamento='alinhada_A',status='VARIANTE_AUSENTE',inferencias=0));return
                im,m,validpoly=got
            else:im,m=crop(self.im,roi['box'])
            original_m=m.copy()
            im=treatment(im,variant)
            if im is None:return
            im,m=rotate(im,m,k)
            # Faixas altas: escala por lado curto sem perder detalhe por downsampling global.
            h,w=im.shape[:2];s=min(P['max_ampliacao'],max(1.,P['min_det_curto']/min(h,w)),P['max_det_lado']/max(h,w))
            detim,dm=resize(im,m,s)
            boxes=self.engine.detect(detim)
            self.attempts.append(dict(imagem=self.r['imagem'],etapa='DET',roi=roi_key(roi),tratamento=('alinhada_A_' if aligned else '')+variant,orientacao=k*90,quantidade=len(boxes),inferencias=1,tempo_ms=round((time.perf_counter()-t)*1000,3),status='OK'))
            for q,score in boxes:
                if q.ndim!=2 or q.shape[1]!=2 or len(q)<4 or not np.isfinite(q).all() or not math.isfinite(score):continue
                if not 0<=score<=1:continue
                poly=transform(q,dm); box=bbox(poly)
                if area(box)<4 or cov(box,[0,0,self.r['largura'],self.r['altura']])<.95 or cov(box,roi['box'])<.80:continue
                if validpoly is not None:
                    # Descartar deteccoes em pixels artificiais da rotacao.
                    local=transform(poly,np.linalg.inv(original_m)); contour=np.asarray(validpoly,np.float32)
                    if any(cv2.pointPolygonTest(contour,tuple(map(float,p)),True)<-2 for p in local):continue
                try:qim=warp_text(detim,q)
                except ValueError:continue
                self.det_boxes.append(dict(box=box,poly=poly,roi=roi_key(roi),score=score))
                self.queue(qim,roi,poly,'POLIGONO_DETECTADO_PADDLE','DET_REC',('alinhada_A_' if aligned else '')+variant,k*90,score)
            # Evita reduzir caracteres pequenos em suportes compridos. Faixas sobrepostas
            # preservam as coordenadas originais e sao consolidadas globalmente.
            if tiles and not aligned and k==0:
                x,y,X,Y=clip(roi['box'],self.r['largura'],self.r['altura']); bw,bh=X-x,Y-y
                long,short=max(bw,bh),min(bw,bh)
                if long>max(600,P['tile_ratio']*short):
                    size=min(long,max(320,round(P['tile_ratio']*short))); stride=max(1,round(size*(1-P['tile_overlap'])))
                    starts=list(range(0,long-size+1,stride))
                    if starts[-1]!=long-size:starts.append(long-size)
                    for j,start in enumerate(starts):
                        bb=[x,y+start,X,y+start+size] if bh>=bw else [x+start,y,x+start+size,Y]
                        tile=dict(tipo=roi['tipo'],id_roi=f"{roi['id_roi']}_FAIXA{j+1:02d}",ids_objetos=roi['ids_objetos'],box=bb,variantes=[])
                        self.detect(tile,variant,tiles=False)
        except Exception as e:self.log_error('DET',roi_key(roi),e);self.attempts.append(dict(imagem=self.r['imagem'],etapa='DET',roi=roi_key(roi),tratamento=variant,status='ERRO',inferencias=1))
    def retry_detected(self):
        # Recuperacao local por tratamentos; nao muda a localizacao DET ja obtida.
        groups=group_readings(self.readings)
        for g in groups:
            best=max(g,key=lambda x:x['confianca']);
            if not any(x['precisao_espacial']=='POLIGONO_DETECTADO_PADDLE' for x in g):continue
            if numeric(best['texto_bruto']) and best['confianca']>=P['rec_forte']:continue
            d=max((x for x in g if x['precisao_espacial']=='POLIGONO_DETECTADO_PADDLE'),key=lambda x:x['confianca'])
            try:
                qim=warp_text(self.im,d['poligono_imagem']); roi=dict(tipo=d['tipo_roi'],id_roi=d['id_roi'],ids_objetos=d['ids_objetos'],box=d['box_roi'])
                for name in ('clahe','sharp'):
                    q=treatment(qim,name);self.queue(q,roi,d['poligono_imagem'],d['precisao_espacial'],'REC_REPROCESSADO',name,0,d['confianca_det'])
            except Exception as e:
                self.log_error('REC_REPROCESSADO',d['id_roi'],e) # evidencia original preservada
        self.flush()

# 6. Consolidacao global: ancoras precisas, sem encadear caixas vizinhas.

def group_readings(readings):
    groups=[]
    for x in sorted(readings,key=lambda r:(r['precisao_espacial']!='ROI_INTEIRA',r['confianca']),reverse=True):
        choices=[(iou(x['box_imagem'],g[0]['box_imagem']),i) for i,g in enumerate(groups) if eq(x['box_imagem'],g[0]['box_imagem'])]
        # Uma ROI inteira que abrange varios glifos nao deve votar em qualquer um deles.
        if x['precisao_espacial']=='ROI_INTEIRA':
            overlap=[g for g in groups if g[0]['precisao_espacial']!='ROI_INTEIRA' and cov(g[0]['box_imagem'],x['box_imagem'])>=.8]
            if len(overlap)>1: choices=[]
        if choices:groups[max(choices)[1]].append(x)
        else:groups.append([x])
    return groups

def consolidate(readings):
    out=[]
    for i,g in enumerate(physical_groups(readings),1):
        anchor=g[0]; votes=defaultdict(dict)
        for x in g:
            t=x['texto_numerico']; s=x['confianca']
            if t is not None and s>=P['rec_registro']:
                # Mesmo recorte de pixels nao conta duas vezes; rotacoes nao sao votos independentes.
                votes[t][x['hash_recorte']]=max(s,votes[t].get(x['hash_recorte'],0))
        alts=[]
        for t,ds in votes.items():
            ss=list(ds.values()); strong=[s for s in ss if s>=P['rec_min']]
            alts.append(dict(texto=t,confianca_maxima=max(ss),variantes_distintas=len(ss),variantes_fortes=len(strong),media_fortes=float(np.mean(strong)) if strong else 0.))
        alts.sort(key=lambda a:(a['variantes_fortes']>0,a['media_fortes'],a['confianca_maxima'],min(a['variantes_fortes'],3)),reverse=True)
        win=alts[0] if alts else None
        conflict=bool(win and any(a['confianca_maxima']>=P['rec_min'] and win['confianca_maxima']-a['confianca_maxima']<.12 for a in alts[1:]))
        nonnum=max((x['confianca'] for x in g if x['texto_bruto'].strip() and x['texto_numerico'] is None),default=0.)
        if win and nonnum>=P['rec_forte'] and win['confianca_maxima']-nonnum<.10:conflict=True
        out.append(dict(id_candidato=f'P{i:04d}',texto=win['texto'] if win else None,confianca_maxima=win['confianca_maxima'] if win else 0.,alternativas=alts,divergencia=conflict,box_imagem=anchor['box_imagem'],poligono_imagem=anchor['poligono_imagem'],precisao_espacial=anchor['precisao_espacial'],ids_leituras=[x['id_leitura'] for x in g],origens=sorted(set(x['origem'] for x in g)),ids_rois=sorted(set(x['id_roi'] for x in g)),ids_objetos=sorted({y for x in g for y in x['ids_objetos']}),tipos_rois=sorted(set(x['tipo_roi'] for x in g)),pais_uniao=sorted({y for x in g for y in x['pais_uniao']}),categoria=IND,alertas=[],id_regua=None,associacoes=[],validacao='NAO_VALIDADO',hipotese_contextual=None))
    for c in out:
        c['roi_multiplos_textos']=bool(c['precisao_espacial']=='ROI_INTEIRA' and sum(z['precisao_espacial']!='ROI_INTEIRA' and cov(z['box_imagem'],c['box_imagem'])>=.8 and z['texto'] is not None and z['confianca_maxima']>=P['rec_min'] for z in out)>1)
    return out

# 7. Contexto geometrico: separar reconhecimento, classificacao e associacao.

def rulers(r):return [d for d in r['deteccoes_script25'] if d['classe_id']==1]
def axis(r,d):
    e=r['eixos'].get(d['id_objeto'],{});b=d['box'];trusted=e.get('status')=='EIXO_CANDIDATO' and e.get('angulo') is not None
    a=math.radians(e['angulo'] if trusted else (90 if b[3]-b[1]>=b[2]-b[0] else 0));u=np.array([math.cos(a),math.sin(a)]);v=np.array([-u[1],u[0]])
    return u,v,trusted

def geometry(r,c,d):
    b=d['box'];q=c['box_imagem'];u,v,trust=axis(r,d); delta=center(q)-center(b)
    L=abs(u[0])*(b[2]-b[0])+abs(u[1])*(b[3]-b[1]);W=abs(v[0])*(b[2]-b[0])+abs(v[1])*(b[3]-b[1]);L=max(L,1);W=max(W,1)
    a=float(delta@u)/L;z=float(delta@v)/W
    longitudinal=max(0,abs(a)-.5);lateral=max(0,abs(z)-.5)
    supports=[s['id_objeto'] for s in r['deteccoes_script25'] if s['classe_id']==0 and cov(q,s['box'])>=.5]
    sid=d.get('id_suporte'); conflict=bool(supports and sid and sid not in supports)
    score=1/(1+4*longitudinal+lateral+.4*(not trust)+1.0*conflict)
    return dict(id_regua=d['id_objeto'],score_geometrico=round(score,5),posicao_axial=a,posicao_lateral=z,cobertura_regua=cov(q,b),eixo_confiavel=trust,conflito_suporte=conflict,dentro_limites=longitudinal<=.30 and lateral<=1.6,comprimento=L,largura=W)

def centimeter_value(t):
    return int(t) if t is not None and len(t)==2 and 0<=int(t)<=98 and int(t)%2==0 else None

def sequences(r,candidates):
    # Ajuste robusto local por regua e coluna; nao cruza a transicao 02 -> 98.
    # Minimo quatro leituras DET, sem concatenar segmentos ou interpolar agua.
    out=[]
    for d in rulers(r):
        rid=d['id_objeto'];u,v,trust=axis(r,d);b=d['box']; origin=center(b)
        if not trust:continue
        pts=[]
        for c in candidates:
            n=centimeter_value(c['texto']);q=c['box_imagem']
            if n is None or c['confianca_maxima']<P['rec_min'] or c['divergencia'] or c['precisao_espacial']=='ROI_INTEIRA' or cov(q,b)<.65:continue
            z=center(q)-origin;pts.append((float(z@u),float(z@v),n,c))
        pts.sort(key=lambda x:x[0]); remaining=pts[:]; idx=0
        width=max(1,abs(v[0])*(b[2]-b[0])+abs(v[1])*(b[3]-b[1]))
        while len(remaining)>=P['seq_min']:
            best=[]; best_err=float('inf')
            for a,j in combinations(remaining,2):
                dn=j[2]-a[2]; dx=j[0]-a[0]
                if not 4<=abs(dn)<=P['seq_gap_max']*2 or abs(j[1]-a[1])>P['seq_lat']*width or dx<=0:continue
                step=dx/dn
                if abs(step)<.25:continue
                matched=[p for p in remaining if abs(p[1]-a[1])<=P['seq_lat']*width and abs(p[0]-(a[0]+step*(p[2]-a[2])))<=max(2.,abs(step)*2*P['seq_tol'])]
                # Apenas um ponto por valor (duplicatas/reflexos).
                by={}
                for p in matched:
                    err=abs(p[0]-(a[0]+step*(p[2]-a[2])))
                    if p[2] not in by or err<by[p[2]][0]:by[p[2]]=(err,p)
                ordered=sorted([x[1] for x in by.values()],key=lambda x:x[0]); chunks=[];cur=[]
                for p in ordered:
                    if cur and (abs(p[2]-cur[-1][2])>P['seq_gap_max']*2 or (p[2]-cur[-1][2])*step<=0):chunks.append(cur);cur=[]
                    cur.append(p)
                if cur:chunks.append(cur)
                for chunk in chunks:
                    err=sum(abs(p[0]-(a[0]+step*(p[2]-a[2]))) for p in chunk)
                    if len(chunk)>len(best) or (len(chunk)==len(best) and err<best_err):best=chunk;best_err=err
            if len(best)<P['seq_min']:break
            idx+=1; sid=f'{rid}_SEQ{idx:02d}'; vals=[p[2] for p in best]; positions=[p[0] for p in best]; coef=np.polyfit(vals,positions,1)
            out.append(dict(id_sequencia=sid,id_regua=rid,ids_candidatos=[p[3]['id_candidato'] for p in best],valores=vals,posicoes_axiais=positions,posicoes_laterais=[p[1] for p in best],sentido='CRESCENTE_NO_EIXO' if coef[0]>0 else 'DECRESCENTE_NO_EIXO',ajuste_px_por_unidade_exploratorio=float(coef[0]),intercepto_exploratorio=float(coef[1]),status='SEQUENCIA_CANDIDATA_NAO_CALIBRADA'))
            used={p[3]['id_candidato'] for p in best};remaining=[p for p in remaining if p[3]['id_candidato'] not in used]
    return out

def classify(r,cs,seqs):
    nums=[d for d in r['deteccoes_script25'] if d['classe_id']==2]; rs=rulers(r)
    members=defaultdict(list)
    for s in seqs:
        for cid in s['ids_candidatos']:members[cid].append(s)
    for c in cs:
        t=c['texto'];q=c['box_imagem']; conf=c['confianca_maxima']; cid=c['id_candidato']
        metrics=[n for n in nums if eq(q,n['box']) or cov(q,n['box'])>=.70 or cov(n['box'],q)>=.80 and area(q)/area(n['box'])<=3]
        c['ids_numeros_yolo']=[n['id_objeto'] for n in metrics]; opts=[geometry(r,c,d) for d in rs]; opts=[x for x in opts if x['dentro_limites'] and not x['conflito_suporte']];opts.sort(key=lambda x:x['score_geometrico'],reverse=True)
        c['associacoes']=opts;c['id_regua']=None;c['categoria']=IND;c['alertas']=[];c['associacao_status']='SEM_ASSOCIACAO'
        if opts:
            first=opts[0];margin=first['score_geometrico']-(opts[1]['score_geometrico'] if len(opts)>1 else 0.)
            if margin>=P['margem_assoc'] and first['eixo_confiavel']:
                c['id_regua']=first['id_regua'];c['associacao_status']='GEOMETRIA_PROVISORIA'
            else:c['associacao_status']='AMBIGUA_OU_EIXO_INDETERMINADO'
        c['associacoes_script26']=[a for a in r['associacoes'] if a['id_numero'] in c['ids_numeros_yolo']]
        # Associacao do 26 e uma evidencia extra; nao sobrepor sequencia/ambiguidade fisica.
        legacy=[a for a in c['associacoes_script26'] if a.get('status')=='CANDIDATA_NAO_VALIDADA' and a.get('candidatos')]
        legacy_ids={a['candidatos'][0]['id_regua'] for a in legacy if a['candidatos'][0].get('dentro_limites') and a['candidatos'][0].get('eixo_confiavel') and not a['candidatos'][0].get('conflito_suportes') and a['candidatos'][0]['id_regua'] in {x['id_regua'] for x in opts}}
        if len(legacy_ids)==1 and not c['id_regua'] and len(opts)==1:
            c['id_regua']=next(iter(legacy_ids));c['associacao_status']='GEOMETRIA_SCRIPT26_PROVISORIA'
        inside=max((cov(q,d['box']) for d in rs),default=0.);c['cobertura_regua_maxima']=inside
        c['ids_sequencias']=[s['id_sequencia'] for s in members[cid]]
        if t is None:c['categoria']=IRR;c['alertas'].append('SEM_TEXTO_NUMERICO');continue
        if conf<P['rec_min']:c['alertas'].append('BAIXA_CONFIANCA');continue
        if c['divergencia']:c['alertas'].append('TEXTOS_CONCORRENTES_PADDLE');continue
        if c.get('roi_multiplos_textos'):c['alertas'].append('ROI_INTEIRA_CONTEM_MULTIPLOS_TEXTOS');continue
        if members[cid]:
            c['categoria']=CM; ids={s['id_regua'] for s in members[cid]}; c['id_regua']=next(iter(ids)) if len(ids)==1 else None;c['associacao_status']='SEQUENCIA_PROVISORIA' if len(ids)==1 else 'SEQUENCIAS_AMBIGUAS';continue
        # Marcacoes centimétricas isoladas: manter como hipotese, sem credito metrico.
        if inside>=.65 and not metrics:
            if centimeter_value(t) is not None and c['precisao_espacial']!='ROI_INTEIRA':c['categoria']=CM;c['alertas'].append('SEM_SEQUENCIA_CONFIRMADA')
            elif len(t)==1:c['categoria']=FRAG
            else:c['alertas'].append('TEXTO_INTERNO_SEM_CONTEXTO')
            continue
        if t.startswith('0'):c['alertas'].append('ZERO_INICIAL_OU_CONVENCAO_INDETERMINADA');continue
        # Comparar tamanho local com caracteres centimétricos da mesma regua.
        ref=[area(z['box_imagem']) for z in cs if z['id_candidato'] in members and c['id_regua'] and any(s['id_regua']==c['id_regua'] for s in members[z['id_candidato']])]
        relative=area(q)/max(float(np.median(ref)),1.) if ref else None;c['razao_area_cm']=relative
        if metrics and inside>=.65 and (centimeter_value(t) is not None or len(t)==1) and (relative is None or relative<2.):
            c['alertas'].append('POSSIVEL_CONFUSAO_COM_ESCALA');continue
        if metrics:
            c['categoria']=MET
            if not c['id_regua']:c['alertas'].append('IDENTIFICADOR_SEM_ASSOCIACAO_UNIVOCA')
            if c['precisao_espacial']=='ROI_INTEIRA':c['alertas'].append('LOCALIZACAO_LIMITADA_A_ROI')
        elif inside<.65 and opts and c['precisao_espacial']!='ROI_INTEIRA' and conf>=P['rec_forte'] and (relative is None or relative>=1.5):
            c['categoria']=HIP;c['alertas'].append('RECUPERADO_SEM_YOLO_NUMERO')
        else:c['alertas'].append('CONTEXTO_METRICO_INSUFICIENTE')
        if len(t)>=3:c['alertas'].append('CONVENCAO_METRICA_A_CONFIRMAR')
    # Uma regua nao recebe credito se ha numeros concorrentes em regioes distintas.
    by=defaultdict(list)
    for c in cs:
        if c['categoria']==MET and c['id_regua']:by[c['id_regua']].append(c)
    credited=[]
    for rid,cc in by.items():
        if len(cc)==1:credited.append(rid)
        else:
            for c in cc:c['alertas'].append('MULTIPLOS_CANDIDATOS_METRICOS_NO_SEGMENTO');c['associacao_status']='MULTIPLOS_CANDIDATOS_REVISAR'
    return sorted(credited)

# 8. Hipoteses de recuperacao: jamais sobrescrever OCR bruto.

def contextual(r,cs,seqs):
    # Interpola apenas fragmento localizado entre duas leituras da mesma sequencia.
    idx={c['id_candidato']:c for c in cs};hyp=[];trans=[]
    for s in seqs:
        d=next(d for d in rulers(r) if d['id_objeto']==s['id_regua']);u,v,_=axis(r,d);o=center(d['box'])
        points=list(zip(s['posicoes_axiais'],s['posicoes_laterais'],s['valores'],s['ids_candidatos']));points.sort()
        for a,b in zip(points,points[1:]):
            if abs(a[2]-b[2])!=4:continue
            target=(a[2]+b[2])//2;pos=(a[0]+b[0])/2;lat=(a[1]+b[1])/2
            for c in cs:
                if c['categoria'] not in (FRAG,IND) or c['precisao_espacial']=='ROI_INTEIRA' or cov(c['box_imagem'],d['box'])<.65:continue
                t=c['texto'];z=center(c['box_imagem'])-o
                if t is None or len(t)!=1 or t not in f'{target:02d}':continue
                if abs(float(z@u)-pos)<=max(2,abs(b[0]-a[0])*.20) and abs(float(z@v)-lat)<=max(3,(d['box'][2]-d['box'][0])*.25):
                    hyp.append(dict(id_candidato=c['id_candidato'],id_regua=s['id_regua'],id_sequencia=s['id_sequencia'],texto_bruto=t,hipotese=f'{target:02d}',ancoras=[a[3],b[3]],status='HIPOTESE_INTERPOLACAO_REVISAR'))
    by=defaultdict(list)
    for h in hyp:by[h['id_candidato']].append(h)
    for cid,hh in by.items():
        if len({h['hipotese'] for h in hh})==1:idx[cid]['hipotese_contextual']=hh[0]['hipotese']
        else:idx[cid]['alertas'].append('HIPOTESES_CONTEXTUAIS_CONCORRENTES')
    # Detectar possivel reinicio em sequencias do mesmo suporte. Nao fundir caixas/reguas.
    dmap={d['id_objeto']:d for d in rulers(r)}
    for a,b in combinations(seqs,2):
        da,db=dmap[a['id_regua']],dmap[b['id_regua']]
        if a['id_regua']!=b['id_regua'] and (not da.get('id_suporte') or da.get('id_suporte')!=db.get('id_suporte')):continue
        for lo,hi in [(a,b),(b,a)]:
            if min(lo['valores'])>6 or max(hi['valores'])<94:continue
            x=idx[lo['ids_candidatos'][lo['valores'].index(min(lo['valores']))]];y=idx[hi['ids_candidatos'][hi['valores'].index(max(hi['valores']))]]
            u,v,_=axis(r,dmap[lo['id_regua']]);delta=center(y['box_imagem'])-center(x['box_imagem']); step=abs(lo['ajuste_px_por_unidade_exploratorio'])*2
            expected=-1 if lo['sentido']=='CRESCENTE_NO_EIXO' else 1
            if 0<float(delta@u)*expected<=max(8,step*8) and abs(float(delta@v))<=max(5,step*8):trans.append(dict(sequencia_superior=lo['id_sequencia'],sequencia_inferior=hi['id_sequencia'],ancoras=[x['id_candidato'],y['id_candidato']],status='TRANSICAO_CANDIDATA_REVISAR'))
    return hyp,trans

# 9. Planejamento dos recortes: suporte + escala sempre; fallback somente quando necessario.

def plan(r):
    rois=[x for x in r['rois'] if x['tipo'] in DIRETOS|BUSCA]
    return dict(diretos=[x for x in rois if x['tipo'] in DIRETOS],base=[x for x in rois if x['tipo'] in {'ocr_fallback_suporte','ocr_centimetrico'}],fallback=[x for x in rois if x['tipo'] in {'ocr_fallback_extremidade','ocr_fallback_lateral','ocr_fallback_regua'}])
def process(r,im,engine,raiz,entrada,modo):
    o=ImageOCR(r,im,engine,raiz,entrada,modo);p=plan(r)
    for roi in p['diretos']:o.direct(roi,('original','clahe'))
    for roi in p['base']:o.detect(roi)
    # Se nenhum suporte/regua foi localizado, busca integral exploratoria.
    if not p['base']:
        roi=dict(tipo='ocr_fallback_integral',id_roi='IMG',ids_objetos=[],box=[0,0,r['largura'],r['altura']],variantes=[]);o.detect(roi)
    o.flush()
    # Investigacao direta adicional se a leitura inicial nao for forte e coerente.
    for roi in p['diretos']:
        rr=[x for x in o.readings if x['id_roi']==roi['id_roi'] and x['tipo_roi']==roi['tipo'] and x['origem']=='REC_DIRETO']; strong={x['texto_numerico'] for x in rr if x['texto_numerico'] and x['confianca']>=P['rec_min']}
        if len(strong)!=1 or max((x['confianca'] for x in rr if x['texto_numerico']),default=0.)<P['rec_forte'] or modo=='experimental':
            o.direct(roi,('gamma','sharp','otsu','hsv_vermelho'));o.detect(roi,'original')
            o.direct(roi,('original',),(1,2,3))
    o.flush()
    cs=consolidate(o.readings);ss=sequences(r,cs);credit=classify(r,cs,ss)
    pending={d['id_objeto'] for d in rulers(r)}-set(credit)
    # Busca em escala independente do credito metrico; uma escala pobre merece nova tentativa.
    seq_r={s['id_regua'] for s in ss}
    for roi in p['base']:
        ids=set(roi['ids_objetos']); is_scale=roi['tipo']=='ocr_centimetrico'
        if modo=='experimental' or (is_scale and not ids&seq_r) or (not is_scale and not any(c['categoria']==MET and cov(c['box_imagem'],roi['box'])>.7 for c in cs)):
            o.detect(roi,'clahe')
            if is_scale:
                o.detect(roi,'original',aligned=True)
                if modo=='experimental':o.detect(roi,'original',aligned=True,k=2)
    for roi in p['fallback']:
        ids=set(roi['ids_objetos'])
        if modo=='experimental' or ids&pending:
            # Extremos e regua ampliada em modo completo; laterais tambem quando pendente.
            o.detect(roi,'original')
            if modo=='experimental':o.detect(roi,'clahe')
    o.flush()
    for roi in p['base']:
        rr=[x for x in o.readings if x['tipo_roi']==roi['tipo'] and set(x['ids_objetos'])==set(roi['ids_objetos']) and x['texto_numerico'] and x['confianca']>=P['rec_min']]
        if not rr or modo=='experimental':
            for k in (1,2,3):o.detect(roi,'original',k=k)
    o.flush()
    # Unioes adicionais apenas em caixas YOLO de numeros proximas, mesmo suporte.
    nums=[d for d in r['deteccoes_script25'] if d['classe_id']==2]; un=0
    for a,b in combinations(nums,2):
        if un>=P['max_unioes']:break
        A,B=a['box'],b['box']; sa,sb=a.get('id_suporte'),b.get('id_suporte')
        if not sa or sa!=sb or eq(A,B):continue
        dx=max(0,A[0]-B[2],B[0]-A[2]);dy=max(0,A[1]-B[3],B[1]-A[3]);scale=min(max(A[2]-A[0],A[3]-A[1]),max(B[2]-B[0],B[3]-B[1]))
        # Nao unir duas etiquetas metricas de segmentos explicitamente diferentes.
        if a.get('id_regua') and b.get('id_regua') and a['id_regua']!=b['id_regua']:continue
        if math.hypot(dx,dy)>.25*scale:continue
        box=[min(A[0],B[0]),min(A[1],B[1]),max(A[2],B[2]),max(A[3],B[3])]
        if area(box)>3*(area(A)+area(B)):continue
        un+=1; roi=dict(tipo='ocr_hipotese_uniao',id_roi=f"UNIAO_{a['id_objeto']}_{b['id_objeto']}",ids_objetos=[a['id_objeto'],b['id_objeto']],box=box,variantes=[])
        o.direct(roi,('original','clahe'),parents=roi['ids_objetos'])
    o.flush();o.retry_detected()
    cs=consolidate(o.readings);ss=sequences(r,cs);credit=classify(r,cs,ss)
    ridmap = {d['id_objeto']: d for d in rulers(r)}
    idx = {c['id_candidato']: c for c in cs}
    # Uma uniao sem localizacao DET continua hipotese, nunca credito automatico.
    for c in cs:
        value=centimeter_value(c['texto'])
        if value is not None and c['categoria'] in (MET,HIP) and c['precisao_espacial']!='ROI_INTEIRA':
            for seq in ss:
                d=ridmap[seq['id_regua']];u,v,trust=axis(r,d);delta=center(c['box_imagem'])-center(d['box']); step=seq['ajuste_px_por_unidade_exploratorio']; vals=seq['valores']
                if not trust or min(abs(value-z) for z in vals)>12:continue
                pred=seq['intercepto_exploratorio']+step*value
                lateral=float(np.median(seq['posicoes_laterais'])); widths=[max(1,abs(v[0])*(idx[i]['box_imagem'][2]-idx[i]['box_imagem'][0])+abs(v[1])*(idx[i]['box_imagem'][3]-idx[i]['box_imagem'][1])) for i in seq['ids_candidatos']]
                if abs(float(delta@u)-pred)<=max(2,abs(step)*.7) and abs(float(delta@v)-lateral)<=max(2,float(np.median(widths))*.6):
                    c['categoria']=CM;c['id_regua']=seq['id_regua'];c['associacao_status']='EXTENSAO_SEQUENCIA_PROVISORIA';c['alertas'].append('COMPATIVEL_COM_MODELO_DA_ESCALA');c['ids_sequencias'].append(seq['id_sequencia']);break
        if c['categoria']==MET and set(c['tipos_rois'])=={'ocr_hipotese_uniao'}:
            c['categoria']=HIP;c['alertas'].append('UNIAO_NAO_VALIDADA')
    credit=[rid for rid in credit if sum(c['categoria']==MET and c['id_regua']==rid for c in cs)==1]
    hh,tt=contextual(r,cs,ss)
    updated=reinterpret(r,o.readings)
    cs=updated['candidatos'];ss=updated['sequencias_centimetricas'];hh=updated['hipoteses_contextuais'];tt=updated['transicoes'];credit=updated['reguas_creditadas']
    return dict(reguas_caixas_agregadas=updated['reguas_caixas_agregadas'],reguas_caixas_sobrepostas_ambiguas=updated['reguas_caixas_sobrepostas_ambiguas'],imagem=r['imagem'],caminho_imagem=r['caminho_imagem'],largura=r['largura'],altura=r['altura'],candidatos=cs,leituras=o.readings,tentativas=o.attempts,erros=o.errors,sequencias_centimetricas=ss,hipoteses_contextuais=hh,transicoes=tt,reguas_detectadas=[d['id_objeto'] for d in rulers(r)],reguas_creditadas=credit,reguas_pendentes=sorted({d['id_objeto'] for d in rulers(r)}-set(credit)),eixos=r['eixos'],segmentos_candidatos=r.get('segmentos_candidatos',[]),cota_cm=None,linha_agua_detectada=False,validacao='NAO_VALIDADO',status=('FALHA_TOTAL' if o.errors and not any(x['status']=='OK' for x in o.attempts) else 'PARCIAL_COM_ERROS' if o.errors else 'PROCESSADA_NAO_VALIDADA'))

# 10. Visualizacoes independentes e relatorios

def visualize(out,r,im):
    colors={MET:(30,180,30),HIP:(0,180,255),CM:(255,130,0),IND:(0,180,255),FRAG:(0,180,255),IRR:(150,150,150)}
    groups={'01_identificadores_metricos':{MET,HIP},'02_marcacoes_centimetricas':{CM},'03_casos_duvidosos':{IND,FRAG,IRR,HIP},'04_todos':set(colors)}
    for folder,cats in groups.items():
        pic=im.copy();scale=max(.35,min(1.5,max(im.shape[:2])/1800)); thickness=max(1,round(scale*2))
        for c in r['candidatos']:
            if c['categoria'] not in cats:continue
            q=np.asarray(c['poligono_imagem'],np.int32);color=colors[c['categoria']];cv2.polylines(pic,[q],True,color,thickness)
            x,y=map(int,c['box_imagem'][:2]);label=str(c['texto'] or '?')
            if c['precisao_espacial']=='ROI_INTEIRA':label+=' [ROI]'
            if c['categoria']==CM and c['texto'] not in {'00','10','20','30','40','50','60','70','80','90'}:continue
            x=min(im.shape[1]-30,int(c['box_imagem'][2])+4);y=int((c['box_imagem'][1]+c['box_imagem'][3])/2)
            cv2.putText(pic,label,(max(0,x),max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,scale,color,thickness,cv2.LINE_AA)
        salvar_imagem(out/'visualizacoes'/folder/r['imagem'],pic)

def export(out,records,config,summary):
    gravar_json(out/'27_4_configuracao.json',config);gravar_json(out/'27_4_resumo.json',summary)
    with (out/'27_4_predicoes.jsonl').open('w',encoding='utf-8') as f:
        for r in records:f.write(json_text(r)+'\n')
    def rows(key):return [dict(imagem=r['imagem'],**{k:v for k,v in x.items() if k!='imagem'}) for r in records for x in r.get(key,[])]
    cs=rows('candidatos');fields=['imagem','id_candidato','texto','categoria','confianca_maxima','precisao_espacial','box_imagem','poligono_imagem','id_regua','associacao_status','ids_numeros_yolo','ids_sequencias','ids_rois','ids_objetos','ids_leituras','origens','alternativas','divergencia','alertas','hipotese_contextual','validacao','margem_global','score_global_experimental','id_regua_anterior_global']
    csv_out(out/'27_4_candidatos.csv',cs,fields)
    for name,cats in [('identificadores_metricos',{MET,HIP}),('marcacoes_centimetricas',{CM}),('indeterminados',{IND,FRAG,IRR})]:csv_out(out/f'27_4_{name}.csv',[c for c in cs if c['categoria'] in cats],fields)
    csv_out(out/'27_4_revisao_humana.csv',cs,fields+['texto_real','categoria_real','id_regua_real','correto','observacao_revisor'])
    csv_out(out/'27_4_leituras_brutas.csv',rows('leituras'),['imagem','id_leitura','id_roi','tipo_roi','origem','tratamento','orientacao','texto_bruto','texto_numerico','confianca','confianca_det','precisao_espacial','box_imagem','poligono_imagem','hash_recorte','pais_uniao'])
    csv_out(out/'27_4_tentativas.csv',rows('tentativas'),['imagem','etapa','roi','tratamento','orientacao','quantidade','inferencias','tempo_ms','status'])
    csv_out(out/'27_4_erros.csv',rows('erros'),['imagem','etapa','roi','erro'])
    csv_out(out/'27_4_sequencias_centimetricas.csv',rows('sequencias_centimetricas'),['imagem','id_sequencia','id_regua','ids_candidatos','valores','posicoes_axiais','posicoes_laterais','sentido','ajuste_px_por_unidade_exploratorio','status','reguas_alternativas'])
    csv_out(out/'27_4_hipoteses_contextuais.csv',rows('hipoteses_contextuais'),['imagem','id_candidato','id_regua','id_sequencia','texto_bruto','hipotese','ancoras','status','evidencias_equivalentes'])
    csv_out(out/'27_4_transicoes.csv',rows('transicoes'),['imagem','sequencia_superior','sequencia_inferior','ancoras','status','evidencias_equivalentes'])
    rr=[]
    for r in records:
        ct=Counter(c['categoria'] for c in r.get('candidatos',[]));rr.append(dict(imagem=r['imagem'],status=r['status'],reguas=len(r.get('reguas_detectadas',[])),metricos=ct[MET],recuperados=ct[HIP],centimetricos=ct[CM],indeterminados=ct[IND],fragmentos=ct[FRAG],reguas_creditadas=len(r.get('reguas_creditadas',[])),reguas_pendentes=len(r.get('reguas_pendentes',[])),sequencias=len(r.get('sequencias_centimetricas',[])),erros=len(r.get('erros',[])),tempo_segundos=r.get('tempo_segundos')))
    csv_out(out/'27_4_resultados_por_imagem.csv',rr,['imagem','status','reguas','metricos','recuperados','centimetricos','indeterminados','fragmentos','reguas_creditadas','reguas_pendentes','sequencias','erros','tempo_segundos'])

def comparar_baselines(out,records,raiz,config):
    """Comparacao descritiva posterior a inferencia; nenhuma leitura EasyOCR entra no modelo."""
    paths={
        '27_2':raiz/'08_resultados'/'27_2_ocr_especializado_v3'/'execucao_20261125_123337_409231'/'27_2_predicoes.jsonl',
        '27_3':raiz/'08_resultados'/'27_3_ocr_hibrido_contextual_v3'/'execucao_20261125_203752_254531'/'27_3_predicoes.jsonl'}
    maps={};info={}
    for k,p in paths.items():
        if not p.is_file():info[k]={'status':'AUSENTE','arquivo':str(p)};continue
        try:
            data=ler_jsonl(p);maps[k]={x['imagem']:x for x in data};info[k]={'status':'DISPONIVEL','arquivo':str(p),'sha256':sha(p)}
        except Exception as e:info[k]={'status':'ERRO_LEITURA','erro':str(e)}
    rows=[]
    for r in records:
        name=r['imagem'];b=maps.get('27_2',{}).get(name);h=maps.get('27_3',{}).get(name);ct=Counter(c['categoria'] for c in r.get('candidatos',[]))
        rows.append(dict(imagem=name,status_27_4=r['status'],metricos_27_2=b.get('quantidade_metricos') if b else None,metricos_27_3=h.get('metricos_27_3') if h else None,metricos_27_4=ct[MET],recuperados_27_4=ct[HIP],creditos_27_2=(b['quantidade_reguas']-len(b['reguas_pendentes_finais'])) if b and isinstance(b.get('reguas_pendentes_finais'),list) else None,creditos_27_3=h.get('reguas_creditadas_27_3') if h else None,creditos_27_4=len(r.get('reguas_creditadas',[])),observacao='COMPARACAO_DESCRITIVA_CRITERIOS_DISTINTOS_NAO_ACURACIA'))
    csv_out(out/'27_4_comparacao_anterior.csv',rows,['imagem','status_27_4','metricos_27_2','metricos_27_3','metricos_27_4','recuperados_27_4','creditos_27_2','creditos_27_3','creditos_27_4','observacao'])
    config['baselines_opcionais_pos_processamento']=info

# 11. Autotestes deterministicos, sem modelos ou fotografias anotadas.

def selftest():
    def check(c,m):
        if not c:raise AssertionError(m)
    check(numeric('300')=='300' and numeric('02')=='02' and numeric('O2') is None,'normalizacao')
    im=np.zeros((37,53,3),np.uint8);q,m=crop(im,[3,5,30,25]);v,n=resize(q,m,2.1);z,k=rotate(v,n,1)
    pt=[[10.,12.],[15.,20.]];check(np.allclose(transform(transform(pt,np.linalg.inv(k)),k),pt),'transformacao inversa')
    check(not eq([0,0,8,8],[0,0,30,30]) and not eq([0,0,10,10],[0,11,10,21]),'fragmentos e vizinhos')
    check(result_dict({'res':{'rec_text':'4','rec_score':.9}})['rec_text']=='4','parser API')
    class Fake:
        batch=8
        def detect(self,img):
            h,w=img.shape[:2];return [(np.array([[w*.5,h*.2],[w*.7,h*.2],[w*.7,h*.3],[w*.5,h*.3]]),.95)]
        def recognize(self,imgs):return [('4',.96) for x in imgs]
    r=dict(imagem='teste.png',caminho_imagem='teste.png',largura=200,altura=300,deteccoes_script25=[dict(classe_id=1,id_objeto='R001',box=[50,60,90,260],id_suporte='S001'),dict(classe_id=2,id_objeto='N001',box=[50,20,80,50],id_suporte='S001',id_regua='R001')],eixos={'R001':{'status':'EIXO_CANDIDATO','angulo':90}},associacoes=[],rois=[dict(tipo='ocr_numero',id_roi='N001',ids_objetos=['N001'],box=[48,18,82,52],variantes=[]),dict(tipo='ocr_centimetrico',id_roi='R001',ids_objetos=['R001'],box=[50,60,90,260],variantes=[])])
    im=np.full((300,200,3),180,np.uint8);res=process(r,im,Fake(),Path('.'),Path('.'),'completo');check(not res['erros'] and len(res['leituras'])>=2,'pipeline simulado');check(any(c['categoria']==MET for c in res['candidatos']),'metrico direto')
    cs=[]
    for i,t in enumerate(['98','96','94','92','0','88','86','84','02','98','96','94','92']):
        y=65+i*13; cs.append(dict(id_candidato=f'P{i}',texto=t,confianca_maxima=.95,divergencia=False,box_imagem=[70,y,85,y+7],precisao_espacial='POLIGONO_DETECTADO_PADDLE',tipos_rois=['ocr_centimetrico']))
    ss=sequences(r,cs);check(len(ss)>=1 and all(len(set(s['valores']))==len(s['valores']) for s in ss),'sequencias sem duplicatas');check(all(not (2 in s['valores'] and 98 in s['valores']) for s in ss),'nao atravessar reinicio')
    # Regressao 27.4.1: testar a gravacao real de resultados OCR e tipos NumPy.
    probe={'booleano':np.bool_(True),'inteiro':np.int64(7),'real':np.float32(.5),'array':np.array([True,False]),'aninhado':[{'ok':np.bool_(False)}]}
    decoded=json.loads(json_text(probe));check(decoded=={'booleano':True,'inteiro':7,'real':.5,'array':[True,False],'aninhado':[{'ok':False}]},'tipos NumPy JSON')
    try:json_text({'invalido':np.float32(float('nan'))})
    except ValueError:pass
    else:raise AssertionError('NaN deve ser rejeitado')
    res['teste_regressao_numpy']=probe
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp); checkpoint=out/'27_4_checkpoint.jsonl'
        checkpoint.write_text(json_text(res)+'\n',encoding='utf-8')
        check(ler_jsonl(checkpoint)[0]['teste_regressao_numpy']==decoded,'checkpoint JSONL')
        # Injetar booleano NumPy tambem em campo aninhado exportado ao CSV.
        res['candidatos'][0]['alternativas'].append({'teste':np.bool_(True)})
        export(out,[res],{'teste':probe},{'status':'TESTE'})
        check(ler_jsonl(out/'27_4_predicoes.jsonl')[0]['teste_regressao_numpy']==decoded,'predicoes JSONL')
        with (out/'27_4_candidatos.csv').open(encoding='utf-8-sig',newline='') as f:
            row=next(csv.DictReader(f,delimiter=';'));check(json.loads(row['alternativas'])[-1]['teste'] is True,'CSV aninhado')
    print('AUTOTESTES OK: texto, matrizes, agrupamento, API simulada, pipeline DET/REC, sequencias, serializacao NumPy, checkpoint e exportacao.',flush=True)

# 12. Execucao. Auditoria nao simula inferencias nem atribui candidatos.

# 12. Consolidacao fisica e otimizacao global (27.4.2).
# As pontuacoes sao heuristicas experimentais, nao probabilidades calibradas.

def physical_groups(readings):
    precise=[x for x in readings if x['precisao_espacial']!='ROI_INTEIRA']
    direct=[x for x in readings if x['precisao_espacial']=='ROI_INTEIRA']
    groups=group_readings(precise)
    # Uma ROI inteira pode corroborar UM texto localizado, nunca varios.
    for x in direct:
        b=x['box_imagem']; t=x['texto_numerico']; compatible=[]; contained=[]
        for i,g in enumerate(groups):
            a=g[0]['box_imagem']
            if g[0]['precisao_espacial']=='ROI_INTEIRA':continue
            if cov(a,b)>=.80:
                contained.append(i)
                if t and any(y['texto_numerico']==t and y['confianca']>=P['rec_min'] for y in g):compatible.append(i)
        if len(compatible)==1:
            anchor=groups[compatible[0]][0]['box_imagem']
            # Fragmentos sobre o mesmo glifo nao constituem um segundo texto forte.
            others=[i for i in contained if i!=compatible[0]]
            competing=any(any(y['texto_numerico'] and y['confianca']>=P['rec_min'] for y in groups[i]) or cov(groups[i][0]['box_imagem'],anchor)<.30 for i in others)
            if not competing:
                groups[compatible[0]].append(x);continue
        choices=[(iou(b,g[0]['box_imagem']),i) for i,g in enumerate(groups) if g[0]['precisao_espacial']=='ROI_INTEIRA' and eq(b,g[0]['box_imagem'])]
        if choices:groups[max(choices)[1]].append(x)
        else:groups.append([x])
    return groups

# Mantem o ranking e as evidencias originais, mas troca a unidade de agrupamento.
# O agrupamento de ancoras DET continua sem encadeamento transitivo.

def unique_sequences(ss):
    seen={};out=[]
    for x in ss:
        key=tuple(sorted(x['ids_candidatos']))
        if key in seen:
            seen[key]['reguas_alternativas'].append(x['id_regua']);continue
        x['reguas_alternativas']=[x['id_regua']];seen[key]=x;out.append(x)
    return out

def distinct_records(rows,key):
    out={}
    for x in rows:
        k=key(x)
        if k not in out:out[k]=dict(x,evidencias_equivalentes=[])
        out[k]['evidencias_equivalentes'].append(x)
    return list(out.values())

def global_association(r,cs,ss,tt):
    from scipy.optimize import linear_sum_assignment
    rs=rulers(r); ridmap={d['id_objeto']:d for d in rs}; idx={c['id_candidato']:c for c in cs}
    # Caixas que abrangem uma transicao observada nao equivalem a um segmento fisico.
    aggregate=set()
    for t in tt:
        a,b=[idx[i]['box_imagem'] for i in t['ancoras']]
        for d in rs:
            if cov(a,d['box'])>=.8 and cov(b,d['box'])>=.8:aggregate.add(d['id_objeto'])
    # Tambem excluir caixa que engloba dois trechos distintos, sustentados por deteccoes.
    for d in rs:
        children=[z for z in rs if z is not d and cov(z['box'],d['box'])>=.85 and area(z['box'])<.8*area(d['box'])]
        if any(iou(a['box'],b['box'])<.15 for a,b in combinations(children,2)):aggregate.add(d['id_objeto'])
    eligible=[d for d in rs if d['id_objeto'] not in aggregate]
    # Impede credito de escalas sobrepostas quase identicas: nao escolher por acaso.
    ambiguous={d['id_objeto'] for d,e in combinations(eligible,2) if iou(d['box'],e['box'])>=.65}|{e['id_objeto'] for d,e in combinations(eligible,2) if iou(d['box'],e['box'])>=.65}
    eligible=[d for d in eligible if d['id_objeto'] not in ambiguous]
    # Evidencia centimetrica domina se uma leitura coincide com uma ancora da escala.
    scale=[idx[i] for seq in ss for i in seq['ids_candidatos']]
    for c in cs:
        if c['categoria'] not in (MET,HIP):continue
        if any(c['id_candidato']!=z['id_candidato'] and c['texto']==z['texto'] and cov(z['box_imagem'],c['box_imagem'])>=.8 for z in scale):
            c['categoria']=IND;c['alertas'].append('SOBREPOSICAO_COM_ANCORA_CENTIMETRICA')
        value=centimeter_value(c['texto'])
        if value is not None and c['categoria'] in (MET,HIP) and c['precisao_espacial']!='ROI_INTEIRA':
            for seq in ss:
                d=ridmap[seq['id_regua']];u,v,trust=axis(r,d);delta=center(c['box_imagem'])-center(d['box']); step=seq['ajuste_px_por_unidade_exploratorio']; vals=seq['valores']
                if not trust or min(abs(value-z) for z in vals)>12:continue
                pred=seq['intercepto_exploratorio']+step*value
                lateral=float(np.median(seq['posicoes_laterais'])); widths=[max(1,abs(v[0])*(idx[i]['box_imagem'][2]-idx[i]['box_imagem'][0])+abs(v[1])*(idx[i]['box_imagem'][3]-idx[i]['box_imagem'][1])) for i in seq['ids_candidatos']]
                if abs(float(delta@u)-pred)<=max(2,abs(step)*.7) and abs(float(delta@v)-lateral)<=max(2,float(np.median(widths))*.6):
                    c['categoria']=CM;c['id_regua']=seq['id_regua'];c['associacao_status']='EXTENSAO_SEQUENCIA_PROVISORIA';c['alertas'].append('COMPATIVEL_COM_MODELO_DA_ESCALA');c['ids_sequencias'].append(seq['id_sequencia']);break
        if c['categoria']==MET and set(c['tipos_rois'])=={'ocr_hipotese_uniao'}:
            c['categoria']=HIP;c['alertas'].append('UNIAO_NAO_VALIDADA')
    candidates=[c for c in cs if c['categoria']==MET]
    for c in candidates:
        c['id_regua_anterior_global']=c['id_regua'];c['id_regua']=None;c['associacao_status']='PENDENTE_OTIMIZACAO_GLOBAL'
        c['alertas']=[a for a in c['alertas'] if a!='MULTIPLOS_CANDIDATOS_METRICOS_NO_SEGMENTO']
    if not candidates or not eligible:return [],sorted(aggregate),sorted(ambiguous)
    # Hungarian: cada numero fisico e cada segmento recebe no maximo uma atribuicao.
    # Colunas ficticias permitem abstencao; margem global mede alternativas concorrentes.
    n,m=len(candidates),len(eligible); weights=np.full((n,m+n),-100.,float);weights[:,m:]=0.
    for i,c in enumerate(candidates):
        for j,d in enumerate(eligible):
            g=geometry(r,c,d)
            if not g['dentro_limites'] or g['conflito_suporte'] or not g['eixo_confiavel']:continue
            if g['cobertura_regua']>.65 and centimeter_value(c['texto']) is not None:continue
            # A proximidade da extremidade inicial da sequencia e evidencia adicional;
            # nao pressupor orientacao vertical ou convencao absoluta do identificador.
            score=g['score_geometrico']; legacy=[a for a in c.get('associacoes_script26',[]) if a.get('status')=='CANDIDATA_NAO_VALIDADA' and a.get('candidatos') and a['candidatos'][0]['id_regua']==d['id_objeto']]
            score+=.12*bool(legacy)
            weights[i,j]=score-.55
    def solve(w):
        ii,jj=linear_sum_assignment(-w);return float(w[ii,jj].sum()),list(zip(ii,jj))
    total,pairs=solve(weights); credited=[]
    for i,j in pairs:
        if j>=m or weights[i,j]<=0:continue
        alt=weights.copy();alt[i,j]=-100;alternative,_=solve(alt);margin=total-alternative
        c=candidates[i];c['margem_global']=float(margin);c['score_global_experimental']=float(weights[i,j]+.55)
        if margin<P['margem_assoc']:
            c['alertas'].append('ATRIBUICAO_GLOBAL_AMBIGUA');continue
        rid=eligible[j]['id_objeto'];c['id_regua']=rid;c['associacao_status']='ATRIBUICAO_GLOBAL_PROVISORIA';credited.append(rid)
    return sorted(credited),sorted(aggregate),sorted(ambiguous)

def reinterpret(r, readings):
    cs=consolidate(readings); rawseq=sequences(r,cs);classify(r,cs,rawseq)
    hh,tt=contextual(r,cs,rawseq)
    credit,aggregate,ambiguous=global_association(r,cs,rawseq,tt)
    ss=unique_sequences(rawseq); remap={tuple(sorted(x['ids_candidatos'])):x['id_sequencia'] for x in ss}
    smap={x['id_sequencia']:remap[tuple(sorted(x['ids_candidatos']))] for x in rawseq}
    for c in cs:c['ids_sequencias']=sorted({smap.get(x,x) for x in c.get('ids_sequencias',[])})
    for h in hh:h['id_sequencia']=smap.get(h['id_sequencia'],h['id_sequencia'])
    for t in tt:
        for k in ('sequencia_superior','sequencia_inferior'):t[k]=smap.get(t[k],t[k])
    hh=distinct_records(hh,lambda h:(h['id_candidato'],h['hipotese'],tuple(h['ancoras'])))
    tt=distinct_records(tt,lambda t:tuple(t['ancoras']))
    return dict(candidatos=cs,sequencias_centimetricas=ss,hipoteses_contextuais=hh,transicoes=tt,reguas_creditadas=credit,reguas_pendentes=sorted({d['id_objeto'] for d in rulers(r)}-set(credit)),reguas_caixas_agregadas=aggregate,reguas_caixas_sobrepostas_ambiguas=ambiguous)

# Reprocessamento independente de modelos e arquivos de imagem.
def replay():
    ap=argparse.ArgumentParser(description='CotaVis 27.4.2 - reprocessamento global das leituras existentes')
    ap.add_argument('--raiz',type=Path,default=raiz_projeto());ap.add_argument('--entrada',type=Path);ap.add_argument('--anterior',type=Path);ap.add_argument('--saida',type=Path);ap.add_argument('--sem-visualizacoes',action='store_true');ap.add_argument('--imagens',type=Path);a=ap.parse_args()
    start=time.perf_counter();root=a.raiz.resolve();entry=a.entrada or root/'08_resultados'/PASTA26/EXEC26;prev=a.anterior or root/'08_resultados'/'27_4_paddleocr_consolidado_v3'/'execucao_20261125_221850_068748'
    gp=entry/'26_predicoes_preparadas.jsonl'; pp=prev/'27_4_predicoes.jsonl'; cp=prev/'27_4_configuracao.json'; sp=prev/'27_4_resumo.json'
    hashes={str(p):sha(p) for p in (gp,pp,cp,sp)};cfg=ler_json(cp);oldsum=ler_json(sp)
    if sha(gp)!=cfg['sha256_entrada'] or cfg['versao']!='27.4.1_PADDLEOCR_CONSOLIDADO':raise ValueError('Execucoes incompatíveis')
    regs=ler_jsonl(gp); validar_entrada(regs); old=ler_jsonl(pp); om={x['imagem']:x for x in old}
    if len(om)!=len(old) or set(om)!={r['imagem'] for r in regs} or len(old)!=oldsum['imagens_processadas']:raise ValueError('Conjunto de imagens divergente')
    if sum(len(x['leituras']) for x in old)!=oldsum['leituras_brutas']:raise ValueError('Leituras incompletas')
    out=(a.saida or root/'08_resultados'/PASTA27)/datetime.now().strftime('execucao_%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=False)
    records=[];comparison=[]
    for r in regs:
        t=time.perf_counter();o=om[r['imagem']];
        if (o['largura'],o['altura'])!=(r['largura'],r['altura']) or len({x['id_leitura'] for x in o['leituras']})!=len(o['leituras']):raise ValueError('Registro inconsistente: '+r['imagem'])
        res=dict(o);res.update(reinterpret(r,o['leituras']));res['erros_historicos']=o['erros'];res['tentativas_historicas']=o['tentativas'];res['erros']=[];res['tentativas']=[];res['status']='REPROCESSADA_NAO_VALIDADA';res['tempo_segundos']=round(time.perf_counter()-t,3)
        if not a.sem_visualizacoes:
            try:visualize(out,res,ler_imagem(resolver_imagem(r,root,a.imagens)))
            except Exception as e:res['erros'].append(dict(imagem=r['imagem'],etapa='VISUALIZACAO',erro=str(e)))
        with (out/'27_4_checkpoint.jsonl').open('a',encoding='utf-8') as f:f.write(json_text(res)+'\n')
        records.append(res); comparison.append(dict(imagem=r['imagem'],candidatos_antes=len(o['candidatos']),candidatos_depois=len(res['candidatos']),creditos_antes=len(o['reguas_creditadas']),creditos_depois=len(res['reguas_creditadas']),caixas_agregadas=res['reguas_caixas_agregadas'],caixas_ambiguas=res['reguas_caixas_sobrepostas_ambiguas']))
        print(f"[{len(records)}/{len(regs)}] {r['imagem']} creditos={len(res['reguas_creditadas'])}",flush=True)
    cs=[c for r in records for c in r['candidatos']];pres=all(sha(Path(p))==h for p,h in hashes.items());errors=sum(len(r['erros']) for r in records)
    summary=dict(versao=VERSAO,modo='reprocessamento_global',imagens_processadas=len(records),categorias=dict(Counter(c['categoria'] for c in cs)),candidatos=len(cs),leituras_brutas=sum(len(r['leituras']) for r in records),inferencias_det=0,recortes_inferidos_rec=0,reguas_detectadas=sum(len(r['reguas_detectadas']) for r in records),reguas_creditadas=sum(len(r['reguas_creditadas']) for r in records),reguas_pendentes=sum(len(r['reguas_pendentes']) for r in records),caixas_agregadas=sum(len(r['reguas_caixas_agregadas']) for r in records),caixas_ambiguas=sum(len(r['reguas_caixas_sobrepostas_ambiguas']) for r in records),sequencias=sum(len(r['sequencias_centimetricas']) for r in records),transicoes=sum(len(r['transicoes']) for r in records),hipoteses_contextuais=sum(len(r['hipoteses_contextuais']) for r in records),erros_historicos=sum(len(r['erros_historicos']) for r in records),erros=errors,entrada_preservada=pres,acuracia_calculada=False,cotas_calculadas=0,tempo_segundos=round(time.perf_counter()-start,2),status='CONCLUIDO' if pres and not errors else 'CONCLUIDO_COM_ALERTAS')
    export(out,records,dict(versao=VERSAO,modo='reprocessamento_global',hashes_entradas=hashes,configuracao_historica=cfg,parametros=P,algoritmo='Hungarian com abstencao e margem global'),summary)
    csv_out(out/'27_4_erros_historicos.csv',[dict(imagem=r['imagem'],**{k:v for k,v in e.items() if k!='imagem'}) for r in records for e in r['erros_historicos']],['imagem','etapa','roi','erro']);csv_out(out/'27_4_2_comparacao.csv',comparison,list(comparison[0]));print(json_text(summary,indent=2));print('Saida:',out);return 0 if pres and not errors else 2

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--raiz',type=Path,default=raiz_projeto());ap.add_argument('--entrada',type=Path);ap.add_argument('--imagens',type=Path);ap.add_argument('--saida',type=Path);ap.add_argument('--limite',type=int);ap.add_argument('--imagem',action='append',help='Nome exato; pode repetir');ap.add_argument('--modo',choices=['completo','experimental'],default='completo');ap.add_argument('--auditoria',action='store_true');ap.add_argument('--autoteste',action='store_true');ap.add_argument('--teste-modelos',action='store_true');ap.add_argument('--sem-comparacao',action='store_true');ap.add_argument('--threads',type=int,default=4);ap.add_argument('--batch-rec',type=int,default=8);ap.add_argument('--sem-visualizacoes',action='store_true');ap.add_argument('--aceitar-outra-entrada',action='store_true');a=ap.parse_args()
    if a.autoteste:selftest();return 0
    if a.teste_modelos:
        engine=Paddle(a.threads,a.batch_rec);im=np.full((120,340,3),255,np.uint8);cv2.putText(im,'300',(25,90),cv2.FONT_HERSHEY_SIMPLEX,2.7,(0,0,0),5,cv2.LINE_AA)
        boxes=engine.detect(im); rec=engine.recognize([im]);print('Teste DET: caixas=',len(boxes),'REC:',rec,flush=True)
        if not boxes or not rec or not rec[0][0].strip():raise RuntimeError('Teste sintetico sem leitura util; investigar antes do piloto')
        print('API DET e REC executada; teste sintetico nao equivale a acuracia no CotaVis.');return 0
    if a.limite is not None and a.limite<1 or a.threads<1 or a.batch_rec<1:ap.error('Limite/threads/batch devem ser positivos')
    start=time.perf_counter();raiz=a.raiz.resolve();entrada=(a.entrada or raiz/'08_resultados'/PASTA26/EXEC26).resolve();path=entrada/'26_predicoes_preparadas.jsonl';cfgpath=entrada/'26_configuracao.json';sumpath=entrada/'26_resumo.json'
    cfg=ler_json(cfgpath);rsum=ler_json(sumpath);digest=sha(path)
    if cfg.get('versao')!='26.2_HIBRIDA_REVISADA' or rsum.get('versao')!='26.2_HIBRIDA_REVISADA':raise ValueError('Entrada deve ser Script 26.2 revisado')
    if digest!=HASH26 and not a.aceitar_outra_entrada:raise ValueError('SHA-256 diferente da execucao de referencia. Verifique a entrada ou use --aceitar-outra-entrada deliberadamente.')
    regs=ler_jsonl(path);counts=validar_entrada(regs)
    if not regs or len(regs)!=rsum['imagens_processadas']:raise ValueError('Contagem de imagens inconsistente')
    if a.imagem:
        missing=set(a.imagem)-{r['imagem'] for r in regs}
        if missing:raise ValueError(f'Imagens inexistentes na entrada: {missing}')
        regs=[r for r in regs if r['imagem'] in a.imagem]
    if a.limite:regs=regs[:a.limite]
    out=(a.saida or raiz/'08_resultados'/PASTA27)/datetime.now().strftime('execucao_%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=False)
    input_hashes={str(p):sha(p) for p in (path,cfgpath,sumpath)}
    config=dict(versao=VERSAO,entrada=str(entrada),sha256_entrada=digest,hashes_entradas=input_hashes,split=cfg.get('split'),modo='auditoria' if a.auditoria else a.modo,modelos={'det':MODELO_DET,'rec':MODELO_REC},parametros=P,ambiente={'python':sys.version,'opencv':cv2.__version__,'numpy':np.__version__},auditoria_entrada=counts,imagens_selecionadas=[r['imagem'] for r in regs],limiares_experimentais=True,validacao=False,treinamento_realizado=False,dependencia_easyocr=False,retificacao_perspectiva_regua=False)
    gravar_json(out/'27_4_configuracao.json',config)
    records=[];engine=None
    if not a.auditoria:
        try:engine=Paddle(a.threads,a.batch_rec);config['ambiente'].update(engine.env)
        except Exception as e:
            gravar_json(out/'27_4_resumo.json',dict(versao=VERSAO,status='ERRO_INICIALIZACAO_MODELOS',erro=str(e)));raise
    for i,r in enumerate(regs,1):
        t=time.perf_counter()
        if a.auditoria:
            p=plan(r);res=dict(imagem=r['imagem'],status='AUDITADA_SEM_OCR',rois_planejadas={k:len(v) for k,v in p.items()},candidatos=[],reguas_detectadas=[d['id_objeto'] for d in rulers(r)],reguas_creditadas=[],reguas_pendentes=[],erros=[])
        else:
            try:
                im=ler_imagem(resolver_imagem(r,raiz,a.imagens));
                if im.shape[:2]!=(r['altura'],r['largura']):raise ValueError('Dimensoes da fotografia diferentes da entrada do Script 26')
                res=process(r,im,engine,raiz,entrada,a.modo)
                if not a.sem_visualizacoes:
                    try:visualize(out,res,im)
                    except Exception as e:res['erros'].append(dict(imagem=r['imagem'],etapa='VISUALIZACAO',erro=str(e)));res['status']='PARCIAL_COM_ERROS'
            except Exception as e:res=dict(imagem=r['imagem'],status='FALHA_TOTAL',reguas_detectadas=[d['id_objeto'] for d in rulers(r)],reguas_creditadas=[],reguas_pendentes=[d['id_objeto'] for d in rulers(r)],candidatos=[],erros=[dict(imagem=r['imagem'],etapa='IMAGEM',erro=str(e))])
        res['tempo_segundos']=round(time.perf_counter()-t,3);records.append(res);ct=Counter(c['categoria'] for c in res['candidatos'])
        # Checkpoint JSONL: interromper nao perde imagens ja processadas.
        with (out/'27_4_checkpoint.jsonl').open('a',encoding='utf-8') as f:f.write(json_text(res)+'\n')
        print(f"[{i}/{len(regs)}] {r['imagem']}: {res['status']} metricos={ct[MET]} recuperados={ct[HIP]} cm={ct[CM]} erros={len(res['erros'])} tempo={res['tempo_segundos']:.2f}s",flush=True)
    cs=[c for r in records for c in r.get('candidatos',[])];at=[x for r in records for x in r.get('tentativas',[])];err=sum(len(r['erros']) for r in records);preserved=all(sha(Path(p))==h for p,h in input_hashes.items())
    summary=dict(versao=VERSAO,modo=config['modo'],imagens_selecionadas=len(regs),imagens_processadas=sum(r['status']!='FALHA_TOTAL' for r in records),falhas_totais=sum(r['status']=='FALHA_TOTAL' for r in records),categorias=dict(Counter(c['categoria'] for c in cs)),candidatos=len(cs),leituras_brutas=sum(len(r.get('leituras',[])) for r in records),inferencias_det=sum(x.get('inferencias',0) for x in at if x['etapa']=='DET'),recortes_inferidos_rec=sum(x.get('inferencias',0) for x in at if x['etapa']=='REC_BATCH'),reguas_detectadas=sum(len(r.get('reguas_detectadas',[])) for r in records),reguas_creditadas=None if a.auditoria else sum(len(r.get('reguas_creditadas',[])) for r in records),reguas_pendentes=None if a.auditoria else sum(len(r.get('reguas_pendentes',[])) for r in records),sequencias=sum(len(r.get('sequencias_centimetricas',[])) for r in records),hipoteses_contextuais=sum(len(r.get('hipoteses_contextuais',[])) for r in records),transicoes=sum(len(r.get('transicoes',[])) for r in records),erros=err,entrada_preservada=preserved,treinamento_realizado=False,inferencias_yolo=0,inferencias_easyocr=0,cotas_calculadas=0,acuracia_calculada=False,tempo_segundos=round(time.perf_counter()-start,2),status='CONCLUIDO' if not err and preserved else 'CONCLUIDO_COM_ALERTAS',pasta_saida=str(out))
    if not a.auditoria and not a.sem_comparacao:comparar_baselines(out,records,raiz,config)
    export(out,records,config,summary);print(json_text(summary,indent=2));print('Saida:',out);return 0 if not err and preserved else 2

if __name__=='__main__':
    if '--reprocessar' in sys.argv:
        sys.argv.remove('--reprocessar');sys.exit(replay())
    sys.exit(main())
