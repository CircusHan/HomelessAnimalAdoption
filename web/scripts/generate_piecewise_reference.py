#!/usr/bin/env python3
"""Create fictional inference cases using only a public neural model JSON.

Requires PyTorch. Reads no episode tables, private checkpoints, photos or text.
Example: .venv-research/bin/python web/scripts/generate_piecewise_reference.py
  --model web/data/model.json --output web/tests/piecewise-reference.json
"""
import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
import torch
import torch.nn.functional as F


def fictional_inputs():
    """Literal software-test cases, with no record sampling or derived rows."""
    columns=['animal_type','breed','color','sex','neuter','sido','age_years',
             'weight_kg','under_60d','care_name','intake_time']
    rows=[
        ['개','믹스견','흰색','M','U','경기도',0,.5,True,'가상 보호센터','2027-01-15'],
        ['고양이','코리안숏헤어','검정','F','Y','서울특별시',1,2.5,False,'가상 동물병원','2027-02-15'],
        ['개','푸들','갈색','F','N','부산광역시',2,5,False,'가상 보호센터','2027-03-15'],
        ['고양이','가상품종A','삼색','M','U','가상지역A',5,4,False,'가상 보호센터','2027-04-15'],
        ['개','치와와','가상색A','U','Y','경상북도',10,3,False,'가상 동물병원','2027-05-15'],
        ['고양이','페르시안','흰색','F','N','대구광역시',15,6,False,'가상 보호센터','2027-06-15'],
        ['개','가상품종B','검정','M','U','강원특별자치도',30,25,False,'가상 보호센터','2027-07-15'],
        ['고양이','코리안숏헤어','갈색','U','Y','전북특별자치도',40,8,False,'가상 동물병원','2027-08-15'],
        ['개','믹스견',None,'F',None,'충청남도',None,12,None,'가상 보호센터','2027-09-15'],
        ['고양이',None,'흰색',None,'U','충청북도',3,None,False,None,'2027-10-15'],
        ['가상동물A','가상품종C','가상색B','X','X','가상지역B',4,50,False,'가상 보호센터','2027-11-15'],
        [None,None,None,None,None,None,None,None,None,None,'2027-12-15'],
        ['개','푸들','흰색','M','N','제주특별자치도',-1,.01,False,'가상 동물병원','2028-01-15'],
        ['고양이','코리안숏헤어','검정','F','Y','대전광역시',41,81,False,'가상 보호센터','2028-03-15'],
        ['개','가상품종D','갈색','M','U','울산광역시',6,80,False,'가상 보호센터','2028-05-15'],
        ['고양이','가상품종E','삼색','F','N','세종특별자치시',.25,.1,True,'가상 동물병원','2028-07-15'],
        ['개','믹스견','검정','U','Y','인천광역시',8,35,False,'가상 보호센터','2028-09-15'],
        ['고양이','가상품종F','흰색','M','U','가상지역C',.5,1.5,True,'가상 보호센터','2028-11-15'],
        ['개','','','',None,'경기도',0,0,True,'가상 동물병원','2028-02-15'],
        ['고양이','코리안숏헤어','갈색','F','Y','서울특별시',7,7.5,False,'가상 보호센터','2028-12-15'],
    ]
    return [dict(animal_id=f'manual-fiction-{i+1:02d}',**dict(zip(columns,row))) for i,row in enumerate(rows)]


def number(value):
    if value is None: return None
    try:
        result=float(value)
        return result if math.isfinite(result) else None
    except (ValueError,TypeError):
        return None


def transform(inputs,model):
    state=model['feature_state']; rows=[]
    if any(len(state[key])!=6 for key in ['median','mean','scale']):
        raise ValueError('Expected six numeric feature statistics')
    for case in inputs:
        age,weight=number(case.get('age_years')),number(case.get('weight_kg'))
        if age is not None and (age<0 or age>40): age=None
        if weight is not None and (weight<.05 or weight>80): weight=None
        month=datetime.fromisoformat(case['intake_time']).month
        numeric=[age,math.log1p(weight) if weight is not None else None,
            number(case.get('under_60d')),math.sin(2*math.pi*month/12),math.cos(2*math.pi*month/12),
            float('병원' in (case.get('care_name') or ''))]
        row=[((state['median'][j] if value is None else value)-state['mean'][j])/state['scale'][j]
             for j,value in enumerate(numeric)]
        row += [float(value is None) for value in numeric]
        for field,values in state['categories'].items():
            raw='' if case.get(field) is None else str(case[field])
            row += [float(raw==value) for value in values]
            row += [float(raw==''),float(raw!='' and raw not in values)]
        if len(row)!=len(state['names']): raise ValueError('Feature names and tensor width disagree')
        rows.append(row+[0.]*model['zero_padding'])
    result=torch.tensor(rows,dtype=torch.float32)
    if not torch.isfinite(result).all(): raise ValueError('Nonfinite public model features')
    return result


def joint_probabilities(rates,horizons,edges):
    rates=rates.to(torch.float64); result=[]
    if not torch.isfinite(rates).all() or torch.any(rates<=0): raise ValueError('Invalid hazard rates')
    for horizon in horizons:
        survival=torch.ones(len(rates),dtype=torch.float64)
        cif=torch.zeros((len(rates),6),dtype=torch.float64)
        for j,(left,right) in enumerate(zip(edges,edges[1:])):
            width=max(0.,min(horizon-left,right-left))
            total=rates[:,j].sum(-1)
            mass=survival*(-torch.expm1(-total*width))
            cif += mass[:,None]*rates[:,j]/total[:,None]
            survival *= torch.exp(-total*width)
        result.append(torch.column_stack([survival,cif]))
    return torch.stack(result,dim=1)


def infer(inputs,model):
    if model.get('kind')!='piecewise_risk_net_v1' or model.get('schema_version')!=1:
        raise ValueError('Unsupported public model contract')
    edges,horizons=model['edges'],model['horizons']
    if edges[0]!=0 or any(a>=b for a,b in zip(edges,edges[1:])): raise ValueError('Invalid model intervals')
    if horizons!=sorted(horizons) or any(h<0 or h>edges[-1] for h in horizons): raise ValueError('Invalid model horizons')
    x=transform(inputs,model); members=[]
    with torch.inference_mode():
        for member in model['members']:
            z=x
            if [layer['activation'] for layer in member['layers']]!=['silu','silu','softplus']:
                raise ValueError('Unsupported neural layer contract')
            for layer in member['layers']:
                weight=torch.tensor(layer['weight'],dtype=torch.float32)
                bias=torch.tensor(layer['bias'],dtype=torch.float32)
                z=F.linear(z,weight,bias)
                z=F.silu(z) if layer['activation']=='silu' else F.softplus(z)+model['probability_floor']
            rates=z.reshape(len(inputs),len(edges)-1,6).to(torch.float64)
            rates *= torch.tensor(member['calibration_factors'],dtype=torch.float64)
            members.append(joint_probabilities(rates,horizons,edges))
    if not members: raise ValueError('Model has no ensemble members')
    probabilities=torch.stack(members).mean(0)
    if (not torch.isfinite(probabilities).all() or torch.any(probabilities<0)
            or not torch.allclose(probabilities.sum(-1),torch.ones(probabilities.shape[:2],dtype=torch.float64),atol=1e-8,rtol=0)
            or torch.any(torch.diff(probabilities[:,:,1:],dim=1)<-1e-8)
            or torch.any(torch.diff(probabilities[:,:,0],dim=1)>1e-8)):
        raise ValueError('Invalid joint probability distribution')
    return probabilities.tolist()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True,type=Path); parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(); torch.set_num_threads(2)
    model_bytes=args.model.read_bytes(); model=json.loads(model_bytes)
    inputs=fictional_inputs(); probabilities=infer(inputs,model)
    result=dict(inputs=inputs,horizons=model['horizons'],probabilities=probabilities,
        privacy='Fully synthetic, manually authored input cases. No animal records, identifiers, shelter identities, narrative or photos were sampled or copied.',
        provenance=dict(input_origin='manual_fictional_cases',source_records_used=0,fully_synthetic_inputs=True,
            model_sha256=hashlib.sha256(model_bytes).hexdigest(),model_version=model['model_version'],
            generator='web/scripts/generate_piecewise_reference.py',torch_version=torch.__version__,
            inference='Public JSON weights; Torch float32 F.linear/SiLU/softplus; float64 competing-risk integration; mean joint probabilities.',
            scope='Software inference verification only; no real animals or measured outcomes.'))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(rows=len(inputs),shape=[len(inputs),len(model['horizons']),7],
        fully_synthetic_inputs=True,model_sha256=result['provenance']['model_sha256'],output=str(args.output))))


if __name__=='__main__': main()
