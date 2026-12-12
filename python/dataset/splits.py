"""Deterministic whole-aircraft partitions stratified by the original source batch."""
from collections import defaultdict
from copy import deepcopy
import random

import re


def family(name):
    value=name.casefold()
    for pattern,key in [(r'737','boeing737'),(r'(?:777|b777)','boeing777'),(r'\bf[ -]?16','f16'),
                        (r'dornier.*228','dornier228'),(r'\brv[ -]?7\b','rv7')]:
        if re.search(pattern,value):return key
    return None


def merge_validation_into_training(models):
    """Merge whole validation aircraft without changing the held-out test set."""
    result=deepcopy(models)
    if len(result)!=100 or len({r['dataset_id'] for r in result})!=100:
        raise ValueError('Expected 100 unique aircraft')
    for row in result:
        if row['split'] not in {'train','validation','test'}:
            raise ValueError('Unknown partition')
        if row['split']=='validation':row['split']='train'
    if sum(r['split']=='train' for r in result)!=75 or sum(r['split']=='test' for r in result)!=25:
        raise ValueError('Expected 75 training and 25 test aircraft after merging')
    groups=defaultdict(set)
    for row in result:
        keys=[(key,row[key]) for key in ['group_id','source_sha256','step_sha256','geometry_fingerprint'] if row.get(key)]
        if family(row['name']):keys.append(('family',family(row['name'])))
        for key in keys:groups[key].add(row['split'])
    if any(len(roles)>1 for roles in groups.values()):
        raise ValueError('Cross-partition leakage after merging validation')
    return result


def stratified_split(models, seed=123):
    models=deepcopy(models)
    if len(models)!=100 or len({r['dataset_id'] for r in models})!=100:
        raise ValueError('Expected 100 unique aircraft')
    if sum(r['origin']=='legacy25' for r in models)!=24:
        raise ValueError('Expected 24 retained original aircraft')
    parent={r['dataset_id']:r['dataset_id'] for r in models}
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]];a=parent[a]
        return a
    seen={}
    for r in models:
        keys=[(key,r[key]) for key in ['source_sha256','step_sha256','geometry_fingerprint','group_id'] if r.get(key)]
        if family(r['name']):keys.append(('family',family(r['name'])))
        for key in keys:
            if key in seen:parent[find(r['dataset_id'])]=find(seen[key])
            else:seen[key]=r['dataset_id']
    grouped=defaultdict(list)
    for r in models:grouped[find(r['dataset_id'])].append(r)
    groups=sorted(grouped.values(),key=lambda g:min(r['dataset_id'] for r in g))
    random.Random(seed).shuffle(groups)
    targets={'validation':(15,4),'test':(25,6),'train':(60,14)}
    for role in ['validation','test']:
        target=targets[role];choices={(0,0):[]}
        for index,group in enumerate(groups):
            size=len(group);legacy=sum(r['origin']=='legacy25' for r in group)
            for (total,old),selected in list(choices.items()):
                key=(total+size,old+legacy)
                if key[0]<=target[0] and key[1]<=target[1] and key not in choices:
                    choices[key]=selected+[index]
        if target not in choices:raise ValueError(f'Cannot fit intact source groups into {role}')
        chosen=set(choices[target]);remaining=[]
        for i,group in enumerate(groups):
            if i in chosen:
                for r in group:r['split']=role
            else:remaining.append(group)
        groups=remaining
    for group in groups:
        for r in group:r['split']='train'
    for group in grouped.values():
        for r in group:r['group_id']='airframe_'+min(x['dataset_id'] for x in group)
    for role,(total,old) in targets.items():
        actual=[r for r in models if r['split']==role]
        if len(actual)!=total or sum(r['origin']=='legacy25' for r in actual)!=old:
            raise ValueError(f'Incorrect source balance in {role}')
    for key in ['group_id','source_sha256','step_sha256','geometry_fingerprint']:
        roles=defaultdict(set)
        for r in models:
            if r.get(key):roles[r[key]].add(r['split'])
        if any(len(v)>1 for v in roles.values()):raise ValueError(f'Cross-partition leakage by {key}')
    return models
