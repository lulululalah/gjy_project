from pathlib import Path
import json
import shutil
import sys
import unittest
import uuid
from unittest.mock import patch

import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'python'))
from recognition.predict import load_bundle,sha256


class AircraftPartitionTests(unittest.TestCase):
    def test_two_partition_bundle_checks_inventory_and_group_isolation(self):
        folder=ROOT/'work/dataset_unit_tests'/uuid.uuid4().hex;folder.mkdir(parents=True)
        try:
            manifest=dict(train_csv='train.csv',test_csv='test.csv',train_faces=3,test_faces=3,input_sha256={},models=[])
            for i,role in enumerate(['train','test']):
                frame=pd.DataFrame(dict(graph_id=[i]*3,model_name=[role+'.step']*3,id=[1,2,3],label=[0,1,2]))
                frame.to_csv(folder/f'{role}.csv',index=False);manifest['input_sha256'][f'{role}.csv']=sha256(folder/f'{role}.csv')
                manifest['models'].append(dict(model_name=role+'.step',split=role,group_id=role))
            (folder/'test.step').write_bytes(b'geometry')
            manifest['geometry']={'test.step':dict(path='test.step',sha256=sha256(folder/'test.step'))}
            (folder/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            self.assertEqual(len(load_bundle(folder)[1]),3)
            manifest['models'][1]['group_id']='train';(folder/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'group crosses'):load_bundle(folder)
            manifest['models'][1]['group_id']='test';manifest['models'].pop()
            (folder/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'inventory differs'):load_bundle(folder)
        finally:
            self.assertTrue(folder.resolve().is_relative_to(ROOT/'work'));shutil.rmtree(folder)




    def test_validation_overlap_and_group_leakage_are_rejected(self):
        folder=ROOT/'work/dataset_unit_tests'/uuid.uuid4().hex;folder.mkdir(parents=True)
        try:
            manifest=dict(train_csv='train.csv',validation_csv='validation.csv',test_csv='test.csv',
                          train_faces=3,validation_faces=3,test_faces=3,input_sha256={},models=[])
            for i,role in enumerate(['train','validation','test']):
                frame=pd.DataFrame(dict(graph_id=[i]*3,model_name=[role+'.step']*3,id=[1,2,3],label=[0,1,2]))
                frame.to_csv(folder/f'{role}.csv',index=False)
                manifest['input_sha256'][f'{role}.csv']=sha256(folder/f'{role}.csv')
                manifest['models'].append(dict(model_name=role+'.step',split=role,group_id=role))
            (folder/'test.step').write_bytes(b'geometry')
            manifest['geometry']={'test.step':dict(path='test.step',sha256=sha256(folder/'test.step'))}
            (folder/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            self.assertEqual(len(load_bundle(folder)[1]),3)
            manifest['models'][1]['group_id']='train'
            (folder/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'group crosses'):load_bundle(folder)
            pd.read_csv(folder/'validation.csv').assign(model_name='train.step').to_csv(folder/'validation.csv',index=False)
            manifest['input_sha256']['validation.csv']=sha256(folder/'validation.csv')
            (folder/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'overlap'):load_bundle(folder)
        finally:
            self.assertTrue(folder.resolve().is_relative_to(ROOT/'work'));shutil.rmtree(folder)

    def test_long_training_monitors_validation_and_keeps_test_for_final_evaluation(self):
        from recognition.train_long import run_locked
        folder=ROOT/'work/dataset_unit_tests'/uuid.uuid4().hex
        source,official,output=folder/'data',folder/'official',folder/'output'
        for p in [source,official,output]:p.mkdir(parents=True)
        try:
            manifest=dict(train_csv='train.csv',validation_csv='validation.csv',test_csv='test.csv',input_sha256={})
            frames=[]
            for role in ['train','validation','test']:
                frame=pd.DataFrame(dict(model_name=[role+'.step']*3,id=[1,2,3],label=[0,1,2]));frames.append(frame)
                frame.to_csv(source/f'{role}.csv',index=False);manifest['input_sha256'][f'{role}.csv']=sha256(source/f'{role}.csv')
            (source/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            (official/'manifest.json').write_text('{"input_sha256":{}}',encoding='utf-8')
            norm=dict(mean=np.zeros(1),std=np.ones(1),edge_mean=np.zeros(1),edge_std=np.ones(1),
                      feature_cols=np.array(['a']),edge_attr_cols=np.array(['edge']))
            with patch('recognition.train_long.ACTIVE',official),patch('torch.cuda.is_available',return_value=False), \
                 patch('recognition.predict.load_bundle',return_value=(manifest,frames[0],frames[2])), \
                 patch('recognition.train_long.fit_surface_area_scale',return_value=1.), \
                 patch('recognition.train_long.fit_normalization',return_value=norm), \
                 patch('recognition.train_long.build_graphs',side_effect=[['train'],['test'],['validation']]), \
                 patch('recognition.train_long.train_for_budget',return_value={}) as optimize, \
                 patch('recognition.train_long.evaluate') as evaluate:
                run_locked(output,.001,False,None,data_bundle=source)
            self.assertEqual(optimize.call_args.args[1],['validation'])
            self.assertEqual([c.args[4].model_name.iloc[0] for c in evaluate.call_args_list],['validation.step','test.step'])
            self.assertEqual(evaluate.call_args_list[0].kwargs['evaluation_name'],'validation')
        finally:
            self.assertTrue(folder.resolve().is_relative_to(ROOT/'work'));shutil.rmtree(folder)


if __name__=='__main__':unittest.main()
