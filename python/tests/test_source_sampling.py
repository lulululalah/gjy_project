from pathlib import Path
import json
import shutil
import sys
import unittest
import uuid
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'python'))
from recognition.local import BalancedLocalBatchSampler
from recognition.predict import sha256
from recognition.train_scratch import run,legacy_training_names


class SourceSamplingTests(unittest.TestCase):
    def test_replacement_is_nonlegacy_and_unknown_or_missing_origins_are_rejected(self):
        manifest={'models':[{'model_name':n,'origin':o} for n,o in
                            [('old.step','legacy25'),('added.step','added75'),('replacement.step','replacement')]]}
        self.assertEqual(legacy_training_names(manifest,['old.step','added.step','replacement.step']),['old.step'])
        self.assertEqual(legacy_training_names(manifest,['old.step','added.step']),['old.step'])
        self.assertEqual(legacy_training_names(manifest,['old.step','replacement.step']),['old.step'])
        for names in [['old.step'],['added.step'],['old.step','missing.step']]:
            with self.assertRaisesRegex(ValueError,'known origins'):legacy_training_names(manifest,names)
        manifest['models'][-1]['origin']='unclassified'
        with self.assertRaisesRegex(ValueError,'known origins'):
            legacy_training_names(manifest,['old.step','replacement.step'])

    def graphs(self,count=100):
        return [Data(y=torch.tensor([i%3]),target_mask=torch.ones(1,dtype=torch.bool)) for i in range(count)]

    def test_uniform_weights_preserve_original_seeded_batch_order(self):
        graphs=self.graphs()
        def batches(weights):return list(BalancedLocalBatchSampler(graphs,11,torch.Generator().manual_seed(123),weights))
        self.assertEqual(batches(None),batches([1.]*100))
        self.assertEqual(batches(None),batches([3.]*100))
        self.assertEqual(sorted(sum(batches(None),[])),list(range(100)))

    def test_weighted_frequency_and_update_budget_are_preserved(self):
        sampler=BalancedLocalBatchSampler(self.graphs(),11,torch.Generator().manual_seed(123),[9.]*10+[1.]*90)
        selected=[]
        for _ in range(100):
            batches=list(sampler);indices=sum(batches,[])
            self.assertEqual(len(batches),10);self.assertEqual(len(indices),100)
            self.assertEqual(indices,sampler.last_epoch_indices);selected.extend(indices)
        fraction=sum(i<10 for i in selected)/len(selected)
        self.assertAlmostEqual(fraction,.5,delta=.025)
        self.assertLess(len(set(selected[:100])),100)

    def test_weighted_sampling_is_seed_reproducible_and_rejects_bad_weights(self):
        graphs=self.graphs(6);weights=[3.,3.,1.,1.,1.,1.]
        a=list(BalancedLocalBatchSampler(graphs,3,torch.Generator().manual_seed(8),weights))
        b=list(BalancedLocalBatchSampler(graphs,3,torch.Generator().manual_seed(8),weights))
        self.assertEqual(a,b)
        for bad in [[1.]*5,[0.]*6,[-1.]*6,[float('nan')]*6,[float('inf')]*6]:
            with self.assertRaisesRegex(ValueError,'positive finite'):BalancedLocalBatchSampler(graphs,3,torch.Generator(),bad)

    def test_cli_routes_weight_and_validation_only_to_fixed_local_training(self):
        from recognition.train import main
        with patch('sys.argv',['train','--from-scratch','--local','--legacy-sampling-weight','3.38','--validation-only']), \
             patch('recognition.train_scratch.run') as invoke:
            main()
        self.assertEqual(invoke.call_args.kwargs['legacy_sampling_weight'],3.38)
        self.assertTrue(invoke.call_args.kwargs['validation_only'])

    def test_source_weight_requires_local_training(self):
        with self.assertRaisesRegex(ValueError,'requires local'):run(ROOT/'work/unused_weight_test',legacy_sampling_weight=3.)

    def test_validation_only_never_builds_or_evaluates_test_graphs(self):
        folder=ROOT/'work/source_sampling_tests'/uuid.uuid4().hex
        source,official,output=folder/'data',folder/'official',folder/'output'
        source.mkdir(parents=True);official.mkdir()
        try:
            (official/'manifest.json').write_text('{"input_sha256":{}}',encoding='utf-8')
            frames={role:pd.DataFrame(dict(graph_id=[i]*3,model_name=[role+'.step']*3,id=[1,2,3],label=[0,1,2]))
                    for i,role in enumerate(['train','validation','test'])}
            manifest=dict(train_csv='train.csv',validation_csv='validation.csv',test_csv='test.csv',input_sha256={})
            for role,frame in frames.items():
                frame.to_csv(source/f'{role}.csv',index=False);manifest['input_sha256'][f'{role}.csv']=sha256(source/f'{role}.csv')
            (source/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            normalization=dict(mean=np.zeros(1),std=np.ones(1),edge_mean=np.zeros(6),edge_std=np.ones(6),feature_cols=np.asarray(['a']),edge_attr_cols=np.arange(6))
            def fake_training(graphs,norm,destination,device,config):
                (destination/'model.pth').write_bytes(b'candidate');(destination/'stats.npz').write_bytes(b'stats')
                return dict(optimization_seconds=0.)
            with patch('recognition.train_scratch.ACTIVE',official),patch('torch.cuda.is_available',return_value=False), \
                 patch('recognition.train_scratch.load_bundle',return_value=(manifest,frames['train'],frames['test'])), \
                 patch('recognition.train_scratch.fit_surface_area_scale',return_value=1.), \
                 patch('recognition.train_scratch.fit_normalization',return_value=normalization), \
                 patch('recognition.train_scratch.infer_feature_columns',return_value=['a']), \
                 patch('recognition.train_scratch.build_graphs',return_value=['graph']) as build, \
                 patch('recognition.train_scratch.train_random_model',side_effect=fake_training), \
                 patch('recognition.train_scratch.evaluate') as evaluate:
                run(output,data_bundle=source,validation_only=True)
            self.assertEqual([c.args[0].model_name.iloc[0] for c in build.call_args_list],['train.step','validation.step'])
            evaluate.assert_called_once();self.assertEqual(evaluate.call_args.kwargs['evaluation_name'],'validation')
            self.assertFalse(json.loads((output/'complete.json').read_text())['test_evaluation_performed'])
        finally:
            self.assertTrue(folder.resolve().is_relative_to((ROOT/'work').resolve()));shutil.rmtree(folder)


if __name__=='__main__':unittest.main()
