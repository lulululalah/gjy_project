from pathlib import Path
import json
import shutil
import sys
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'python'))
from dataset.swap import swap_aircraft
from recognition.predict import sha256,validate_datasets
from recognition.graph import EDGE_ATTR_COLS,infer_feature_columns
from recognition.train_scratch import run
import test_window_features as fixtures


class TrainingDatasetScopeTests(unittest.TestCase):
    def frames(self):
        def make(names):
            return pd.DataFrame([dict(model_name=name,graph_id=i,id=j+1,label=j,
                area=.1*(i+1)) for i,name in enumerate(names) for j in range(3)])
        return make(['train_a.step','train_b.step','train_c.step']),make(['incoming.step','other_test.step'])

    def test_swap_preserves_all_faces_attributes_labels_and_partition_sizes(self):
        train,test=self.frames();a,b,out=swap_aircraft(train,test,'incoming.step')
        self.assertEqual(a.model_name.nunique(),train.model_name.nunique())
        self.assertEqual(b.model_name.nunique(),test.model_name.nunique())
        self.assertIn('incoming.step',set(a.model_name));self.assertNotIn('incoming.step',set(b.model_name))
        self.assertIn(out,set(b.model_name));self.assertNotIn(out,set(a.model_name))
        original=pd.concat([train,test]).drop(columns='graph_id').set_index(['model_name','id']).sort_index()
        swapped=pd.concat([a,b]).drop(columns='graph_id').set_index(['model_name','id']).sort_index()
        pd.testing.assert_frame_equal(original,swapped)
        validate_datasets(a,b)

    def test_outgoing_choice_does_not_depend_on_row_order_or_labels(self):
        train,test=self.frames();_,_,expected=swap_aircraft(train,test,'incoming.step')
        shuffled=train.sample(frac=1,random_state=9).copy();shuffled['label']=(shuffled.label+1)%3
        _,_,actual=swap_aircraft(shuffled,test,'incoming.step')
        self.assertEqual(actual,expected)

    def test_incoming_must_be_an_original_test_aircraft(self):
        train,test=self.frames()
        for name in ['missing.step','train_a.step']:
            with self.assertRaisesRegex(ValueError,'original test'):
                swap_aircraft(train,test,name)

    def test_graph_ids_are_reassigned_without_model_collisions(self):
        train,test=self.frames();a,b,_=swap_aircraft(train,test,'incoming.step')
        for frame in [a,b]:
            self.assertTrue(frame.groupby('graph_id').model_name.nunique().eq(1).all())
            self.assertEqual(sorted(frame.graph_id.unique()),list(range(frame.model_name.nunique())))

    def test_explicit_outgoing_is_honored_for_any_seed(self):
        train,test=self.frames()
        for seed in [1,123]:
            a,b,out=swap_aircraft(train,test,'incoming.step',seed=seed,outgoing='train_b.step')
            self.assertEqual(out,'train_b.step')
            self.assertNotIn(out,set(a.model_name));self.assertIn(out,set(b.model_name))
        for invalid in ['incoming.step','other_test.step','missing.step']:
            with self.assertRaisesRegex(ValueError,'original training'):
                swap_aircraft(train,test,'incoming.step',outgoing=invalid)

    def test_cli_routes_separate_dataset_to_random_training(self):
        from recognition.train import main
        with patch('sys.argv',['train','--from-scratch','--local','--data-bundle','dataset','--output-dir','unused']), \
             patch('recognition.train_scratch.run') as train:
            main()
        self.assertEqual(train.call_args.kwargs['data_bundle'],Path('dataset'))
        self.assertTrue(train.call_args.kwargs['local'])

    def test_output_cannot_overwrite_dataset(self):
        source=ROOT/'work/dataset_guard'
        with self.assertRaisesRegex(ValueError,'separate'):
            run(source/'output',data_bundle=source)

    def test_scratch_routes_evaluation_to_new_split_and_preserves_official_weights(self):
        self.check_scratch_dataset_route(True)

    def test_scratch_without_any_previous_official_model(self):
        self.check_scratch_dataset_route(False)

    def check_scratch_dataset_route(self,official_exists):
        folder=ROOT/'work/dataset_scope_tests'/uuid.uuid4().hex
        official,source,output=folder/'official',folder/'dataset',folder/'output'
        source.mkdir(parents=True)
        try:
            if official_exists:
                official.mkdir()
                (official/'model.pth').write_bytes(b'original formal weights')
                original_hash=sha256(official/'model.pth')
                (official/'manifest.json').write_text(json.dumps(dict(input_sha256={'model.pth':original_hash})),encoding='utf-8')
            train=fixtures.aircraft();train['model_name']='new_train.step'
            test=fixtures.aircraft();test['model_name']='new_test.step'
            train.to_csv(source/'train.csv',index=False);test.to_csv(source/'test.csv',index=False)
            manifest=dict(train_csv='train.csv',test_csv='test.csv',input_sha256={name:sha256(source/name) for name in ['train.csv','test.csv']})
            (source/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            cols=infer_feature_columns(train)
            norm=dict(feature_cols=np.asarray(cols),edge_attr_cols=np.asarray(EDGE_ATTR_COLS),
                mean=np.zeros(len(cols)),std=np.ones(len(cols)),edge_mean=np.zeros(6),edge_std=np.ones(6))
            def train_random(graphs,normalization,destination,device,config):
                (destination/'model.pth').write_bytes(b'fresh trained weights')
                (destination/'stats.npz').write_bytes(b'fresh stats')
                return dict(optimization_seconds=0.)
            with patch('recognition.train_scratch.ACTIVE',official), \
                 patch('recognition.train_scratch.load_bundle',return_value=(manifest,train,test)) as load, \
                 patch('recognition.train_scratch.fit_normalization',return_value=norm), \
                 patch('recognition.train_scratch.build_graphs',return_value=['graph']), \
                 patch('recognition.train_scratch.train_random_model',side_effect=train_random), \
                 patch('recognition.train_scratch.evaluate') as evaluate, \
                 patch('torch.cuda.is_available',return_value=False), \
                 patch('torch.load',side_effect=AssertionError('No old weights may be loaded')):
                run(output,data_bundle=source)
            load.assert_called_once_with(source.resolve())
            self.assertEqual(evaluate.call_args.args[7],source.resolve())
            self.assertEqual(set(evaluate.call_args.args[4].model_name),{'new_test.step'})
            self.assertNotIn('apply_postprocessing',evaluate.call_args.kwargs)
            if official_exists:self.assertEqual(sha256(official/'model.pth'),original_hash)
            else:self.assertFalse(official.exists())
            protocol=json.loads((output/'protocol.json').read_text(encoding='utf-8'))
            self.assertEqual(protocol['training_aircraft'],1)
            self.assertEqual(protocol['data_bundle'],str(source.relative_to(ROOT)))
            self.assertEqual(protocol['evaluation_scope'],'test_only')
            self.assertEqual(protocol['validation_aircraft'],0)
            evaluate.assert_called_once()
        finally:
            self.assertTrue(folder.resolve().is_relative_to(ROOT.resolve()))
            shutil.rmtree(folder)


if __name__=='__main__':unittest.main()
