from pathlib import Path
from unittest.mock import patch
import sys
import unittest

import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from recognition.model import evaluate
from recognition.predict import validate_predictions
from visualization.predictions import run_inference


class FixedGNN(torch.nn.Module):
    def forward(self,graph):return torch.tensor([[0.,0.,4.],[0.,4.,0.]])


class RawGNNEvaluationTests(unittest.TestCase):
    def stats(self):
        # Legacy metadata cannot re-enable removed inference branches.
        return dict(postprocessing=np.array('geometry'),model_architecture=np.array('three-class-mlp'),
            mean=np.zeros(1),std=np.ones(1),edge_mean=np.zeros(1),edge_std=np.ones(1),feature_cols=np.array(['a']))

    def test_cad_uses_one_original_graph_and_reuses_verified_results(self):
        import shutil
        import uuid
        from cad import pipeline
        from recognition.predict import sha256

        frame = pd.DataFrame(dict(model_name=['a.step']*2, graph_id=[0,0], id=[1,2], label=[0,1]))
        work = (pipeline.ROOT/'work').resolve()
        root = work/('single-pass-test-'+uuid.uuid4().hex)
        root.mkdir(parents=True)
        try:
            source = root/'a.step'
            source.write_text('fixture')
            manifest = dict(geometry={'a.step':dict(path=source.name, sha256=sha256(source))},
                            stats='stats.npz', checkpoint=source.name, model_id='test')
            def geometry(path):
                return dict(path=str(path.relative_to(root)), sha256=sha256(path), faces=2)
            model = FixedGNN()
            with (
                patch.object(pipeline, 'ROOT', root), patch.object(pipeline, 'EVIDENCE', root/'results'),
                patch.object(pipeline, 'BUNDLE', root), patch.object(pipeline, 'DETECTOR', source),
                patch.object(pipeline, 'load_bundle', return_value=(manifest, None, frame)),
                patch.object(pipeline, 'geometry', side_effect=geometry),
                patch.object(pipeline, 'command', return_value={'returncode':1}) as command,
                patch('numpy.load') as load, patch('torch.load', return_value={}),
                patch('torch.cuda.is_available', return_value=False),
                patch('recognition.predict.create_bundle_model', return_value=model),
                patch('recognition.graph.build_graph', return_value=Data(x=torch.zeros(2,1))) as build,
                patch('geometry.measure.count_step_faces', return_value=2),
                patch.object(model, 'forward', wraps=model.forward) as forward,
            ):
                load.return_value.__enter__.return_value = self.stats()
                pipeline.run_cad()
                pipeline.run_cad()
                forward.assert_called_once()
                build.assert_called_once()
                self.assertFalse(any('--predict' in call.args[0] for call in command.call_args_list))
                folder = root/'results/cad/a'
                first = pd.read_csv(folder/'original.pred.csv')
                self.assertEqual(first.pred_label.tolist(), [2,1])
                self.assertEqual(first.pred_label.tolist(), first.raw_label.tolist())
                self.assertNotIn('true_label', first)
                self.assertEqual(pd.read_csv(folder/'surface_candidates.csv').pred_label.tolist(), [2,0])
                (folder/'surface_candidates.csv').write_text('modified')
                with self.assertRaisesRegex(ValueError, 'surface_candidates.csv'):
                    pipeline.run_cad()
        finally:
            self.assertEqual(root.resolve().parent, work)
            shutil.rmtree(root)

    def test_bundle_prediction_ignores_legacy_filter_configuration(self):
        from recognition.predict import predict_bundle
        frame=pd.DataFrame(dict(model_name=['a.step']*2,graph_id=[0,0],id=[1,2],label=[0,1]))
        manifest=dict(geometry={'a.step':{'path':'a.step'}},stats='stats.npz',checkpoint='model.pth',
                      postprocessing={'enabled':True,'configuration':'must-not-be-read.json'})
        with patch('numpy.load') as load,patch('torch.load',return_value={}), \
             patch('torch.cuda.is_available',return_value=False), \
             patch('recognition.predict.create_bundle_model',return_value=FixedGNN()), \
             patch('recognition.graph.build_graph',return_value=Data(x=torch.zeros(2,1))), \
             patch('geometry.measure.count_step_faces',return_value=2):
            load.return_value.__enter__.return_value=self.stats()
            result=predict_bundle(Path('unused'),manifest,frame)
        self.assertEqual(result.pred_label.tolist(),[2,1])
        self.assertEqual(result.pred_label.tolist(),result.raw_label.tolist())

    def test_visualizer_always_returns_argmax_and_original_scores(self):
        with patch('numpy.load') as load,patch('torch.load',return_value={}), \
             patch('torch.cuda.is_available',return_value=False), \
             patch('recognition.predict.create_bundle_model',return_value=FixedGNN()), \
             patch('recognition.graph.load_cad_data',return_value=Data(x=torch.zeros(2,1),face_id=torch.tensor([1,2]))), \
             patch('pandas.read_csv',return_value=pd.DataFrame(dict(id=[1,2]))):
            load.return_value.__enter__.return_value=self.stats()
            labels,names,ids,scores=run_inference(Path('unused.step'),Path('unused.csv'),Path('unused.pth'),Path('unused.npz'))
        self.assertEqual(labels,[2,1]);self.assertEqual(labels,scores.argmax(1).tolist());self.assertEqual(ids,[1,2])

    def test_evaluation_records_only_raw_decisions(self):
        graph=Data(x=torch.zeros(2,1),model_name='a.step')
        truth=pd.DataFrame(dict(model_name=['a.step']*2,id=[1,2],label=[0,1]));written={};summaries={}
        def capture_csv(frame,path,**kwargs):written[Path(path).name]=frame.copy()
        def capture_json(path,value):summaries[Path(path).name]=value
        with patch('recognition.model.create_model',return_value=FixedGNN()),patch('torch.load',return_value={}), \
             patch.object(Path,'mkdir'),patch.object(pd.DataFrame,'to_csv',capture_csv), \
             patch('recognition.model.save_json',side_effect=capture_json),patch('recognition.model.sha256',return_value='hash'):
            evaluate(Path('unused'),[graph],{},{},truth,{},torch.device('cpu'))
        self.assertEqual(written['predictions.csv'].pred_label.tolist(),[2,1])
        self.assertNotIn('screened_summary.json',summaries)
        self.assertFalse(summaries['complete.json']['postprocessing'])

    def test_saved_suppression_and_score_disagreement_are_rejected(self):
        truth=pd.DataFrame(dict(model_name=['a.step'],id=[1],label=[2]))
        prediction=pd.DataFrame(dict(model_name=['a.step'],face_id=[1],true_label=[2],raw_label=[2],pred_label=[0]))
        with self.assertRaisesRegex(ValueError,'raw GNN'):validate_predictions(truth,prediction)
        prediction=prediction.assign(raw_label=0,prob_background=.1,prob_rivet=.1,prob_surface_feature=.8)
        with self.assertRaisesRegex(ValueError,'argmax'):validate_predictions(truth,prediction)


if __name__=='__main__':unittest.main()
