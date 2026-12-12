from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recognition.window_features import STRUCTURE_FEATURE_COLS, compute_window_structure_features
from recognition.graph import LEGACY_BASE_FEATURE_COLS, RELATIVE_NORMAL_FEATURE_COLS
from recognition.graph import EDGE_ATTR_COLS, build_feature_frame, build_graph, infer_feature_columns
from recognition.local import partition_graph
from recognition.model import create_model
from recognition.train_scratch import fit_normalization


def thin_panes(count=1,seeds=True):
    """Geometry-only fixture shared by graph and input-descriptor tests."""
    rows=[]
    for group in range(count):
        first=group*6+1;x=group*40.
        centers=[(x,10.5,0.),(x,9.5,0.),(x-5,10.,0.),(x+5,10.,0.),(x,10.,-5.),(x,10.,5.)]
        for offset,(cx,cy,cz) in enumerate(centers):
            broad=offset<2;neighbors=list(range(first+2,first+6)) if broad else [first,first+1]
            rows.append(dict(id=first+offset,area=100. if broad else 10.,perimeter=40. if broad else 22.,
                surfaceType=6 if broad else 0,centerX=cx,centerY=cy,centerZ=cz,normalX=0.,normalY=1. if offset==0 else -1.,normalZ=0.,
                normalizationScale=.01,normalizationCenterX=0.,normalizationCenterY=0.,normalizationCenterZ=0.,
                relativeArea=(100. if broad else 10.)/(count*240.),neighbors=' '.join(map(str,neighbors)),
                shared_edge_lengths=' '.join(['10']*len(neighbors))))
    return pd.DataFrame(rows),None


def aircraft():
    frame, _ = thin_panes(count=3, seeds=False)
    for column in LEGACY_BASE_FEATURE_COLS + RELATIVE_NORMAL_FEATURE_COLS:
        if column not in frame:
            frame[column] = 0.
    for column in ['meanCurvature', 'radius', 'minInnerWireLength', 'maxInnerWireLength',
                   'neighborAreaMean', 'neighborAreaMax']:
        if column not in frame:
            frame[column] = 0.
    for column in EDGE_ATTR_COLS:
        if column not in frame:
            frame[column] = frame.neighbors.map(lambda value:' '.join(['0']*len(value.split())))
    frame['graph_id'], frame['model_name'], frame['label'] = 0, 'synthetic.step', 2
    return frame


class WindowStructureTests(unittest.TestCase):
    def test_thin_pair_and_whole_group_have_expected_geometry(self):
        frame, _ = thin_panes(count=3)
        out = compute_window_structure_features(frame)
        self.assertEqual(out.shape, (18,20))
        self.assertTrue(out.structurePairAvailable.eq(1).all())
        self.assertAlmostEqual(out.loc[0,'structurePairAreaRatio'],1.)
        self.assertAlmostEqual(out.loc[0,'structurePairGapRatio'],np.log1p(.1))
        self.assertAlmostEqual(out.loc[0,'structureComponentLogFaces'],np.log1p(6))
        self.assertEqual(out.structurePairFaceIsBroad.iloc[:6].tolist(),[1.,1.,0.,0.,0.,0.])
        self.assertGreater(out.loc[0,'structurePairOutwardOffset'],0)
        self.assertLess(out.loc[1,'structurePairOutwardOffset'],0)

    def test_features_ignore_truth_predictions_and_aircraft_names(self):
        frame, _ = thin_panes(count=3)
        expected = compute_window_structure_features(frame)
        for name in ['label','pred_label','raw_label','true_label','model_name','graph_id']:
            frame[name] = 'must not be read'
        pd.testing.assert_frame_equal(compute_window_structure_features(frame),expected)

    def test_renumbering_order_and_index_do_not_change_geometry(self):
        frame, _ = thin_panes(count=3)
        expected = compute_window_structure_features(frame)
        ids = frame.id.tolist()
        mapping = dict(zip(ids,np.random.default_rng(7).permutation(ids)+100))
        frame['id'] = frame.id.map(mapping)
        frame['neighbors'] = frame.neighbors.map(lambda value:' '.join(str(mapping[int(n)]) for n in value.split()))
        frame = frame.sample(frac=1,random_state=3)
        actual = compute_window_structure_features(frame).sort_index()
        np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-8)

    def test_translation_and_uniform_scale_do_not_change_descriptors(self):
        frame, _ = thin_panes(count=3)
        expected = compute_window_structure_features(frame)
        for axis, shift in zip('XYZ',[10.,-5.,30.]):
            frame['center'+axis] = frame['center'+axis]*7+shift
            frame['normalizationCenter'+axis] = frame['normalizationCenter'+axis]*7+shift
        frame['area'] *= 49
        frame['perimeter'] *= 7
        frame['shared_edge_lengths'] = frame.shared_edge_lengths.map(lambda value:' '.join(str(float(n)*7) for n in value.split()))
        frame['normalizationScale'] /= 7
        np.testing.assert_allclose(compute_window_structure_features(frame),expected,rtol=1e-6,atol=1e-8)

    def test_single_degenerate_face_has_finite_features_and_no_pair(self):
        frame, _ = thin_panes()
        frame = frame.iloc[:1].copy()
        frame['area'],frame['perimeter'] = 0.,0.
        frame['neighbors'],frame['shared_edge_lengths'] = '', ''
        out = compute_window_structure_features(frame)
        self.assertTrue(np.isfinite(out).all().all())
        self.assertEqual(out.loc[0,'structurePairAvailable'],0.)

    def test_missing_inconsistent_or_nonfinite_geometry_is_rejected(self):
        frame, _ = thin_panes()
        for column,value in [('normalizationScale',.02),('neighbors','999'),('area',np.nan),('shared_edge_lengths','nan nan')]:
            with self.subTest(column=column):
                broken = frame.copy();broken.loc[0,column] = value
                with self.assertRaises(ValueError):
                    compute_window_structure_features(broken)
        with self.assertRaises(ValueError):
            compute_window_structure_features(frame.drop(columns='centerX'))

    def test_old_checkpoint_features_do_not_compute_new_structure(self):
        frame = aircraft()
        columns = infer_feature_columns(frame)
        with patch('recognition.window_features.compute_window_structure_features',side_effect=AssertionError('Old schema must stay unchanged')):
            old,_ = build_feature_frame(frame,columns)
        self.assertEqual(old.shape[1],len(columns))

    def test_training_normalization_and_graph_include_new_inputs(self):
        frame = aircraft()
        normalization = fit_normalization(frame,window_structure=True)
        columns = normalization['feature_cols'].tolist()
        self.assertEqual(columns[-20:],STRUCTURE_FEATURE_COLS)
        raw,_ = build_feature_frame(frame,columns)
        np.testing.assert_allclose(normalization['mean'],raw.mean(axis=0))
        graph = build_graph(frame,normalization['mean'],normalization['std'],
                            normalization['edge_mean'],normalization['edge_std'],columns)
        self.assertEqual(graph.x.shape[1],len(infer_feature_columns(frame))+20)
        self.assertTrue(torch.isfinite(graph.x).all())

    def test_local_training_and_full_inference_match_with_structural_inputs(self):
        frame = aircraft()
        normalization = fit_normalization(frame,window_structure=True)
        graph = build_graph(frame,normalization['mean'],normalization['std'],
                            normalization['edge_mean'],normalization['edge_std'],normalization['feature_cols'])
        model = create_model(normalization,dict(hidden_dim=8,num_layers=4,adapter_dim=12,
            dropout=0.,preserve_local_geometry=True,local_only=True)).eval()
        with torch.no_grad():
            full = model(graph)
            self.assertEqual(full.shape,(len(frame),3))
            for local in partition_graph(graph,core_size=2,hops=4):
                torch.testing.assert_close(local.x,graph.x[local.source_node_id])
                torch.testing.assert_close(model(local)[local.target_mask],full[local.source_node_id[local.target_mask]],rtol=1e-5,atol=1e-6)

    def test_cli_passes_structure_option_to_scratch_training(self):
        from recognition.train import main
        with patch('sys.argv',['train','--from-scratch','--local','--window-structure','--output-dir','unused']), \
             patch('recognition.train_scratch.run') as run:
            main()
        self.assertTrue(run.call_args.kwargs['window_structure'])
        self.assertTrue(run.call_args.kwargs['local'])


if __name__ == '__main__':
    unittest.main()
