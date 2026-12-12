from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.nn import NNConv

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from recognition.graph import build_graph, edge_direction_from_stats, infer_feature_columns, EDGE_ATTR_COLS
from recognition.predict import create_bundle_model
from recognition.train_scratch import build_graphs
import test_window_features as fixtures


class EdgeDirectionTests(unittest.TestCase):
    def graph_pair(self):
        frame=fixtures.aircraft()
        by_id=frame.set_index('id')
        frame['edge_neighbor_surface_types']=frame.neighbors.map(lambda ns:' '.join(str(int(by_id.loc[int(n),'surfaceType'])) for n in ns.split()))
        frame['edge_area_ratios']=[
            ' '.join(str(float(row.area/by_id.loc[int(n),'area'])) for n in row.neighbors.split())
            for row in frame.itertuples()]
        columns=infer_feature_columns(frame)
        norm=dict(feature_cols=np.array(columns),edge_attr_cols=np.array(EDGE_ATTR_COLS),
            mean=np.zeros(len(columns)),std=np.ones(len(columns)),edge_mean=np.zeros(6),edge_std=np.ones(6))
        legacy=build_graphs(frame,norm,edge_direction='legacy')[0]
        receiving=build_graphs(frame,norm,edge_direction='neighbor_to_face')[0]
        return frame,norm,legacy,receiving

    def test_receiver_edge_attributes_describe_the_actual_sender(self):
        frame,_,legacy,receiving=self.graph_pair()
        self.assertTrue(torch.equal(receiving.edge_index,legacy.edge_index.flip(0)))
        self.assertTrue(torch.equal(receiving.edge_attr,legacy.edge_attr))
        self.assertTrue(torch.equal(receiving.x,legacy.x))
        self.assertTrue(torch.equal(receiving.y,legacy.y))
        sender,receiver=receiving.edge_index.numpy()
        types=frame.surfaceType.to_numpy()
        areas=frame.area.to_numpy()
        np.testing.assert_allclose(receiving.edge_attr[:,2].numpy(),types[sender])
        np.testing.assert_allclose(receiving.edge_attr[:,1].numpy(),areas[receiver]/areas[sender])

    def test_messages_reach_the_face_whose_csv_row_supplied_attributes(self):
        frame,_,_,graph=self.graph_pair()
        layer=NNConv(1,1,torch.nn.Linear(6,1,bias=False),root_weight=False,bias=False,aggr='add')
        with torch.no_grad():
            layer.nn.weight.zero_();layer.nn.weight[0,2]=1.
        x=torch.arange(1,len(frame)+1).float().unsqueeze(1)
        result=layer(x,graph.edge_index,graph.edge_attr)
        for index,row in enumerate(frame.itertuples()):
            neighbors=list(map(int,row.neighbors.split()))
            expected=sum(float(x[neighbor-1])*float(frame.iloc[neighbor-1].surfaceType) for neighbor in neighbors)
            self.assertAlmostEqual(result[index].item(),expected,places=5)

    def test_legacy_graph_default_and_explicit_stats_are_preserved(self):
        frame,norm,legacy,receiving=self.graph_pair()
        default=build_graph(frame,norm['mean'],norm['std'],norm['edge_mean'],norm['edge_std'],norm['feature_cols'].tolist())
        self.assertTrue(torch.equal(default.edge_index,legacy.edge_index))
        self.assertEqual(edge_direction_from_stats({}),'legacy')
        self.assertEqual(edge_direction_from_stats({'edge_direction':np.array('neighbor_to_face')}),'neighbor_to_face')
        with self.assertRaisesRegex(ValueError,'edge_direction'):
            edge_direction_from_stats({'edge_direction':'bad'})
        with self.assertRaisesRegex(ValueError,'edge_direction'):
            build_graphs(frame,norm,edge_direction='bad')

    def test_manifest_cannot_disagree_with_saved_direction(self):
        with self.assertRaisesRegex(ValueError,'Edge direction metadata'):
            create_bundle_model({'edge_direction':np.array('neighbor_to_face')},{'edge_direction':'legacy'})

    def test_cli_routes_explicit_direction(self):
        from recognition.train import main
        with patch('sys.argv',['train','--from-scratch','--local','--edge-direction','neighbor_to_face','--output-dir','unused']), \
             patch('recognition.train_scratch.run') as run:
            main()
        self.assertEqual(run.call_args.kwargs['edge_direction'],'neighbor_to_face')


if __name__=='__main__':
    unittest.main()
