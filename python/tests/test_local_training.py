from pathlib import Path
import sys
from unittest.mock import patch
import unittest

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recognition.graph import backward_graph_batch, compute_class_weights
from recognition.local import BalancedLocalBatchSampler, make_local_graphs, partition_graph
from recognition.model import BASE_CONFIG, categorical_loss, create_model
from recognition.predict import create_bundle_model
from recognition.train_scratch import SCRATCH_CONFIG, train_random_model


class LocalTrainingTests(unittest.TestCase):
    def graph(self):
        edges = [(i, i+1) for i in range(17)] + [(i+1, i) for i in range(17)] + [(0, 1)]
        return Data(x=torch.randn(18, 48), edge_index=torch.tensor(edges).t(),
            edge_attr=torch.randn(len(edges), 6), y=torch.arange(18) % 3,
            normalized_area=torch.arange(18).float() * .0001,
            shared_boundary_ratio=torch.ones(18), smooth_component_normalized_area=torch.zeros(18),
            smooth_component_face_count=torch.ones(18), target_mask=torch.ones(18, dtype=torch.bool),
            face_id=torch.arange(1, 19), model_name='chain.step', graph_id=1)

    def test_every_face_is_supervised_once_and_original_geometry_is_preserved(self):
        graph = self.graph()
        patches, inventory = make_local_graphs([graph], core_size=3, hops=4)
        supervised = torch.cat([p.face_id[p.target_mask] for p in patches])
        self.assertEqual(sorted(supervised.tolist()), list(range(1, 19)))
        self.assertEqual(inventory[0]['supervised_faces'], 18)
        for local in patches:
            torch.testing.assert_close(local.normalized_area, graph.normalized_area[local.source_node_id])
            torch.testing.assert_close(local.x, graph.x[local.source_node_id])
            for i, (a, b) in enumerate(local.edge_index.t().tolist()):
                source, target = local.source_node_id[[a, b]]
                matches = (graph.edge_index[0] == source) & (graph.edge_index[1] == target)
                self.assertTrue(any(torch.equal(local.edge_attr[i], row) for row in graph.edge_attr[matches]))
        torch.testing.assert_close(compute_class_weights(patches), compute_class_weights([graph]))

    def test_partition_does_not_depend_on_labels(self):
        graph = self.graph()
        before = partition_graph(graph, core_size=3, hops=4)
        graph.y = torch.roll(graph.y, 1)
        after = partition_graph(graph, core_size=3, hops=4)
        for a, b in zip(before, after):
            torch.testing.assert_close(a.source_node_id, b.source_node_id)
            torch.testing.assert_close(a.target_mask, b.target_mask)

    def test_twenty_face_cores_cover_all_faces_with_a_small_final_core(self):
        edges = [(i, i+1) for i in range(60)] + [(i+1, i) for i in range(60)]
        graph = Data(x=torch.randn(61, 48), edge_index=torch.tensor(edges).t(),
            edge_attr=torch.randn(len(edges), 6), y=torch.arange(61) % 3,
            target_mask=torch.ones(61, dtype=torch.bool), face_id=torch.arange(1, 62),
            model_name='chain61.step')
        patches, inventory = make_local_graphs([graph], core_size=20, hops=4)
        self.assertEqual([int(p.target_mask.sum()) for p in patches], [20, 20, 20, 1])
        self.assertEqual(inventory[0]['supervised_faces'], 61)
        self.assertEqual(sorted(torch.cat([p.face_id[p.target_mask] for p in patches]).tolist()),
                         list(range(1, 62)))

    def test_packed_local_graphs_match_separate_graph_losses_and_gradients(self):
        config = {**BASE_CONFIG, 'hidden_dim': 8, 'adapter_dim': 12, 'dropout': 0.,
                  'preserve_local_geometry': True, 'local_only': True}
        normalization = dict(feature_cols=np.arange(48), edge_attr_cols=np.arange(6))
        separate = create_model(normalization, config).eval()
        packed = create_model(normalization, config).eval()
        packed.load_state_dict(separate.state_dict())
        batch = Batch.from_data_list(partition_graph(self.graph(), core_size=3, hops=4))
        loss = lambda logits, graph: categorical_loss(logits, graph, torch.ones(3))
        a, count_a = backward_graph_batch(separate, batch, loss, torch.device('cpu'), 1)
        b, count_b = backward_graph_batch(packed, batch, loss, torch.device('cpu'), 8)
        self.assertEqual(count_a, count_b)
        self.assertAlmostEqual(a, b, places=4)
        for old, new in zip(separate.parameters(), packed.parameters()):
            torch.testing.assert_close(old.grad, new.grad, rtol=5e-5, atol=5e-6)

    def test_four_hop_core_predictions_match_full_graph_and_batched_local_predictions(self):
        torch.manual_seed(7)
        graph = self.graph()
        config = {**BASE_CONFIG, 'hidden_dim': 8, 'adapter_dim': 12, 'dropout': 0.,
                  'preserve_local_geometry': True, 'local_only': True}
        model = create_model(dict(feature_cols=np.arange(48), edge_attr_cols=np.arange(6)), config).eval()
        full = model(graph)
        patches = partition_graph(graph, core_size=3, hops=4)
        for local in patches:
            expected = full[local.source_node_id[local.target_mask]]
            torch.testing.assert_close(model(local)[local.target_mask], expected, rtol=2e-5, atol=2e-6)
        batch = Batch.from_data_list(patches[:2])
        expected = full[batch.source_node_id[batch.target_mask]]
        torch.testing.assert_close(model(batch)[batch.target_mask], expected, rtol=2e-5, atol=2e-6)
        expanded = Data(x=torch.cat([graph.x, torch.randn(3, 48)*10]),
                        edge_index=graph.edge_index, edge_attr=graph.edge_attr)
        torch.testing.assert_close(model(expanded)[:18], full, rtol=2e-5, atol=2e-6)

    def test_context_labels_do_not_affect_supervised_loss(self):
        graph = partition_graph(self.graph(), core_size=3, hops=4)[1]
        logits = torch.randn(graph.num_nodes, 3)
        before = categorical_loss(logits, graph, torch.ones(3))
        graph.y[~graph.target_mask] = (graph.y[~graph.target_mask]+1) % 3
        torch.testing.assert_close(categorical_loss(logits, graph, torch.ones(3)), before)

    def test_balanced_batches_cover_all_patches_without_replacement(self):
        graphs = [Data(y=torch.tensor([label, 0]), target_mask=torch.ones(2, dtype=torch.bool))
                  for label in [1, 1, 2, 2, 0, 0]]
        sampler = BalancedLocalBatchSampler(graphs, 3, torch.Generator().manual_seed(123))
        batches = list(sampler)
        self.assertEqual(sorted(sum(batches, [])), list(range(6)))
        for batch in batches:
            self.assertEqual({int(graphs[i].y[0]) for i in batch}, {0, 1, 2})

    def test_local_model_roundtrips_through_saved_metadata(self):
        stats = dict(feature_cols=np.arange(48), edge_attr_cols=np.arange(6),
            model_architecture=np.array('three-class-mlp'), encoder_sharing=np.array('shared'),
            inference_mode=np.array('full'), hidden_dim=np.array(8), num_layers=np.array(4),
            adapter_dim=np.array(12), dropout=np.array(.1), preserve_local_geometry=np.array(True),
            local_only=np.array(True))
        model = create_model(stats, {**BASE_CONFIG, 'hidden_dim': 8, 'adapter_dim': 12,
                                    'preserve_local_geometry': True, 'local_only': True})
        restored = create_bundle_model(stats, dict(model_architecture='three-class-mlp',
                                                   encoder_sharing='shared', decision='argmax'))
        restored.load_state_dict(model.state_dict(), strict=True)
        self.assertFalse(restored.encoder.use_global_context)

    def test_local_training_updates_parameters_without_pretrained_assets(self):
        patches = partition_graph(self.graph(), core_size=9, hops=4)
        config = {**SCRATCH_CONFIG, 'local_only': True, 'hidden_dim': 8, 'adapter_dim': 12,
                  'epochs': 1, 'surface_area_scale': .003}
        with patch('torch.load', side_effect=AssertionError('No pretrained model')), \
             patch('torch.save'), patch.object(pd.DataFrame, 'to_csv'), patch('numpy.savez_compressed'), \
             patch('recognition.train_scratch.save_json'), \
             patch('recognition.train_scratch.sha256', return_value='hash'):
            result = train_random_model(patches, dict(feature_cols=np.arange(48),
                edge_attr_cols=np.arange(6)), Path('unused'), torch.device('cpu'), config)
        self.assertNotEqual(result['initial_state_sha256'], result['final_state_sha256'])
        self.assertEqual(result['optimizer_updates'], 1)
