from pathlib import Path
import random
import shutil
import sys
import unittest
import uuid

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
from recognition.train_long import (
    atomic_torch_save, checkpoint_state, restore_checkpoint, run,
    train_for_budget, training_lock,
)
from recognition.train_scratch import ACTIVE, SCRATCH_CONFIG


class LongTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.folder = ROOT/'work/long_training_tests_20261109'/uuid.uuid4().hex
        self.folder.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.folder)

    def test_checkpoint_restores_optimizer_and_all_random_streams(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        generator = torch.Generator().manual_seed(123)
        def step(net, opt):
            opt.zero_grad()
            net(torch.ones(2)).square().sum().backward()
            opt.step()
        step(model, optimizer)
        path = self.folder/'resume.pt'
        config, inputs = {'seed': 123}, {'train': 'abc'}
        atomic_torch_save(path, checkpoint_state(model, optimizer, generator, 7, 21, 4.,
                                                config, inputs, 10.))
        expected = (random.random(), np.random.random(), torch.rand(3), torch.rand(3, generator=generator))
        restored = torch.nn.Linear(2, 1)
        resumed_optimizer = torch.optim.AdamW(restored.parameters(), lr=.5)
        state = torch.load(path, weights_only=True)
        restore_checkpoint(state, restored, resumed_optimizer, generator, config, inputs)
        actual = (random.random(), np.random.random(), torch.rand(3), torch.rand(3, generator=generator))
        self.assertEqual(expected[:2], actual[:2])
        torch.testing.assert_close(expected[2], actual[2])
        torch.testing.assert_close(expected[3], actual[3])
        step(model, optimizer)
        step(restored, resumed_optimizer)
        for old, new in zip(model.parameters(), restored.parameters()):
            torch.testing.assert_close(old, new)
        with self.assertRaises(ValueError):
            restore_checkpoint(state, restored, resumed_optimizer, generator, config, {'train': 'changed'})

    def test_time_budget_exports_restartable_state_and_finished_resume_does_not_train_more(self):
        graph = Data(x=torch.randn(3, 48), edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
            edge_attr=torch.randn(4, 6), y=torch.tensor([0, 1, 2]),
            target_mask=torch.ones(3, dtype=torch.bool), normalized_area=torch.zeros(3),
            shared_boundary_ratio=torch.ones(3), smooth_component_normalized_area=torch.zeros(3),
            smooth_component_face_count=torch.ones(3), model_name='tiny.step')
        config = {**SCRATCH_CONFIG, 'hidden_dim': 8, 'adapter_dim': 12, 'surface_area_scale': .003}
        normalization = dict(feature_cols=np.arange(48), edge_attr_cols=np.arange(6))
        (self.folder/'checkpoints').mkdir()
        args = ([graph], [graph], normalization, self.folder, config, {'train': 'hash'}, .001,
                torch.device('cpu'))
        result = train_for_budget(*args, checkpoint_seconds=.001, evaluation_seconds=.001)
        state = torch.load(self.folder/'latest_resume.pt', weights_only=True)
        self.assertGreaterEqual(result['optimization_seconds'], .001)
        self.assertEqual(state['epoch'], result['epochs'])
        self.assertTrue((self.folder/'evaluation_history.csv').is_file())
        resumed = train_for_budget(*args, resume_state=state,
                                  checkpoint_seconds=.001, evaluation_seconds=.001)
        self.assertEqual(resumed['optimizer_updates'], result['optimizer_updates'])
        self.assertEqual(resumed['final_state_sha256'], result['final_state_sha256'])
        self.assertEqual(len(pd.read_csv(self.folder/'training_history.csv')), result['epochs'])

    def test_run_lock_rejects_concurrent_workers_and_releases(self):
        with training_lock(self.folder):
            with self.assertRaises(OSError):
                with training_lock(self.folder):
                    self.fail('Concurrent training lock was acquired')
        with training_lock(self.folder):
            pass

    def test_existing_and_official_outputs_and_invalid_budget_are_rejected(self):
        marker = self.folder/'status.json'
        marker.write_text('original', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            run(self.folder, hours=4.5)
        self.assertEqual(marker.read_text(encoding='utf-8'), 'original')
        (self.folder/'complete.json').write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'already complete'):
            run(self.folder, resume=True)
        self.assertEqual(marker.read_text(encoding='utf-8'), 'original')
        for value in [0., -1., float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                run(self.folder/'new', hours=value)
        for path in [ACTIVE, ACTIVE/'new']:
            with self.assertRaises(ValueError):
                run(path, hours=4.5)


if __name__ == '__main__':
    unittest.main()
