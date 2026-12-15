from pathlib import Path
from types import SimpleNamespace
import sys,unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from recognition.budget_sampler import FullGraphBudgetSampler


class FullGraphBudgetTests(unittest.TestCase):
    def graphs(self):return [SimpleNamespace(y=torch.arange(80+i*17)%3) for i in range(75)]

    def test_update_and_face_exposure_budgets(self):
        graphs=self.graphs();sampler=FullGraphBudgetSampler(graphs,54,torch.Generator().manual_seed(123))
        batches=list(sampler);visited=[i for batch in batches for i in batch]
        self.assertEqual(len(batches)*200,10800)
        self.assertEqual(sorted(visited),list(range(75)))
        self.assertEqual(sum(graphs[i].y.numel() for i in visited),sum(g.y.numel() for g in graphs))
        self.assertTrue(all(batches))

    def test_no_label_value_dependence(self):
        first=self.graphs();second=[SimpleNamespace(y=torch.zeros_like(g.y)) for g in first]
        a=list(FullGraphBudgetSampler(first,54,torch.Generator().manual_seed(17)))
        b=list(FullGraphBudgetSampler(second,54,torch.Generator().manual_seed(17)))
        self.assertEqual(a,b)

    def test_repeated_epochs_preserve_unique_coverage(self):
        sampler=FullGraphBudgetSampler(self.graphs(),54,torch.Generator().manual_seed(2))
        for _ in range(3):self.assertEqual(sorted(i for batch in sampler for i in batch),list(range(75)))

    def test_rejects_impossible_budget(self):
        with self.assertRaises(ValueError):FullGraphBudgetSampler(self.graphs(),76,torch.Generator())

if __name__=='__main__':unittest.main()
