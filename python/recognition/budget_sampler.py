"""Whole-graph minibatches with a prescribed number of optimiser updates."""
import torch


class FullGraphBudgetSampler:
    """Visit each graph once, balancing target-face counts across nonempty batches."""
    def __init__(self,graphs,num_batches,generator):
        if not graphs or not 1<=num_batches<=len(graphs):raise ValueError('Each prescribed batch must contain a graph')
        self.num_batches=num_batches;self.generator=generator
        self.sizes=[int(g.target_mask.sum()) if hasattr(g,'target_mask') else g.y.numel() for g in graphs]
        if any(n<1 for n in self.sizes):raise ValueError('Graphs require supervised target faces')

    def __len__(self):return self.num_batches

    def __iter__(self):
        order=torch.randperm(len(self.sizes),generator=self.generator).tolist()
        order.sort(key=lambda i:self.sizes[i],reverse=True)
        batches=[[] for _ in range(self.num_batches)];totals=[0]*self.num_batches
        for index in order:
            target=min(range(self.num_batches),key=lambda j:(totals[j],len(batches[j]),j))
            batches[target].append(index);totals[target]+=self.sizes[index]
        for j in torch.randperm(self.num_batches,generator=self.generator).tolist():yield batches[j]
