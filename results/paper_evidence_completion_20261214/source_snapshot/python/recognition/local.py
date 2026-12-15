"""Label-independent local cores with complete message-passing neighborhoods."""

from collections import deque
import math

import torch
from torch_geometric.utils import k_hop_subgraph


def breadth_first_order(graph):
    """Pack connected regions in order without creating edges between components."""
    adjacency = [set() for _ in range(graph.num_nodes)]
    for source, target in graph.edge_index.t().tolist():
        adjacency[source].add(target)
        adjacency[target].add(source)
    visited = set()
    order = []
    for seed in range(graph.num_nodes):
        if seed in visited:
            continue
        queue = deque([seed])
        visited.add(seed)
        while queue:
            node = queue.popleft()
            order.append(node)
            for neighbor in sorted(adjacency[node]):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
    return order


def partition_graph(graph, core_size=128, hops=4):
    if core_size < 1 or hops < 0 or graph.num_nodes < 1:
        raise ValueError('Local graphs require positive core size/node count and nonnegative hops')
    if graph.edge_index.device.type != 'cpu':
        raise ValueError('Construct local graphs on CPU before moving batches to the device')
    order = breadth_first_order(graph)
    patches = []
    for start in range(0, len(order), core_size):
        core = torch.tensor(order[start:start+core_size], dtype=torch.long)
        nodes, _, mapping, _ = k_hop_subgraph(
            core, hops, graph.edge_index, relabel_nodes=True,
            num_nodes=graph.num_nodes, flow='source_to_target', directed=False)
        patch = graph.subgraph(nodes)
        patch.target_mask = torch.zeros(len(nodes), dtype=torch.bool)
        patch.target_mask[mapping] = True
        patch.source_node_id = nodes
        patches.append(patch)
    return patches


def make_local_graphs(graphs, core_size=128, hops=4):
    patches, inventory = [], []
    for graph in graphs:
        local = partition_graph(graph, core_size, hops)
        coverage = torch.zeros(graph.num_nodes, dtype=torch.long)
        for patch in local:
            coverage[patch.source_node_id[patch.target_mask]] += 1
        if not torch.all(coverage == 1):
            raise ValueError('Every original face must be a training target exactly once')
        inventory.append(dict(model_name=graph.model_name, original_faces=graph.num_nodes,
            patches=len(local), supervised_faces=int(coverage.sum()),
            node_visits=sum(patch.num_nodes for patch in local),
            maximum_patch_nodes=max(patch.num_nodes for patch in local)))
        patches.extend(local)
    return patches, inventory


class BalancedLocalBatchSampler:
    """Interleave feature/background patches; optional weights use fixed-budget replacement."""

    def __init__(self, graphs, batch_size, generator, sample_weights=None):
        if batch_size < 1 or not graphs:
            raise ValueError('Local batches require graphs and a positive batch size')
        self.batch_size, self.generator = batch_size, generator
        self.sample_weights = None
        self.last_epoch_indices = []
        if sample_weights is not None:
            weights = torch.as_tensor(sample_weights, dtype=torch.double)
            if weights.ndim != 1 or len(weights) != len(graphs) or not torch.isfinite(weights).all() or (weights <= 0).any():
                raise ValueError('Sampling weights must be positive finite values for every local graph')
            if not torch.all(weights == weights[0]):
                self.sample_weights = weights / weights.max()
        self.buckets = [[], [], []]
        self.categories = []
        for index, graph in enumerate(graphs):
            labels = graph.y[graph.target_mask]
            category = 0 if (labels == 1).any() else 1 if (labels == 2).any() else 2
            self.buckets[category].append(index)
            self.categories.append(category)

    def __len__(self):
        return math.ceil(sum(map(len, self.buckets)) / self.batch_size)

    def __iter__(self):
        self.last_epoch_indices = []
        if self.sample_weights is None:
            buckets = [[bucket[i] for i in torch.randperm(len(bucket), generator=self.generator).tolist()]
                       for bucket in self.buckets]
        else:
            # Keep the same epoch/update budget while oversampling selected
            # sources. Interleave feature categories as in the default sampler.
            drawn = torch.multinomial(self.sample_weights, sum(map(len, self.buckets)),
                                     replacement=True, generator=self.generator).tolist()
            buckets = [[], [], []]
            for index in drawn:
                buckets[self.categories[index]].append(index)
        while any(buckets):
            batch = []
            for bucket in buckets:
                if bucket and len(batch) < self.batch_size:
                    batch.append(bucket.pop())
            while len(batch) < self.batch_size and any(buckets):
                bucket = max(buckets, key=len)
                batch.append(bucket.pop())
            self.last_epoch_indices.extend(batch)
            yield batch
