"""OCTMNIST-128 fixed-region graph construction. No model training.
Image coordinates: x=column, y=row, both normalized to [0,1].
"""
from dataclasses import dataclass, asdict
from pathlib import Path
from functools import lru_cache
import numpy as np
import networkx as nx
import torch
from torch.utils.data import Dataset

SIZE = 128
CLASSES = ('CNV', 'DME', 'Drusen', 'Normal')
SPLIT_COUNTS = {'train': 97477, 'val': 10832, 'test': 1000}

@dataclass(frozen=True)
class GraphConfig:
    name: str = 'baseline_16_grid4'
    height: int = 16
    width: int = 16
    adjacency: str = 'grid4'
    feature_mode: str = 'pixels'  # pixels, stats, combined
    pool: int = 8
    include_pos: bool = True
    seed: int = 347
    def __post_init__(self):
        if self.pool <= 0 or min(self.height, self.width) <= 0:
            raise ValueError('Patch dimensions and pool must be positive')
        if SIZE % self.height or SIZE % self.width:
            raise ValueError('Patch dimensions must divide 128 exactly')
        if self.height % self.pool or self.width % self.pool:
            raise ValueError('Pool side must divide both patch dimensions')
        if self.adjacency not in ('grid4', 'grid8', 'random', 'none'):
            raise ValueError('Unsupported adjacency')
        if self.feature_mode not in ('pixels', 'stats', 'combined'):
            raise ValueError('Unsupported feature mode')
    @property
    def rows(self): return SIZE // self.height
    @property
    def cols(self): return SIZE // self.width
    @property
    def num_nodes(self): return self.rows * self.cols
    @property
    def num_features(self):
        return (self.pool**2 if self.feature_mode in ('pixels','combined') else 0) + (7 if self.feature_mode in ('stats','combined') else 0) + 2*int(self.include_pos)

CONFIGS = {
    c.name: c for c in [
        GraphConfig('baseline_16_grid4'),
        GraphConfig('coarse_32_grid4',32,32),
        GraphConfig('fine_8_grid4',8,8),
        GraphConfig('diagonal_16_grid8',16,16,'grid8'),
        GraphConfig('random_16',16,16,'random'),
        GraphConfig('horizontal_8x32',8,32),
        GraphConfig('vertical_32x8',32,8),
        GraphConfig('baseline_combined',feature_mode='combined'),
        GraphConfig('baseline_no_pos',include_pos=False),
        GraphConfig('baseline_no_edges',adjacency='none'),
    ]
}

@lru_cache(maxsize=32)
def topology(c):
    """Shared graph template: pos, undirected edges, bidirectional COO edges."""
    r, col = np.indices((c.rows,c.cols))
    pos = np.stack(((col.ravel()+.5)/c.cols, (r.ravel()+.5)/c.rows),axis=1).astype(np.float32)
    g = nx.Graph(); g.add_nodes_from(range(c.num_nodes))
    if c.adjacency != 'none':
        offsets = [(0,1),(1,0)]
        if c.adjacency == 'grid8': offsets += [(1,1),(1,-1)]
        for i in range(c.rows):
            for j in range(c.cols):
                for di,dj in offsets:
                    ii,jj = i+di,j+dj
                    if 0 <= ii < c.rows and 0 <= jj < c.cols:
                        g.add_edge(i*c.cols+j,ii*c.cols+jj)
    if c.adjacency == 'random':
        original = g.copy(); m = g.number_of_edges()
        # Rewire once per configuration, not once per image or epoch.
        for attempt in range(20):
            g = original.copy()
            nx.double_edge_swap(g, nswap=10*m, max_tries=1000*m, seed=c.seed+attempt)
            if nx.is_connected(g): break
        else: raise RuntimeError('Unable to construct connected randomized graph')
        assert dict(g.degree()) == dict(original.degree())
    edges = np.array(sorted(tuple(sorted(e)) for e in g.edges()), dtype=np.int64).reshape(-1,2)
    directed = np.concatenate((edges, edges[:,::-1]), axis=0).T.copy()
    return pos, edges, directed

def partition(image, c):
    """Row-major nonoverlapping patches, [N,H,W]. uint8 input scaled to [0,1]."""
    im = np.asarray(image)
    if im.shape == (SIZE,SIZE,1): im = im[...,0]
    if im.shape != (SIZE,SIZE) or im.dtype != np.uint8:
        raise ValueError(f'Expected 128x128 uint8 image, got {im.shape}, {im.dtype}')
    im = im.astype(np.float32)/255.0
    return im.reshape(c.rows,c.height,c.cols,c.width).transpose(0,2,1,3).reshape(c.num_nodes,c.height,c.width)

def pooled_pixels(patches,c):
    p = c.pool
    return patches.reshape(c.num_nodes,p,c.height//p,p,c.width//p).mean(axis=(2,4))

def node_features(image,c):
    patches = partition(image,c); parts=[]
    if c.feature_mode in ('pixels','combined'):
        parts.append(pooled_pixels(patches,c).reshape(c.num_nodes,-1))
    if c.feature_mode in ('stats','combined'):
        # mean, std, min, max, mean |horizontal difference|, mean |vertical difference|, RMS gradient
        dx = np.diff(patches,axis=2); dy = np.diff(patches,axis=1)
        stats = np.column_stack((patches.mean((1,2)),patches.std((1,2)),patches.min((1,2)),patches.max((1,2)),
            np.abs(dx).mean((1,2)) if c.width>1 else np.zeros(c.num_nodes),
            np.abs(dy).mean((1,2)) if c.height>1 else np.zeros(c.num_nodes),
            np.sqrt((np.square(dx).mean((1,2)) if c.width>1 else 0)+(np.square(dy).mean((1,2)) if c.height>1 else 0))*np.ones(c.num_nodes)))
        parts.append(stats)
    if c.include_pos: parts.append(topology(c)[0])
    return np.ascontiguousarray(np.concatenate(parts,axis=1),dtype=np.float32)

def reconstructed_image(image,c):
    """Repeat pooled pixel values back to 128x128 to assess pooling loss."""
    p = pooled_pixels(partition(image,c),c)
    p = p.repeat(c.height//c.pool,axis=1).repeat(c.width//c.pool,axis=2)
    return p.reshape(c.rows,c.cols,c.height,c.width).transpose(0,2,1,3).reshape(SIZE,SIZE)

class OCTGraphDataset(Dataset):
    """Lazy PyG dataset. Array files are memory mapped; topology is shared.
    indices optionally restrict the official split (no cross-split mixing).
    Do not mutate shared edge_index or pos tensors in-place.
    """
    def __init__(self, root, split, config=CONFIGS['baseline_16_grid4'], indices=None):
        if split not in SPLIT_COUNTS: raise ValueError('Unknown official split')
        self.root, self.split, self.config = str(root), split, config
        self.images = np.load(Path(root)/f'{split}_images.npy', mmap_mode='r',allow_pickle=False)
        self.labels = np.load(Path(root)/f'{split}_labels.npy', mmap_mode='r',allow_pickle=False).reshape(-1)
        if len(self.images)!=len(self.labels): raise ValueError('Mismatched image and label counts')
        self.indices = np.arange(len(self.labels),dtype=np.int64) if indices is None else np.asarray(indices,dtype=np.int64)
        if self.indices.ndim!=1 or np.any(self.indices<0) or np.any(self.indices>=len(self.labels)):
            raise ValueError('Invalid split indices')
        pos, _, directed = topology(config)
        self.pos = torch.from_numpy(pos.copy()); self.edge_index = torch.from_numpy(directed.copy())
    @property
    def num_node_features(self): return self.config.num_features
    @property
    def num_classes(self): return len(CLASSES)
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        from torch_geometric.data import Data
        i = int(self.indices[idx]); y = int(self.labels[i])
        return Data(x=torch.from_numpy(node_features(self.images[i],self.config)),edge_index=self.edge_index,
                    pos=self.pos,y=torch.tensor([y],dtype=torch.long),sample_id=torch.tensor([i],dtype=torch.long),num_nodes=self.config.num_nodes)

def balanced_indices(labels, per_class=32,seed=347):
    rng=np.random.default_rng(seed); labels=np.asarray(labels).reshape(-1)
    selected=[]
    for k in range(len(CLASSES)):
        pool=np.flatnonzero(labels==k)
        selected.extend(rng.choice(pool,size=min(per_class,len(pool)),replace=False))
    return np.sort(np.asarray(selected,dtype=np.int64))

def stratified_indices(labels, total=12000,seed=347):
    """Approximately proportional allocation, with exact requested total."""
    labels=np.asarray(labels).reshape(-1); rng=np.random.default_rng(seed)
    total=min(int(total),len(labels))
    if total<1: raise ValueError('total must be positive')
    counts=np.bincount(labels,minlength=len(CLASSES)); targets=total*counts/len(labels)
    alloc=np.floor(targets).astype(int)
    for k in np.argsort(-(targets-alloc))[:total-alloc.sum()]: alloc[k]+=1
    selected=np.concatenate([rng.choice(np.flatnonzero(labels==k),size=n,replace=False) for k,n in enumerate(alloc)])
    return np.sort(selected.astype(np.int64))
