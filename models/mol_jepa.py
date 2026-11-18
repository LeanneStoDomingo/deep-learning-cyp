"""Frozen Mol-JEPA embeddings fed to a readout head from models/readouts.py.
The embeddings are precomputed by moljepa_embed.py in a separate Mol-JEPA environment;
this file only looks them up, so the encoder never runs during training.
The class follows models/baselines.py; load_cache follows the cache reader in the
Atom-JEPA repository (finetuning/admet/features/moljepa_features.py)."""
import pickle

import numpy as np
from torch import nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import QuantileTransformer
from models.baselines import Features        # same tensor-wrapping Dataset as the baselines
from models.readouts import build_readout

# Load the Mol-JEPA cache once
def load_cache(folder, output, revision):
    """{SMILES -> feature vector, or None if Mol-JEPA could not embed it}."""
    path = folder / f'moljepa_{revision[:10]}.pkl'
    if not path.exists():
        raise FileNotFoundError(f'No Mol-JEPA cache at {path}. Run, in the Mol-JEPA '
                                f'environment: python moljepa_embed.py')
    if output not in ('cls', 'modalities'):
        raise ValueError(f'Unknown output {output!r}')
    with open(path, 'rb') as f:
        cache = pickle.load(f)
    # One cache holds both outputs; pick one here. reshape flattens the 12 x 512
    # modality block to 6144 and is a no-op for the 512-dim CLS vector.
    field = 'cls' if output == 'cls' else 'predictions'
    return {s: None if e is None else np.asarray(e[field], dtype=np.float32).reshape(-1)
            for s, e in cache.items()}


class MolJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg = cfg
        self.cache = load_cache(data_dir / 'features', cfg.output, cfg.revision)
        # The input width is read off the cache (512 or 6144)
        self.in_dim = len(next(v for v in self.cache.values() if v is not None))
        n_none = sum(v is None for v in self.cache.values())
        if n_none:
            print(f'{n_none} molecules have no Mol-JEPA embedding and are represented '
                  f'by zeros', flush=True)
        self.readout = build_readout(readout, self.in_dim, n_targets).to(device)
        self.scaler = None

    @property
    def device(self):
        return next(self.parameters()).device

    def features(self, frame):
        # A lookup. A missing molecule is a stale cache, not a bad molecule,
        # so raise instead of silently returning a zero row.
        missing = [s for s in frame.SMILES if s not in self.cache]
        if missing:
            raise KeyError(f'{len(missing)} molecules are not in the Mol-JEPA cache '
                           f'(e.g. {missing[0]!r}); rerun moljepa_embed.py')
        zero = np.zeros(self.in_dim, dtype=np.float32)
        return np.stack([self.cache[s] if self.cache[s] is not None else zero
                         for s in frame.SMILES])

    def fit_preprocessing(self, train):
        if self.cfg.scaling == 'quantile':
            X = self.features(train)
            self.scaler = QuantileTransformer(n_quantiles=min(1000, len(X)), subsample=len(X),
                                              random_state=0).fit(X)
        elif self.cfg.scaling != 'none':
            raise ValueError(f'Unknown scaling {self.cfg.scaling!r}')

    def loader(self, frame, targets, batch_size, shuffle=False):
        X = self.features(frame)
        if self.scaler is not None:
            X = self.scaler.transform(X)
        y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)
        return DataLoader(Features(X, y), batch_size=batch_size, shuffle=shuffle)

    def param_groups(self):
        return [{'params': list(self.parameters()), 'lr': self.cfg.readout_lr}]

    def forward(self, batch):
        return self.readout(batch['features'].to(self.device))
