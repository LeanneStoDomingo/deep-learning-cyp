"""Cache frozen Mol-JEPA CLS (512) and modality (12x512) embeddings by exact SMILES.

Run this file in the separate Mol-JEPA environment. Append to existing caches; retry
failed batches individually and store None for failed molecules."""

import argparse
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# We don't need install the whole transformers package just to run prepare_data.py
MOLJEPA_REPO = "Flogrammer/Mol-JEPA"
MOLJEPA_REVISION = "4c912b450175f31b5ba913a5dc921c03b27b985a"     

# The cache path is now in data/features, where models/baselines.py already keeps its feature caches.
def moljepa_cache_path(cache_dir, revision=MOLJEPA_REVISION):
    return os.path.join(cache_dir, f"moljepa_{revision[:10]}.pkl")

def dataset_smiles(data_dir) -> list:
    """Every SMILES string this project may look up, de-duplicated."""
    # We read the CSVs directly
    frames = [pd.read_csv(Path(data_dir) / task / f"{split}.csv")
              for task in ("classification", "regression")
              for split in ("train", "val", "test")]
    smiles = pd.concat(frames)["SMILES"].tolist()
    return list(dict.fromkeys(s for s in smiles if isinstance(s, str)))


def embed(model, smiles: list, batch_size: int):
    """{smiles: {"cls", "predictions"} | None}, and the number of failures."""
    out, failed, t0 = {}, 0, time.time()

    def run(chunk):
        with torch.no_grad():
            o = model(chunk)
        return o.cls.float().cpu().numpy(), o.predictions.float().cpu().numpy()

    for start in range(0, len(smiles), batch_size):
        chunk = smiles[start:start + batch_size]
        try:
            cls, pred = run(chunk)
            for s, c, p in zip(chunk, cls, pred):
                out[s] = {"cls": c.astype(np.float32), "predictions": p.astype(np.float32)}
        except Exception:
            for s in chunk:                     # one bad SMILES fails the whole batch
                try:
                    cls, pred = run([s])
                    out[s] = {"cls": cls[0].astype(np.float32), "predictions": pred[0].astype(np.float32)}
                except Exception as e:
                    out[s] = None
                    failed += 1
                    if failed <= 10:
                        print(f"[moljepa] cannot embed {s!r}: {type(e).__name__}: {str(e)[:150]}", flush=True)
        done = start + len(chunk)
        if (start // batch_size) % 20 == 0 or done == len(smiles):
            print(f"[moljepa] {done}/{len(smiles)} molecules, {failed} failed, {time.time() - t0:.0f}s",
                  flush=True)
    return out, failed


def load_model(revision, device):
    """Mol-JEPA, built on a real device and then loaded from its checkpoint."""
    # The README's AutoModel.from_pretrained crashes on transformers 5, which
    # always builds the model on the meta device. EppsPulley.__init__ (the SIGReg
    # regulariser, unused at inference) then multiplies a meta tensor by a CPU one.
    # Calling the class directly builds on a real device; the weights are loaded after.
    from huggingface_hub import hf_hub_download  # pyright: ignore[reportMissingImports]
    from safetensors.torch import load_file      # pyright: ignore[reportMissingImports]
    from transformers import AutoConfig  # pyright: ignore[reportMissingImports]
    from transformers.dynamic_module_utils import get_class_from_dynamic_module  # pyright: ignore[reportMissingImports]

    config = AutoConfig.from_pretrained(MOLJEPA_REPO, revision=revision, trust_remote_code=True)
    # AutoModel.from_config takes no revision, so it fetched modeling_moljepa.py
    # from main. Resolve the class at the pinned commit, so code and weights match.
    model_class = get_class_from_dynamic_module(config.auto_map["AutoModel"], MOLJEPA_REPO,
                                                revision=revision)
    model = model_class(config)
    state = load_file(hf_hub_download(MOLJEPA_REPO, "model.safetensors", revision=revision))
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Missing buffers are fine (from_config computed them); a missing weight would mean
    # embedding with a partly random encoder, which must never pass silently.
    bad = [k for k in missing if k in dict(model.named_parameters())]
    if bad:
        raise RuntimeError(f"checkpoint is missing {len(bad)} parameters, e.g. {bad[:3]}")
    print(f"[moljepa] loaded: {len(missing)} missing buffers, {len(unexpected)} unexpected keys",
          flush=True)
    return model.eval().to(device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # This repo has one dataset
    ap.add_argument("--data", default="data", help="the folder prepare_data.py wrote")
    ap.add_argument("--revision", default=MOLJEPA_REVISION, help="Hugging Face commit of the model")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--cache-dir", default=None, help="default: <data>/features")
    args = ap.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    # Cache directory is where models/baselines.py already keeps its feature caches.
    cache_dir = args.cache_dir or os.path.join(args.data, "features")
    path = moljepa_cache_path(cache_dir, args.revision)
    smiles = dataset_smiles(args.data)

    cache = {}
    if os.path.exists(path):
        with open(path, "rb") as f:
            cache = pickle.load(f)
    todo = [s for s in smiles if s not in cache]
    print(f"[moljepa] {len(smiles)} molecules, {len(cache)} cached, {len(todo)} to embed "
          f"on {device} -> {path}", flush=True)
    if todo:
        model = load_model(args.revision, device)
        new, failed = embed(model, todo, args.batch_size)
        cache.update(new)
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "wb") as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)                   # atomic publish
        first = next(v for v in new.values() if v is not None)
        print(f"[moljepa] wrote {len(cache)} entries ({failed} unfeaturizable -> None); "
              f"cls {first['cls'].shape}, predictions {first['predictions'].shape}", flush=True)


if __name__ == "__main__":
    main()
