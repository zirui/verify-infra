"""A warm pack must equal a fresh build for the requested seed, not the seed of its first writer."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from primus.backends.megatron.sft.packing import PackedSFTDataset

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    os.environ.update(PRIMUS_PACK_CACHE_DIR=tmp, PRIMUS_PACK_LOCK_DIR=tmp)
    path = root / 'samples.jsonl'
    path.write_text(''.join(json.dumps(dict(instruction=f'task {i}', output=f'answer {i}'))+'\n' for i in range(8)))
    tokenizer = SimpleNamespace(tokenize=lambda s: list(s.encode()), pad=0, eod=255)
    observed = {}
    hashes = {}
    for arm, seed, bypass in [('cold-A', 1234, False), ('hit-A', 1234, False), ('hit-B', 5678, False),
                              ('fresh-B', 5678, True), ('fresh-A', 1234, True)]:
        os.environ['PRIMUS_DISABLE_PACK_CACHE'] = str(int(bypass))
        ds = PackedSFTDataset(str(path), tokenizer, 512, seed=seed, bridge_compat_inline_bos=True)
        observed[arm] = list(ds)
        assert any(p['num_real_segments'] > 1 for p in ds)
        hashes[arm] = hashlib.sha256(b''.join(p['input_ids'].numpy().tobytes() for p in ds)).hexdigest()
    assert len(list(root.glob('*.pt'))) >= 1 and hashes['fresh-A'] != hashes['fresh-B']
    matches = {}
    for arm, ref in [('cold-A', 'fresh-A'), ('hit-A', 'fresh-A'), ('hit-B', 'fresh-B')]:
        a, b = observed[arm], observed[ref]
        matches[arm] = len(a) == len(b) and all(x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x) for x, y in zip(a, b))
    print('CACHE', json.dumps(dict(matches=matches, packs=len(ds), input_sha256=hashes)))
    raise SystemExit(int(not all(matches.values())))
