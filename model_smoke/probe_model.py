"""Build one pinned Primus model fixture, without starting its training loop."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import yaml
from primus.core.runtime.train_runtime import PrimusRuntime


def build(case):
    fixtures = Path(__file__).with_name('probe-inputs.jsonl').read_text().splitlines()
    cfg, = [c for line in fixtures if (c := json.loads(line))['exp_name'] == case]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'case.yaml'
        path.write_text(yaml.safe_dump(cfg))
        trainer = PrimusRuntime(SimpleNamespace(config=str(path), data_path='./data', backend_path=os.environ['MEGATRON_PATH'])).setup_model_only()
    from megatron.training.utils import unwrap_model
    return trainer, unwrap_model(trainer.model)[0]
