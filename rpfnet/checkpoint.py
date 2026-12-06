"""Portable checkpoints; loading existing weights never downloads a backbone."""
from dataclasses import replace
from pathlib import Path
import random

import numpy as np
import torch

from .model import ModelConfig, RPFNet


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_state(generator):
    numpy_state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
            "torch": torch.get_rng_state(), "loader": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_random_state(state, generator):
    random.setstate(state["python"])
    data = state["numpy"]
    np.random.set_state((data[0], np.array(data[1], dtype=np.uint32), *data[2:]))
    torch.set_rng_state(state["torch"].cpu())
    generator.set_state(state["loader"].cpu())
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = ModelConfig(**checkpoint["model_config"])
    model = RPFNet(replace(config, pretrained=False))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, checkpoint
