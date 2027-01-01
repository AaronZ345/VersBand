import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, List, Optional
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_definition(path, name, namespace):
    tree = ast.parse((ROOT / path).read_bytes())
    node = next(item for item in tree.body if getattr(item, "name", None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / path), "exec"), namespace)
    return namespace[name]


class RuntimeContractsTest(unittest.TestCase):
    def test_rank_batches_are_disjoint(self):
        sampler = load_definition(
            "ldm/data/vocal2accomp_musical_dataset.py", "DDPIndexBatchSampler",
            dict(Sampler=object, Optional=Optional, Iterator=Iterator, List=List, np=np))
        batches = [list(sampler(range(64), 8, num_replicas=8, rank=rank,
                                shuffle=False, drop_last=True)) for rank in range(8)]
        self.assertEqual(sorted(index for rank in batches for batch in rank for index in batch),
                         list(range(64)))
        with self.assertRaises(ValueError):
            sampler(range(32), 8, num_replicas=8, rank=0, shuffle=False, drop_last=True)
        ragged = sampler(range(10), 8, num_replicas=1, rank=0, shuffle=True, drop_last=False)
        self.assertEqual(sorted(index for batch in ragged for index in batch), list(range(10)))

    def test_silent_normalization(self):
        normalize = load_definition("scripts/test_final.py", "normalize_loudness", dict(np=np))
        self.assertTrue(np.array_equal(normalize(np.zeros(16), -23), np.zeros(16)))
        self.assertEqual(normalize(np.empty(0), -23).size, 0)
        transformed = normalize(np.ones(16), -20)
        np.testing.assert_allclose(transformed, 0.1)

    def test_padding_initializes_hop_size(self):
        import os

        dataset_class = load_definition("preprocess/mel_spec_24k.py", "tsv_dataset", dict(
            Dataset=object, os=os, pd=SimpleNamespace(read_csv=lambda *args, **kwargs:
                SimpleNamespace(itertuples=lambda: [])), tqdm=lambda rows: rows,
            pyln=SimpleNamespace(Meter=lambda sr: None),
            torch=SimpleNamespace(zeros=lambda shape, dtype: np.zeros(shape, dtype=np.float32),
                                  float32=np.float32)))
        dataset = dataset_class("manifest.tsv", 24000, mode="pad", hop_size=32, target_mel_length=7)
        wav = np.ones((1, 120), dtype=np.float32)
        result = dataset.pad_wav(wav)
        self.assertEqual(result.shape, (1, 256))
        np.testing.assert_array_equal(result[:, :120], wav)
        np.testing.assert_array_equal(result[:, 120:], 0)

    def test_preprocessing_spawn_context(self):
        tree = ast.parse((ROOT / "preprocess/mel_spec_24k.py").read_bytes())
        block = next(item for item in tree.body if isinstance(item, ast.If)
                     and isinstance(item.test, ast.Compare)
                     and getattr(item.test.left, "id", None) == "__name__")
        assignments = [item for item in block.body if isinstance(item, ast.Assign)
                       and any(getattr(target, "id", None) in ("context", "skip_counter", "lock")
                               for target in item.targets)]
        import multiprocessing as mp
        import pickle
        from multiprocessing.context import set_spawning_popen

        namespace = {"mp": mp}
        exec(compile(ast.Module(body=assignments, type_ignores=[]), "<spawn>", "exec"), namespace)
        set_spawning_popen(object())
        try:
            self.assertTrue(pickle.dumps(namespace["lock"]))
        finally:
            set_spawning_popen(None)

    def test_test_config_and_collation(self):
        class Parent:
            def __init__(self, batch_size, train, validation, test, predict, wrap, workers):
                self.test = test
                self.train = train

        class OmegaConf:
            @staticmethod
            def merge(left, right):
                return {**left, **right}

        train = SimpleNamespace(params=SimpleNamespace(get=lambda key: None))
        test = SimpleNamespace(params=SimpleNamespace(
            get=lambda key: {"main_spec_dir_path": "held-out", "other_condition": "test-midi.npy"}))
        module = load_definition("main.py", "SpectrogramDataModuleFromConfig",
                                 dict(DataModuleFromConfig=Parent, OmegaConf=OmegaConf))
        data = module(4, 0, main_spec_dir_path="train", other_condition="train-midi.npy",
                      train=train, test=test)
        self.assertEqual(data.train.params.specs_dataset_cfg["main_spec_dir_path"], "train")
        self.assertEqual(data.test.params.specs_dataset_cfg["main_spec_dir_path"], "held-out")
        self.assertEqual(data.test.params.specs_dataset_cfg["other_condition"], "test-midi.npy")

        tree = ast.parse((ROOT / "main.py").read_bytes())
        node = next(method for item in tree.body if getattr(item, "name", None) == "DataModuleFromConfig"
                    for method in item.body if getattr(method, "name", None) == "_test_dataloader")
        namespace = {"DataLoader": lambda dataset, **kwargs: kwargs}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<test-loader>", "exec"), namespace)
        collater = lambda rows: rows
        loader = namespace["_test_dataloader"](SimpleNamespace(
            datasets={"test": SimpleNamespace(collater=collater)}, batch_size=2, num_workers=0))
        self.assertIs(loader["collate_fn"], collater)

    def test_cfm_sampling_delegates_to_flow_sampler(self):
        from types import ModuleType
        import sys

        calls = []

        class Tensor:
            def __init__(self, shape):
                self.shape = shape

            def __getitem__(self, index):
                return Tensor((min(index.stop, self.shape[0]), *self.shape[1:]))

        class Model:
            def log_images(self, *args, **kwargs):
                calls.append(kwargs)
                return {}

        class Sampler:
            def __init__(self, model, num_timesteps):
                self.model = model
                self.num_timesteps = num_timesteps

            def sample(self, **kwargs):
                calls.append(kwargs)
                return "sample", "trajectory"

            def sample_cfg(self, **kwargs):
                calls.append(kwargs)
                return "guided", "trajectory"

        fake_torch = SimpleNamespace(no_grad=lambda: lambda fn: fn, Tensor=Tensor)
        fake_module = ModuleType("ldm.models.diffusion.cfm1_audio_sampler")
        fake_module.CFMSampler = Sampler
        cfm = load_definition("ldm/models/diffusion/cfm1_audio.py", "CFM",
                              dict(LatentDiffusion_audio=Model, torch=fake_torch, math=math))
        instance = cfm.__new__(cfm)
        instance.channels = 0
        instance.mel_dim = 20
        instance.num_timesteps = 1000
        instance.cond_stage_key = "caption"
        instance.get_learned_conditioning = lambda value: value
        instance.decode_first_stage = lambda sample: ("decoded", sample)
        cond = {"caption": Tensor((3, 10, 16)), "acoustic": {"acoustic": Tensor((3, 80, 30))},
                "name": ["a", "b", "c"]}
        with patch.dict(sys.modules, {fake_module.__name__: fake_module}):
            self.assertEqual(instance.sample(cond, batch_size=2, timesteps=7), ("sample", "trajectory"))
            self.assertEqual(calls[-1]["shape"], (20, 15))
            self.assertEqual(calls[-1]["cond"]["acoustic"]["acoustic"].shape[0], 2)
            self.assertEqual(cond["acoustic"]["acoustic"].shape[0], 3)
            self.assertEqual(instance.sample_cfg(cond, 3.0, cond, batch_size=2)[0], "guided")
            self.assertEqual(calls[-1]["unconditional_conditioning"]["caption"].shape[0], 2)
            self.assertEqual(instance.test_step({"caption": cond}, 0), ("decoded", "sample"))
            self.assertEqual(calls[-1]["batch_size"], 3)
            instance.log_images({})
            self.assertFalse(calls[-1]["plot_progressive_rows"])
            self.assertFalse(calls[-1]["plot_diffusion_rows"])
            self.assertEqual(calls[-1]["ddim_steps"], 25)


if __name__ == "__main__":
    unittest.main()
