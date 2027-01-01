import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ldm.data.vocal2accomp_musical_dataset import JoinManifestSpecs
from ldm.modules.losses_audio.contperceptual import LPAPSWithDiscriminator


class AccompBandTrainingTest(unittest.TestCase):
    def test_joint_dropout_and_vocal_crop(self):
        dataset = JoinManifestSpecs.__new__(JoinManifestSpecs)
        dataset.split = 'train'
        dataset.cond_drop = 0.2
        dataset.drop = 0.1
        with patch('numpy.random.uniform', return_value=0.19):
            self.assertEqual(dataset.text_condition_mask(), (False, False))
        with patch('numpy.random.uniform', return_value=0.2):
            self.assertEqual(dataset.text_condition_mask(), (True, True))
        dataset.split = 'valid'
        with patch('numpy.random.uniform', return_value=0.0):
            self.assertEqual(dataset.text_condition_mask(), (True, True))
        dataset.split = 'train'
        dataset.max_batch_len = 16
        dataset.min_batch_len = 8
        dataset.min_factor = 4
        dataset.mel_num = 80
        dataset.pad_value = dataset.unit_pad_value = -5
        dataset.unit_upsample_rate = 1
        dataset.unit_frames_multiple = 8
        dataset.collate_mode = 'pad'
        frames = np.arange(32, dtype=np.float32)
        mel = np.broadcast_to(frames, (80, 32)).copy()
        dataset.midi_dict = {'item': frames.astype(np.int64)}
        dataset.beats_dict = {'item': (frames % 2).astype(np.int64)}
        with tempfile.TemporaryDirectory() as tmp:
            vocal_path = str(Path(tmp) / 'vocal.npy')
            accomp_path = str(Path(tmp) / 'accomp.npy')
            np.save(vocal_path, mel + 100)
            np.save(accomp_path, mel)
            dataset.dataset = pd.DataFrame([{
                'name': 'item', 'mel_path': accomp_path, 'vocal_mel_path': vocal_path
            }])
            with patch('numpy.random.uniform', return_value=0.19), patch(
                    'numpy.random.randint', return_value=16):
                item = dataset[0]
            self.assertEqual(item['caption'], '')
            self.assertEqual(item['acoustic'].shape, (80, 16))
            torch.testing.assert_close(item['acoustic'] - 100, item['image'])
            torch.testing.assert_close(item['midi'][0], item['image'][0])
            batch = dataset.collater([item])
            self.assertEqual(batch['image'].shape, (1, 80, 16))
            self.assertEqual(batch['caption']['acoustic']['acoustic'].shape, (1, 80, 16))

    def test_l2_and_lsgan(self):
        class Posterior:
            def kl(self):
                return torch.zeros(1)

        loss = LPAPSWithDiscriminator(
            disc_start=0, disc_in_channels=1, disc_loss='mse',
            perceptual_weight=0, reconstruction_loss='l2', generator_loss='mse')
        loss.discriminator = torch.nn.Identity()
        loss.calculate_adaptive_weight = lambda *args, **kwargs: torch.tensor(1.0)
        inputs = torch.zeros(1, 2, 2)
        predictions = torch.full_like(inputs, 2.0, requires_grad=True)
        generator, log = loss(inputs, predictions, Posterior(), 0, 1)
        self.assertEqual(log['train/rec_loss'].item(), 4.0)
        self.assertEqual(log['train/g_loss'].item(), 1.0)
        self.assertTrue(torch.isfinite(generator))
        generator.backward()
        self.assertIsNotNone(predictions.grad)


if __name__ == '__main__':
    unittest.main()
