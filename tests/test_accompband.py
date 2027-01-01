import unittest

import torch

from ldm.modules.diffusionmodules.vocal2music_moe import TxtFlagLargeImprovedDiTV2


class AccompBandTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.options = dict(in_channels=20, context_dim=32, hidden_size=32,
                            depth=1, num_heads=4, max_len=16, num_experts=4,
                            ori_dim=16)
        self.x = torch.randn(2, 20, 8)
        self.t = torch.tensor([1, 20])
        self.context = {
            "c_crossattn": torch.randn(2, 3, 16),
            "c_concat": {
                "acoustic": torch.randn(2, 80, 16),
                "midi": torch.zeros(2, 1, 16, dtype=torch.long),
                "beats": torch.zeros(2, 1, 16, dtype=torch.long),
            },
        }

    def test_vocal_and_frequency_routing(self):
        model = TxtFlagLargeImprovedDiTV2(
            **self.options, vocal_conditioning=True, dynamic_frequency_routing=True)
        moe = model.blocks[0].feed_forward
        torch.nn.init.normal_(model.final_layer.linear.weight, std=0.05)
        torch.nn.init.normal_(model.blocks[0].adaLN_modulation[-1].weight, std=0.05)
        model.train()
        temperature = moe.routing_temperature.clone()
        predicted, balance = model(self.x, self.t, self.context)
        self.assertEqual(predicted.shape, self.x.shape)
        self.assertTrue(torch.isfinite(balance))
        (predicted.square().mean() + balance).backward()
        self.assertIsNotNone(model.vocal_encoder[0].weight.grad)
        self.assertGreater(model.vocal_encoder[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(moe.frequency_gating_network.weight.grad.abs().sum().item(), 0)
        self.assertLess(moe.routing_temperature.item(), temperature.item())
        restored = TxtFlagLargeImprovedDiTV2(
            **self.options, vocal_conditioning=True, dynamic_frequency_routing=True)
        restored.load_state_dict(model.state_dict())
        self.assertEqual(restored.blocks[0].feed_forward.routing_temperature.item(),
                         moe.routing_temperature.item())
        model.eval()
        temperature = moe.routing_temperature.clone()
        with torch.no_grad():
            predicted, _ = model(self.x, self.t, self.context)
            repeated, _ = model(self.x, self.t, self.context)
        self.assertTrue(torch.equal(predicted, repeated))
        self.context["c_concat"]["acoustic"] = torch.zeros_like(self.context["c_concat"]["acoustic"])
        with torch.no_grad():
            altered, _ = model(self.x, self.t, self.context)
        self.assertFalse(torch.allclose(predicted, altered))
        self.assertTrue(torch.equal(temperature, moe.routing_temperature))

    def test_existing_model_configuration(self):
        model = TxtFlagLargeImprovedDiTV2(**self.options)
        restored = TxtFlagLargeImprovedDiTV2(**self.options)
        restored.load_state_dict(model.state_dict(), strict=True)
        restored.eval()
        with torch.no_grad():
            predicted, balance = restored(self.x, self.t, self.context)
        self.assertEqual(predicted.shape, self.x.shape)
        self.assertTrue(torch.isfinite(balance))


if __name__ == "__main__":
    unittest.main()
