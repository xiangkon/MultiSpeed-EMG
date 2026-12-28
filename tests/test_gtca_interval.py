"""Check the paper's branch definitions and the candidate-4 training plan."""

import unittest

import torch
from torch import nn

from src.ultra_speed_decoding.cohort import SUBJECTS
from src.ultra_speed_decoding.data import ROOT, SPEEDS, read_json
from src.ultra_speed_decoding.gtca_interval import build_model
from src.ultra_speed_decoding.raw_sat import build_raw_sat


class IntervalControlsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        config = ROOT/'configs/ultra_speed_decoding/gtca_interval_ablations.json'
        self.spec = read_json(config)
        self.args = ([.2, -.1], [2., .8], 1.75)
        torch.random.default_generator.manual_seed(4)
        self.full = build_raw_sat(*self.args, 'c08_terminal_attention').eval()
        self.after_init = torch.get_rng_state()

    def test_exact_paired_structures_and_training_scope(self):
        self.assertEqual(self.spec['mixed_loss'], 'interval_mean')
        controls = self.spec['structures']
        self.assertEqual(set(controls), {'A1', 'A2', 'A3', 'A4'})
        removed = {
            'A1': ('blocks.0.mixing.', 'blocks.1.mixing.', 'blocks.0.time_norm.', 'blocks.1.time_norm.'),
            'A2': ('blocks.0.channel', 'blocks.1.channel'),
            'A3': ('blocks.',),
            'A4': ('readout.',),
        }
        for label, entry in controls.items():
            with self.subTest(label=label):
                self.assertEqual(entry['conditions'], [*SPEEDS, 'mixed'] if label == 'A1' else ['mixed'])
                torch.random.default_generator.manual_seed(4)
                model = build_model(*self.args, entry['ablation'])
                self.assertTrue(torch.equal(self.after_init, torch.get_rng_state()))
                self.assertEqual(sum(p.numel() for p in model.parameters()), entry['parameters'])
                retained = {k: v for k,v in self.full.state_dict().items() if not k.startswith(removed[label])}
                torch.testing.assert_close(model.state_dict(), retained, atol=0, rtol=0)
        self.assertEqual(sum(len(v['conditions']) for v in controls.values())*len(SUBJECTS)*5, 420)

    def test_a1_passes_block_input_directly_to_gated_branch(self):
        torch.random.default_generator.manual_seed(4)
        model = build_model(*self.args, self.spec['structures']['A1']['ablation']).eval()
        x = torch.linspace(-1., 1., 2400).reshape(3, 2, 400)
        full = self.full
        stem = full.token_pool(full.frontend(full.waveform_features(x)))
        seq = full.embedding(stem.transpose(1, 2)) + full.position
        self.assertEqual(len(model.blocks), 2)
        for block in model.blocks:
            self.assertIsNone(block.mixing)
            self.assertIsInstance(block.time_norm, nn.Identity)
        for block in full.blocks:
            seq = seq + block.channel(block.channel_norm(seq))
        expected = full.head(full.readout(seq)) * full.target_scale
        actual = model(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        actual.square().mean().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
