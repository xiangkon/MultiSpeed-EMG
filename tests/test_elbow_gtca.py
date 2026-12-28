"""Check the GTCA-Net transfer on synthetic first-stage folds without CUDA."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.elbow_cross_dataset import first_stage as stage


class ElbowGTCATests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.spec = stage.read_json(stage.ROOT/'configs/elbow_cross_dataset/gtca_0kg.json')
        self.spec['reference_run'] = str(self.root)
        self.path = self.root/'folds'/'manifest.json'
        self.path.parent.mkdir()
        conditions = {s: [s] for s in stage.SPEEDS}
        conditions['mixed'] = list(stage.SPEEDS)
        files = {'train': 'train.npz', 'validation': 'validation.npz'}
        arrays = {f'{s}_{key}': np.ones(shape) for s in stage.SPEEDS
                  for key, shape in [('waveform', (3, 20, 2, 20)), ('y', (3,))]}
        for name in files.values():
            np.savez(self.path.parent/name, **arrays)
        stage.write_json(self.path, dict(config=dict(conditions=conditions),
            subjects={'S1': {'1': dict(files=files)}},
            artifact_sha256={f: stage.sha256(self.path.parent/f) for f in files.values()}))
        self.base = stage.read_json(stage.ROOT/'configs/elbow_cross_dataset/first_stage_0kg.json')
        stage.write_json(self.root/'plan.json', dict(config=self.base, prepared_sha256=stage.sha256(self.path)))
        stage.write_json(self.root/'complete.json', dict(status='evaluated', evaluation_files={}))

    def test_mixed_loss_only_and_frozen_training_budget(self):
        self.assertEqual(stage.gtca_reference(self.spec), self.path)
        self.assertEqual(self.spec['seeds'], self.base['seeds'])
        self.assertEqual(self.spec['training'], self.base['training'])
        for condition in (*stage.SPEEDS, 'mixed'):
            job = ('S1', '1', condition, 'gtca', 0)
            with patch.object(stage, 'fit', return_value=({'state_dict': {}}, [{'step': 50}])) as fit:
                stage.fit_one(self.path, self.root, self.spec, job)
            kwargs = fit.call_args.kwargs
            self.assertEqual(kwargs['ablation'], 'c08_terminal_attention')
            self.assertIsNone(kwargs['control'])
            self.assertFalse(kwargs['mlp'])
            loss = kwargs['trial_loss']
            if condition == 'mixed':
                self.assertEqual(loss['name'], 'group_rmse')
                self.assertEqual(loss['smoothing_rad_s'], 0.)
                np.testing.assert_allclose(loss['weights'], np.array([11, 14, 11])/36)
            else:
                self.assertIsNone(loss)

    def test_reject_changed_waveform_manifest(self):
        self.path.write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'waveform folds'):
            stage.gtca_reference(self.spec)
