"""Regression checks for live and archived experiment sources."""
import unittest

from src.elbow_cross_dataset.first_stage import _source_files
from src.ultra_speed_decoding import matches_sources, previous_sources
from src.ultra_speed_decoding.control_models import code_hashes


class ExperimentSourceTests(unittest.TestCase):
    def test_archived_baseline_requires_a_complete_known_revision(self):
        current = code_hashes()
        previous = previous_sources(current)
        self.assertIsNotNone(previous)
        self.assertTrue(matches_sources(previous, current))
        control = 'src/ultra_speed_decoding/control_models.py'
        self.assertFalse(matches_sources({**previous, control: current[control]}, current))
        self.assertFalse(matches_sources(previous, {**current, control: 'unknown'}))
        self.assertFalse(matches_sources({**previous, 'unrelated.py': 'unknown'}, current))

    def test_cross_dataset_dependencies_are_present(self):
        self.assertTrue(all(path.is_file() for path in _source_files()))
