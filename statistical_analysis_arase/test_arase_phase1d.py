"""Phase 1-D batch wiring checks that do not run observations."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import pandas as pd

HERE=Path(__file__).parent
SPEC=importlib.util.spec_from_file_location('run_phase1d',HERE/'run_phase1d.py')
batch=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(batch)


class Phase1DBatch(unittest.TestCase):
    def test_runtime_overrides_preserve_scientific_settings(self):
        code="time_range_input=[]\nCASE_STUDY_ROOT='old'\nPLOT_OBSERVATION=True\nSAVE_OVERVIEW_FIGURES=True\nCOMPUTE_PADDING_SEC=200\nALLOW_DATA_DOWNLOAD=False\nDAW_BETA_HIGH_THRESHOLD=.5"
        start=pd.Timestamp('2022-04-14T17:12')
        with tempfile.TemporaryDirectory() as directory:
            namespace={}
            exec(batch.configure(code,start,directory),namespace)
            self.assertEqual(namespace['time_range_input'],['2022-04-14T17:12:00','2022-04-14T17:17:00'])
            self.assertEqual(namespace['CASE_STUDY_ROOT'],directory)
            self.assertEqual(namespace['COMPUTE_PADDING_SEC'],200)
            self.assertEqual(namespace['DAW_BETA_HIGH_THRESHOLD'],.5)
            self.assertFalse(namespace['PLOT_OBSERVATION'])
            self.assertFalse(namespace['ALLOW_DATA_DOWNLOAD'])

    def test_batch_excludes_alternates(self):
        self.assertEqual(list(batch.STARTS),[f'D{i:02}' for i in range(1,9)])
        self.assertEqual(len(set(batch.STARTS.values())),8)
