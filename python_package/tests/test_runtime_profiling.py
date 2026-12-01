"""Check profiler stack accounting for bound native methods and exceptions."""

from pathlib import Path
import sys
import time
import unittest

import numpy as np

SIMULATIONS = Path(__file__).resolve().parents[2] / 'simulation_comparison'
sys.path.insert(0, str(SIMULATIONS))
try:  # simulation_comparison/ (and its runtime_flamegraph tool) was removed
    from runtime_flamegraph import WallTimeStacks
except ImportError:
    WallTimeStacks = None


@unittest.skipIf(WallTimeStacks is None,
                 'runtime_flamegraph lived in the removed simulation_comparison/ folder')
class RuntimeProfilingTests(unittest.TestCase):
    def test_bound_c_methods_and_generator_callbacks_balance(self):
        def inner():
            values = np.arange(100., dtype=float)
            with np.errstate(over='raise'):
                answer = values.sum() + values.mean() + values.max()
            return answer + sum(value for value in range(5))

        previous = sys.getprofile()
        profiler = WallTimeStacks('bound methods')
        expected = inner()
        actual = profiler.run(inner)
        self.assertEqual(actual, expected)
        self.assertIs(sys.getprofile(), previous)
        profile = profiler.export()
        self.assertTrue(profile['balanced'])
        self.assertGreater(profile['attributed_seconds'], 0)
        self.assertLessEqual(profile['attributed_seconds'], profile['wall_seconds'])
        self.assertAlmostEqual(sum(row['self_seconds'] for row in profile['collapsed']),
                               profile['attributed_seconds'])
        self.assertTrue(any('ndarray.sum' in row['function'] for row in profile['functions']))

    def test_elapsed_time_is_attributed_to_the_blocking_c_call(self):
        def blocking():
            time.sleep(.01)

        profiler = WallTimeStacks('blocking call')
        profiler.run(blocking)
        profile = profiler.export()
        self.assertTrue(profile['balanced'])
        sleep = [row for row in profile['functions'] if 'time.sleep' in row['function']]
        self.assertEqual(len(sleep), 1)
        self.assertGreaterEqual(sleep[0]['self_seconds'], .008)

    def test_raised_native_exception_restores_the_previous_profiler(self):
        def failing():
            return [].index('missing')

        previous = sys.getprofile()
        profiler = WallTimeStacks('exception')
        with self.assertRaises(ValueError):
            profiler.run(failing)
        self.assertIs(sys.getprofile(), previous)
        self.assertEqual(len(profiler.stack), 1)


if __name__ == '__main__':
    unittest.main()
