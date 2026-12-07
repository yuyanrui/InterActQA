import sys
from pathlib import Path
import unittest

from training.interactr1 import runtime


class BalancedWindowTests(unittest.TestCase):
    def test_preserves_all_57000_examples_and_every_original_update_group(self):
        order = runtime.epoch_order(57000, 42, 0)
        costs = [(index * 997) % 16384 for index in range(57000)]
        seen = []
        for offset in range(0, len(order), 16):
            before, after = [], []
            for rank in range(8):
                original = runtime.plan_window(order, offset, 8, rank, 2)
                balanced = runtime.balanced_window(order, offset, 8, rank, 2, costs)
                self.assertEqual(original["valid_global"], balanced["valid_global"])
                self.assertEqual(original["next_offset"], balanced["next_offset"])
                before.extend(index for index, valid in original["slots"] if valid)
                after.extend(index for index, valid in balanced["slots"] if valid)
            self.assertEqual(set(before), set(after))
            seen.extend(after)
        self.assertEqual(len(seen), 57000)
        self.assertEqual(len(set(seen)), 57000)

    def test_two_synchronized_microsteps_have_minimum_sum_of_maxima(self):
        order = list(range(16))
        costs = [
            16000,
            1000,
            900,
            800,
            700,
            600,
            500,
            400,
            15000,
            1400,
            1300,
            1200,
            1100,
            1000,
            900,
            800,
        ]
        assignments = [
            runtime.balanced_window(order, 0, 8, rank, 2, costs)["slots"]
            for rank in range(8)
        ]
        actual = sum(
            max(costs[slots[micro][0]] for slots in assignments) for micro in range(2)
        )
        self.assertEqual(
            actual, sorted(costs, reverse=True)[0] + sorted(costs, reverse=True)[8]
        )
        original = max(costs[:8]) + max(costs[8:])
        self.assertLess(actual, original)


if __name__ == "__main__":
    unittest.main()
