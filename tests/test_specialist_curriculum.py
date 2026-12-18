import unittest

import torch

from experiments.specialist_curriculum import (
    ARMS, TASKS, TRAIN_WIDTHS, DEV_WIDTHS, FRESH_WIDTHS, Expert, Selector,
    encode_input, supervision, inputs, targets, panel, routed,
)


class SpecialistTests(unittest.TestCase):
    def test_teachers(self):
        for task, row, expected in (
            ("addition", (789, 987), 1776),
            ("subtraction", (987, 789), 198),
            ("multiply_digit", (987, 9), 8883),
            ("divide_digit", (987, 7), 141),
        ):
            out, state = supervision(task, row, 3)
            self.assertEqual(len(out), 4)
            self.assertTrue(all(0 <= v <= 9 for v in state))
            digits = out if task == "divide_digit" else out[::-1]
            self.assertEqual(int("".join(map(str, digits))), expected)
        self.assertEqual(supervision("symbolic", (8, 0, 2, 9, 4), 3),
                         ([8, 7, 5, 9, 4], [1, 1, 1, 0, 0]))

    def test_structural_inputs(self):
        self.assertEqual(encode_input("addition", (123, 987), 3),
                         [[3, 7], [2, 8], [1, 9], [0, 0]])
        self.assertEqual(encode_input("divide_digit", (123, 7), 3),
                         [[0, 7], [1, 7], [2, 7], [3, 7]])
        self.assertEqual(encode_input("multiply_digit", (123, 7), 3),
                         [[3, 7], [2, 7], [1, 7], [0, 7]])
        self.assertEqual(encode_input("symbolic", (8, 3, 9, 7, 0), 3),
                         [[8, 0], [3, 0], [9, 0], [7, 0], [0, 0]])

    def test_split_firewall(self):
        for task in TASKS:
            for w in FRESH_WIDTHS:
                phases = ["fresh"] + (["fit", "select"] if w in DEV_WIDTHS else [])
                if w in TRAIN_WIDTHS:
                    phases.append("train")
                seen = set()
                for phase in phases:
                    batch = panel(task, w, phase)
                    self.assertEqual(len(batch), len(set(batch)))
                    self.assertFalse(seen.intersection(batch))
                    seen.update(batch)
        with self.assertRaises(ValueError):
            panel("addition", 5, "train")
        with self.assertRaises(ValueError):
            panel("symbolic", 6, "select")

    def test_every_shape_and_causality(self):
        m = Expert(71).eval()
        selector = Selector(73).eval()
        with torch.no_grad():
            for task in TASKS:
                for w in FRESH_WIDTHS:
                    rows = panel(task, w, "fresh")[:2]
                    x = inputs(task, rows, w)
                    y, state = targets(task, rows, w)
                    pred, aux = m(x, return_state=True)
                    self.assertEqual(pred.shape, (*y.shape, 10))
                    self.assertEqual(aux.shape, (*state.shape, 10))
                    self.assertEqual(selector(x).shape, (2, len(ARMS)))
                    x2 = x.clone()
                    x2[:, -1, :] = (x2[:, -1, :] + 1) % 10
                    torch.testing.assert_close(m(x)[:, :-1], m(x2)[:, :-1])

    def test_selector_routing(self):
        ok = torch.tensor([[True, False, False], [False, True, False], [False, False, True]])
        self.assertEqual(routed(ok, torch.tensor([0, 1, 2])).tolist(), [True]*3)
        self.assertEqual(routed(ok, torch.tensor([1, 2, 0])).tolist(), [False]*3)


if __name__ == "__main__":
    unittest.main()
