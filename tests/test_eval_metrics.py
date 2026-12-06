import os
import sys
import unittest

import numpy as np

# src modules use flat imports, so import them the same way the pipeline does.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import eval_metrics as em


class EvalMetricsTests(unittest.TestCase):
    def assert_valid_result(self, result, expected_n_valid):
        cm = result["cm"]
        self.assertEqual(cm.shape, (6, 6))
        self.assertTrue(np.issubdtype(cm.dtype, np.integer))
        self.assertEqual(result["n_valid"], expected_n_valid)
        self.assertEqual(int(cm.sum()), result["n_valid"])
        self.assertEqual(len(result["support"]), 6)
        self.assertEqual(sum(result["support"]), expected_n_valid)
        self.assertEqual(len(result["iou"]), 6)
        self.assertEqual(len(result["accuracy"]), 6)
        self.assertEqual(result["support"], [int(v) for v in cm.sum(axis=1)])

        values = result["iou"] + result["accuracy"] + [
            result["miou_4"],
            result["miou_6"],
            result["overall_accuracy"],
        ]
        for value in values:
            if value is not None:
                self.assertTrue(np.isfinite(value))

    def test_identical_arrays_give_iou_one(self):
        gt = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 5])
        result = em.evaluate(gt, gt)
        self.assert_valid_result(result, 8)
        self.assertEqual(result["iou"][:4], [1.0, 1.0, 1.0, 1.0])
        self.assertIsNone(result["iou"][4])
        self.assertIsNone(result["iou"][5])
        self.assertEqual(result["miou_4"], 1.0)
        self.assertEqual(result["miou_6"], 1.0)
        self.assertEqual(result["overall_accuracy"], 1.0)

        all_classes = em.evaluate(gt, gt, ignore_codes=())
        self.assert_valid_result(all_classes, 10)
        self.assertEqual(all_classes["iou"], [1.0] * 6)
        self.assertEqual(all_classes["miou_4"], 1.0)
        self.assertEqual(all_classes["miou_6"], 1.0)
        self.assertEqual(all_classes["overall_accuracy"], 1.0)

    def test_all_floor_prediction_known_confusion_matrix(self):
        gt = np.array([0, 0, 1, 2, 3])
        pred = np.zeros(5, dtype=int)
        result = em.evaluate(gt, pred)
        self.assert_valid_result(result, 5)

        expected = np.array([
            [2, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ])
        np.testing.assert_array_equal(result["cm"], expected)
        self.assertEqual(result["support"], [2, 1, 1, 1, 0, 0])
        self.assertEqual(result["iou"][:4], [0.4, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(result["miou_4"], 0.1)
        self.assertAlmostEqual(result["miou_6"], 0.1)
        self.assertEqual(result["overall_accuracy"], 0.4)
        self.assertEqual(result["accuracy"][:4], [1.0, 0.0, 0.0, 0.0])
        self.assertIsNone(result["accuracy"][4])
        self.assertIsNone(result["accuracy"][5])

    def test_ignore_codes_excluded_and_remain_errors_as_predictions(self):
        gt = np.array([0, 1, 2, 3, 4, 5, 4])
        pred = np.array([0, 4, 5, 3, 0, 1, 4])
        result = em.evaluate(gt, pred)
        self.assert_valid_result(result, 4)

        self.assertEqual(int(result["cm"][0, 0]), 1)
        self.assertEqual(int(result["cm"][1, 4]), 1)
        self.assertEqual(int(result["cm"][2, 5]), 1)
        self.assertEqual(int(result["cm"][3, 3]), 1)
        self.assertEqual(int(result["cm"][4:6].sum()), 0)
        self.assertEqual(result["iou"][:4], [1.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(result["miou_4"], 0.5)
        self.assertAlmostEqual(result["miou_6"], 1.0 / 3.0)
        self.assertEqual(result["overall_accuracy"], 0.5)

    def test_empty_class_has_none_instead_of_nan(self):
        gt = np.array([0, 0, 0])
        result = em.evaluate(gt, gt.copy())
        self.assert_valid_result(result, 3)

        self.assertEqual(result["iou"][0], 1.0)
        for value in result["iou"][1:] + result["accuracy"][1:]:
            self.assertIsNone(value)
        self.assertEqual(result["miou_4"], 1.0)
        self.assertEqual(result["miou_6"], 1.0)

    def test_all_ignored_input_has_zero_metrics(self):
        gt = np.array([4, 5, 4])
        pred = np.array([0, 1, 5])
        result = em.evaluate(gt, pred)
        self.assert_valid_result(result, 0)

        np.testing.assert_array_equal(result["cm"], np.zeros((6, 6), dtype=int))
        self.assertTrue(all(value is None for value in result["iou"]))
        self.assertTrue(all(value is None for value in result["accuracy"]))
        self.assertIsNone(result["miou_4"])
        self.assertIsNone(result["miou_6"])
        self.assertEqual(result["overall_accuracy"], 0.0)

        empty = em.evaluate(np.array([]), np.array([]))
        self.assert_valid_result(empty, 0)
        self.assertEqual(empty["overall_accuracy"], 0.0)

        empty_explicit = em.evaluate([], [])
        self.assert_valid_result(empty_explicit, 0)

    def test_confusion_matrix_rows_are_gt_columns_are_pred(self):
        gt = np.array([0, 1, 2, 5])
        pred = np.array([1, 1, 0, 0])
        cm = em.confusion_matrix(gt, pred)
        self.assertEqual(cm.shape, (6, 6))
        self.assertEqual(int(cm[0, 1]), 1)
        self.assertEqual(int(cm[1, 1]), 1)
        self.assertEqual(int(cm[2, 0]), 1)
        self.assertEqual(int(cm[5, 0]), 1)
        self.assertEqual(int(cm.sum()), 4)

        small = em.confusion_matrix(np.array([0, 1]), np.array([1, 1]), n=2)
        self.assertEqual(small.shape, (2, 2))
        np.testing.assert_array_equal(small, np.array([[0, 1], [0, 1]]))

    def test_invalid_inputs_raise_value_error(self):
        bad_inputs = [
            (np.array([0, 1]), np.array([0])),
            (np.array([[0, 1]]), np.array([[0, 1]])),
            (np.array([0, 6]), np.array([0, 1])),
            (np.array([-1, 1]), np.array([0, 1])),
            (np.array([0, 1.5]), np.array([0, 1])),
            (np.array([0, np.nan]), np.array([0, 1])),
            (np.array([0, 1]), np.array([0, "1"])),
        ]
        for gt, pred in bad_inputs:
            with self.subTest(gt=gt, pred=pred):
                with self.assertRaises(ValueError):
                    em.confusion_matrix(gt, pred)
                with self.assertRaises(ValueError):
                    em.evaluate(gt, pred)


if __name__ == "__main__":
    unittest.main()
