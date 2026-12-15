"""Check shared binning and node-pressure density using known binary fields."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.visualisation.pressure_histogram import (
    analyze_histograms, parse_bins, read_edges, read_in_situ_histograms, shared_edges, write_edges,
)


class PressureHistogramTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        coordinates = np.array([
            [x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)
        ], dtype="=f4")
        coordinates.tofile(self.directory / "mesh.bin")

    def write_field(self, step, pressures):
        np.asarray(pressures, dtype="=f4").tofile(self.directory / f"snapshot_{step}.bin")

    def test_shared_classes_count_endpoints_and_normalize_by_width(self):
        self.write_field(0, [-1, -0.5, 0, 0, 0.5, 1, 1, 2])
        self.write_field(10, np.zeros(8))
        report = analyze_histograms(self.directory, [0, 10], 0.1, bins=2)
        self.assertEqual(report["node_count"], 8)
        self.assertEqual(report["binning"]["edges"], [-1, 0.5, 2])
        first, second = report["snapshots"]
        self.assertEqual(first["counts"], [4, 4])
        self.assertEqual(first["density"], [1 / 3, 1 / 3])
        self.assertEqual(second["counts"], [8, 0])
        self.assertEqual(second["density"], [2 / 3, 0])
        self.assertEqual(first["density_integral"], 1)
        self.assertEqual(second["density_integral"], 1)
        self.assertEqual(first["time_seconds"], 0.1)
        self.assertAlmostEqual(second["time_seconds"], 1.1)
        # JSON keeps empty classes and integer counts, without NaN placeholders.
        restored = json.loads(json.dumps(report, allow_nan=False))
        self.assertEqual(restored["snapshots"][1]["counts"], [8, 0])

    def test_rice_uses_all_selected_snapshots(self):
        for step in (0, 10, 20):
            self.write_field(step, np.arange(8))
        report = analyze_histograms(self.directory, [0, 10, 20], 0.1)
        self.assertEqual(report["binning"]["sample_count"], 24)
        self.assertEqual(report["binning"]["bin_count"], 6)
        for snapshot in report["snapshots"]:
            self.assertEqual(sum(snapshot["counts"]), 8)
        # Large-case Rice selection does not allocate the pooled pressure data.
        edges = shared_edges(-0.27, 14.193, 3 * 401**3, "rice")
        self.assertEqual(len(edges) - 1, 1157)

    def test_constant_fields_have_positive_width_and_finite_density(self):
        self.write_field(0, np.full(8, 2))
        report = analyze_histograms(self.directory, [0], 0.1)
        self.assertEqual(report["binning"]["bin_count"], 1)
        self.assertEqual(report["binning"]["edges"], [1.5, 2.5])
        self.assertEqual(report["snapshots"][0]["counts"], [8])
        self.assertEqual(report["snapshots"][0]["density"], [1])
        fixed = analyze_histograms(self.directory, [0], 0.1, bins=4)
        self.assertEqual(fixed["binning"]["bin_count"], 4)
        self.assertEqual(fixed["snapshots"][0]["density_integral"], 1)

    def test_all_zero_fields_are_kept(self):
        self.write_field(0, np.zeros(8))
        report = analyze_histograms(self.directory, [0], 0.1)
        self.assertEqual(report["binning"]["edges"], [-0.5, 0.5])
        self.assertEqual(report["snapshots"][0]["counts"], [8])

    def test_invalid_selection_or_time_is_rejected(self):
        for steps in ([], [0, 0], [10, 0], [-1]):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                analyze_histograms(self.directory, steps, 0.1)
        for dt in (0, -1, np.inf, np.nan):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                analyze_histograms(self.directory, [0], dt)

    def test_bin_parameter_is_explicit(self):
        self.assertEqual(parse_bins("rice"), "rice")
        self.assertEqual(parse_bins("500"), 500)
        for value in ("auto", "fd", "1.5", "0", "-1"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                parse_bins(value)

    def test_missing_or_incomplete_pressure_field_is_rejected(self):
        self.write_field(0, np.arange(8))
        with self.assertRaises(FileNotFoundError):
            analyze_histograms(self.directory, [0, 10], 0.1)
        self.write_field(10, np.arange(7))
        with self.assertRaises(ValueError):
            analyze_histograms(self.directory, [0, 10], 0.1)

    def test_exported_edges_reproduce_the_same_counts(self):
        self.write_field(0, [-2.3, -1, -0.5, 0, 0, 0.1, 0.3, 5.2])
        original = analyze_histograms(self.directory, [0], 0.1, bins=7)
        path = self.directory / "edges.txt"
        write_edges(path, original["binning"]["edges"])
        edges = read_edges(path)
        np.testing.assert_array_equal(edges, original["binning"]["edges"])
        reused = analyze_histograms(self.directory, [0], 0.1, edges=edges)
        self.assertEqual(reused["snapshots"], original["snapshots"])

    def test_fixed_edges_keep_outliers_and_share_the_in_situ_representation(self):
        self.write_field(0, [-1.25, -1, -0.2, 0, 0.6, 1, 2, 0])
        edges = [-1, 0, 1]
        report = analyze_histograms(self.directory, [0], 0.1, edges=edges)
        snapshot = report["snapshots"][0]
        self.assertEqual(snapshot["counts"], [2, 4])
        self.assertEqual((snapshot["below"], snapshot["above"]), (1, 1))
        self.assertEqual(snapshot["density_integral"], 0.75)
        row = dict(timestep_index=0, time_seconds=0.1, node_count=8,
                   histogram=dict(counts=[2, 4], below=1, above=1))
        path = self.directory / "statistics_in-situ.json"
        data = {"snapshots": {"histogram_edges": edges, "per_snapshot": [row]}}
        path.write_text(json.dumps(data))
        self.assertEqual(read_in_situ_histograms(path, None)["snapshots"], [snapshot])
        row["histogram"]["above"] = 0
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            read_in_situ_histograms(path, [0])

    def test_invalid_edges_file_is_rejected(self):
        path = self.directory / "edges.txt"
        for contents in ("", "0\n", "0\n0\n", "1\n0\n", "0\ninf\n", "0 1\n"):
            path.write_text(contents)
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                read_edges(path)


if __name__ == "__main__":
    unittest.main()
