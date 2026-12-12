import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry.gmsh_surface import size_controls, triangle_statistics


class GmshSurfaceTests(unittest.TestCase):
    def test_physical_scale_changes_sizes_and_regions_together(self):
        bounds = [1., 2., 3., 5., 8., 9.]
        first = size_controls(bounds, "medium")
        second = size_controls([x * 1000 for x in bounds], "medium")
        self.assertAlmostEqual(second["size_max"], first["size_max"] * 1000)
        np.testing.assert_allclose(second["refinement_regions"], np.array(first["refinement_regions"]) * 1000)

    def test_equilateral_triangle_quality_and_unused_nodes(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [.5, math.sqrt(3)/2, 0.], [10., 10., 10.]])
        result = triangle_statistics(points, np.array([[0, 1, 2]]))
        self.assertAlmostEqual(result["mean_ratio_min"], 1.)
        self.assertAlmostEqual(result["minimum_angle_deg"], 60.)
        self.assertEqual(result["referenced_node_count"], 3)

    def test_shared_edge_size_ratio_uses_both_triangle_areas(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -4., 0.]])
        result = triangle_statistics(points, np.array([[0, 1, 2], [1, 0, 3]]))
        self.assertAlmostEqual(result["adjacent_size_ratio_max"], 2.)
        self.assertEqual(result["boundary_mesh_edges"], 4)

    def test_collapsed_triangle_is_not_accepted_as_good_quality(self):
        result = triangle_statistics(np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]), np.array([[0, 1, 2]]))
        self.assertEqual(result["degenerate_triangle_count"], 1)
        self.assertEqual(result["mean_ratio_min"], 0.)


if __name__ == "__main__":
    unittest.main()
