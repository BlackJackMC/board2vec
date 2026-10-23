
import unittest
import numpy as np

from src.whiteboard.perspective import (
    validate_corners,
    rectify_board
)


class TestPerspective(unittest.TestCase):

    def setUp(self):
        self.image = np.zeros(
            (600, 800, 3), dtype=np.uint8
        )

    def test_valid_corners(self):
        corners = [
            [100, 100],
            [700, 100],
            [700, 500],
            [100, 500]
        ]

        self.assertTrue(
            validate_corners(corners, self.image.shape)
        )

    def test_duplicate_corners(self):
        corners = [
            [100, 100],
            [100, 100],
            [700, 500],
            [100, 500]
        ]

        self.assertFalse(
            validate_corners(corners, self.image.shape)
        )

    def test_outside_image(self):
        corners = [
            [-10, 100],
            [700, 100],
            [700, 500],
            [100, 500]
        ]

        self.assertFalse(
            validate_corners(corners, self.image.shape)
        )

    def test_rectification(self):
        corners = [
            [100, 100],
            [700, 100],
            [700, 500],
            [100, 500]
        ]

        result, matrix, size = rectify_board(
            self.image, corners
        )

        self.assertEqual(size, (600, 400))
        self.assertEqual(result.shape[:2], (400, 600))
        self.assertEqual(matrix.shape, (3, 3))


if __name__ == "__main__":
    unittest.main()
