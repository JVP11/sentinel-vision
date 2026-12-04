import unittest
from unittest.mock import patch
import numpy as np
from analyze_video import analyze

class OfflineTests(unittest.TestCase):
    @patch("analyze_video.cv2.VideoCapture")
    def test_synthetic_frames(self, capture):
        frame=np.zeros((64,64,3),dtype=np.uint8)
        capture.return_value.isOpened.return_value=True
        capture.return_value.read.side_effect=[(True,frame.copy()) for _ in range(31)]+[(False,None)]
        report=analyze("synthetic",20)
        self.assertEqual(report["frames"],31)
        self.assertEqual(report["analyzed_frames"],1)
        self.assertEqual(report["motion_frames"],0)
        capture.return_value.release.assert_called_once()
