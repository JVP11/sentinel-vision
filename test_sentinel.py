import unittest
from unittest.mock import patch, Mock
from sentinel import main

class CameraTests(unittest.TestCase):
    @patch("sentinel.cv2.VideoCapture")
    def test_missing_camera(self,capture):
        capture.return_value.isOpened.return_value = False
        with self.assertRaisesRegex(RuntimeError,"Camera unavailable"):
            main()

    @patch("sentinel.cv2.destroyAllWindows")
    @patch("sentinel.cv2.VideoCapture")
    def test_end_of_stream_releases_camera(self,capture,close):
        camera = capture.return_value
        camera.isOpened.return_value = True
        camera.read.return_value = (False,None)
        main()
        camera.release.assert_called_once()
        close.assert_called_once()

if __name__ == "__main__":
    unittest.main()
