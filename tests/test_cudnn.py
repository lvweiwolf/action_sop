"""cuDNN 环境回归测试与 PATH sanitize 单元测试。

运行: uv run pytest
"""
import os
import unittest

from src.common.pytorch_env import sanitize_path_for_torch

sanitize_path_for_torch()

import torch


@unittest.skipUnless(os.name == "nt", "PATH sanitize 仅 Windows 生效")
class PathSanitizeTest(unittest.TestCase):
    """src.common.pytorch_env.sanitize_path_for_torch 行为测试（不依赖 GPU）。"""

    def setUp(self):
        self._orig_path = os.environ.get("PATH", "")

    def tearDown(self):
        os.environ["PATH"] = self._orig_path

    def test_removes_system_cuda_cudnn_dirs(self):
        os.environ["PATH"] = (
            r"C:\Windows\System32;"
            r"D:\Program Files\NVIDIA\CUDNN\v9.23\bin\12.9\x64;"
            r"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"
        )
        sanitize_path_for_torch()
        self.assertIn(r"C:\Windows\System32", os.environ["PATH"])
        self.assertNotIn("cudnn", os.environ["PATH"].lower())
        self.assertNotIn("nvidia gpu computing toolkit", os.environ["PATH"].lower())

    def test_keeps_similar_named_dir(self):
        os.environ["PATH"] = r"C:\bin;D:\tools\my_cudnn_tools"
        sanitize_path_for_torch()
        self.assertIn(r"D:\tools\my_cudnn_tools", os.environ["PATH"])

    def test_empty_path_preserved(self):
        os.environ["PATH"] = ""
        sanitize_path_for_torch()
        self.assertEqual(os.environ["PATH"], "")

    def test_all_blocked_preserves_original(self):
        original = r"D:\Program Files\NVIDIA\CUDNN\v9.23\bin\12.9\x64"
        os.environ["PATH"] = original
        sanitize_path_for_torch()
        self.assertEqual(os.environ["PATH"], original)


class CudnnSmokeTest(unittest.TestCase):
    def test_conv2d_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        x = torch.randn(2, 3, 64, 64, device="cuda")
        w = torch.randn(8, 3, 3, 3, device="cuda")
        y = torch.nn.functional.conv2d(x, w, padding=1)
        self.assertEqual(tuple(y.shape), (2, 8, 64, 64))


if __name__ == "__main__":
    unittest.main()
