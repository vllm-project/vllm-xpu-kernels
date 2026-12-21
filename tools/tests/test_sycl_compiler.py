# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLCHAIN = Path(__file__).resolve().parents[2] / "cmake/toolchain.cmake"


class SyclCompilerTest(unittest.TestCase):

    def test_selects_matching_drivers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bin").mkdir()
            for driver in ("icx", "icpx", "dpclang", "dpclang++"):
                (root / "bin" / driver).symlink_to(sys.executable)
            probe = root / "probe.cmake"
            probe.write_text(f'include("{TOOLCHAIN}")\n'
                             'message("${CMAKE_C_COMPILER};'
                             '${CMAKE_CXX_COMPILER}")\n')
            env = dict(os.environ, CMPLR_ROOT=tmp)
            env.pop("XPU_SYCL_COMPILER", None)
            for cc, cxx in (("icx", "icpx"), ("dpclang", "dpclang++")):
                if cc == "dpclang":
                    env["XPU_SYCL_COMPILER"] = cc
                output = subprocess.check_output(["cmake", "-P", str(probe)],
                                                 env=env,
                                                 stderr=subprocess.STDOUT,
                                                 text=True)
                self.assertIn(f"{tmp}/bin/{cc};{tmp}/bin/{cxx}", output)
