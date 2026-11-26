import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from my_specfem.io import write_seismogram
from my_specfem.observables import Channel, Seismogram


class IOTests(unittest.TestCase):
    def test_writer_uses_observable_channels(self):
        scalar = Seismogram(
            np.array([0.0]), ("STA01",), (Channel("pressure", "Pa"),), np.array([[[2.5]]])
        )
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.csv"
            write_seismogram(path, scalar)
            self.assertEqual(
                path.read_text(encoding="utf-8").splitlines(),
                ["time_s,station_id,pressure_Pa", "0.0,STA01,2.5"],
            )
