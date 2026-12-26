#!/usr/bin/env python

# SARvey - A multitemporal InSAR time series tool for the derivation of displacements.
#
# Copyright (C) 2021-2026 Andreas Piter (IPI Hannover, piter@ipi.uni-hannover.de)
#
# This software was developed together with FERN.Lab (fernlab@gfz-potsdam.de) in the context
# of the SAR4Infra project with funds of the German Federal Ministry for Digital and
# Transport and contributions from Landesamt fuer Vermessung und Geoinformation
# Schleswig-Holstein and Landesbetrieb Strassenbau und Verkehr Schleswig-Holstein.
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# Important: This package uses PyMaxFlow. The core of PyMaxflows library is the C++
# implementation by Vladimir Kolmogorov. It is also licensed under the GPL, but it REQUIRES that you
# cite [BOYKOV04] (see LICENSE) in any resulting publication if you use this code for research purposes.
# This requirement extends to SARvey.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License along
# with this program. If not, see <https://www.gnu.org/licenses/>.

"""Tests for appending new images to finished results."""
import datetime
import json
import logging
import os
import shutil
import tempfile
import unittest
from glob import glob
from os.path import join
from types import SimpleNamespace
from unittest import mock

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter

from sarvey.ifg_network import IfgNetwork, SmallTemporalBaselinesNetwork
from sarvey.incremental import FLAG_JUMP, FLAG_NO_DATA, IncrementalUpdate, findDegradedPoints, fitLinearModel, \
    readVelocityCorrection, selectReferencePoints

WAVELENGTH = 0.0555
FACTOR = 4 * np.pi / WAVELENGTH
SHAPE = (100, 100)
NUM_BASE, NUM_NEW = 40, 3


class TestIncremental(unittest.TestCase):
    """Append images to simulated results with known displacement."""

    def setUp(self) -> None:
        """Simulate the results of a finished processing."""
        self.path = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.path)
        self.out = join(self.path, "out")
        os.mkdir(self.out)
        self.logger = logging.getLogger(__name__)

        rng = np.random.default_rng(1)
        num = NUM_BASE + NUM_NEW
        self.dates = [(datetime.date(2024, 1, 1) + datetime.timedelta(12 * i)).isoformat() for i in range(num)]
        self.tbase = 12 * np.arange(num) / 365.25
        self.pbase = rng.normal(0, 60, num)
        self.pbase -= self.pbase[0]

        y, x = np.mgrid[:SHAPE[0], :SHAPE[1]]
        self.bowl = np.exp(-((y - 65) ** 2 + (x - 60) ** 2) / (2 * 12 ** 2))
        self.point_id = np.sort(rng.choice(SHAPE[0] * SHAPE[1], 1200, replace=False))
        self.coord_xy = np.stack(np.unravel_index(self.point_id, SHAPE), axis=1)
        self.points = tuple(self.coord_xy.T)
        slant_range, loc_inc = 850e3, 38.0

        vel = -0.03 * self.bowl
        demerr = rng.normal(0, 5, SHAPE)
        self.defo = FACTOR * (vel * self.tbase[:, None, None]
                              + self.pbase[:, None, None] / (slant_range * np.sin(np.radians(loc_inc))) * demerr)
        aps = np.stack([gaussian_filter(rng.normal(size=SHAPE), 20, mode="wrap") * 60 for _ in range(num)])
        self.aps = aps - aps.mean(axis=(1, 2), keepdims=True)
        self.noise = rng.normal(0, 0.25, (num,) + SHAPE)
        self.phase = self.defo + self.aps + self.noise

        self.slc_file = join(self.path, "slcStack.h5")
        self.writeSlc(self.phase)
        attrs = dict(LENGTH=str(SHAPE[0]), WIDTH=str(SHAPE[1]), FILE_TYPE="geometry", PROCESSOR="isce")
        with h5py.File(join(self.path, "geometryRadar.h5"), 'w') as f:
            for name, value in dict(incidenceAngle=loc_inc, slantRangeDistance=slant_range, height=0.0, latitude=41.0,
                                    longitude=29.0).items():
                f[name] = np.full(SHAPE, value, dtype=np.float32)
            f.attrs.update(attrs)
        with h5py.File(join(self.out, "coordinates_utm.h5"), 'w') as f:
            f["coord_utm"] = np.stack([x * 20.0, 4.5e6 - y * 20.0])
        with h5py.File(join(self.out, "background_map.h5"), 'w') as f:
            f["background_map"] = np.ones(SHAPE)
        with open(join(self.out, "config.json"), 'w') as f:
            f.write("{}")

        net = SmallTemporalBaselinesNetwork()
        net.configure(pbase=self.pbase[:NUM_BASE], tbase=self.tbase[:NUM_BASE] * 365.25, num_link=3,
                      dates=self.dates[:NUM_BASE])
        net.writeToFile(path=join(self.out, "ifg_network.h5"), logger=self.logger)

        self.truth = self.defo[(slice(None),) + self.points].T
        ts = (self.defo + self.noise)[(slice(None),) + self.points].T[:, :NUM_BASE]
        self.ts = ts - ts[:, :1]
        self.stable = np.where(self.bowl[self.points] < 0.02)[0][::5]
        aps_points = self.aps[(slice(None),) + self.points].T[:, :NUM_BASE]
        self.writePoints("p1_aps.h5", aps_points[self.stable], self.stable)
        self.writePoints("p1_ifg_wr.h5", self.ts[self.stable], self.stable)
        self.writePoints("p2_coh80_aps.h5", aps_points)
        self.writeTimeSeries()

        self.config = SimpleNamespace(
            general=SimpleNamespace(input_path=self.path, output_path=self.out, spatial_unwrapping_method="puma",
                                    apply_temporal_unwrapping=True),
            phase_linking=SimpleNamespace(use_phase_linking_results=False, inverted_path=self.path, num_siblings=20,
                                          use_ps=False, mask_ps_file=None, mask_phase_linking_file=None),
            filtering=SimpleNamespace(coherence_p2=0.8, apply_aps_filtering=True, use_moving_points=True,
                                      interpolation_method="kriging", mask_p2_file=None))

    def writeSlc(self, phase: np.ndarray):
        """Write SLC stack."""
        with h5py.File(self.slc_file, 'w') as f:
            f["slc"] = np.exp(1j * phase).astype(np.complex64)
            f["date"] = np.array([d.replace("-", "") for d in self.dates], dtype=np.bytes_)
            f["bperp"] = (self.pbase + 17).astype(np.float32)  # different reference than existing network
            f.attrs.update(dict(LENGTH=str(SHAPE[0]), WIDTH=str(SHAPE[1]), FILE_TYPE="slc", PROCESSOR="isce",
                                WAVELENGTH=str(WAVELENGTH), ORBIT_DIRECTION="ASCENDING"))

    def writePoints(self, name: str, phase: np.ndarray, idx: np.ndarray = slice(None)):
        """Write file in the format of Points."""
        with h5py.File(join(self.out, name), 'w') as f:
            f.attrs["num_points"] = phase.shape[0]
            f["coord_xy"] = self.coord_xy[idx]
            f["point_id"] = self.point_id[idx]
            f["phase"] = phase.astype(np.float32)

    def writeTimeSeries(self):
        """Write time series and unwrapped interferograms relative to the reference points."""
        with h5py.File(join(self.out, "ifg_network.h5"), 'r') as f:
            ifgs = f["ifg_list"][:]
        unw = self.ts[:, ifgs[:, 0]] - self.ts[:, ifgs[:, 1]]
        self.writePoints("p2_coh80_ifg_unw.h5", unw)
        self.ts = self.ts - self.ts[self.selectReference()].mean(axis=0)
        self.writePoints("p2_coh80_ts.h5", self.ts)

    def selectReference(self):
        """Find points at the peak of the velocity histogram."""
        net = IfgNetwork()
        net.open(path=join(self.out, "ifg_network.h5"))
        return selectReferencePoints(file_unw=join(self.out, "p2_coh80_ifg_unw.h5"), ifg_net_obj=net,
                                     point_id=self.point_id)

    def update(self, dates: list = None, **kwargs):
        """Run the update and return time series, flags and reports."""
        obj = IncrementalUpdate(config=self.config, logger=self.logger, **kwargs)
        accepted, rejected = obj.run(dates=dates)
        path = obj.getCurrentPath()
        with h5py.File(join(path, "p2_coh80_ts.h5"), 'r') as f:
            ts = f["phase"][:]
        flag = None
        if path != self.out:
            with h5py.File(join(path, "update_state.h5"), 'r') as f:
                flag = f["flag"][:]
        return ts, flag, accepted, rejected

    def getError(self, ts: np.ndarray, idx: int, truth: np.ndarray = None):
        """Compute error of the displacement phase between image idx and the first image."""
        truth = self.truth if truth is None else truth
        error = ts[:, idx] - (truth[:, idx] - truth[:, 0]) + self.noise[0][self.points]
        return error - np.median(error)

    def testKnownVelocity(self):
        """New images follow the known displacement and the previous images stay unchanged."""
        ts, flag, accepted, rejected = self.update()
        assert [r["date"] for r in accepted] == self.dates[NUM_BASE:] and not rejected
        assert ts.shape == (self.point_id.size, NUM_BASE + NUM_NEW)
        np.testing.assert_array_equal(ts[:, :NUM_BASE], self.ts.astype(np.float32))
        for idx in range(NUM_BASE, NUM_BASE + NUM_NEW):
            error = self.getError(ts, idx)
            assert np.std(error) < 0.4  # simulated noise: 0.25 rad
            assert np.abs(error).max() < np.pi
        assert (flag == 0).all()

        assert os.path.exists(join(self.out, "update", "latest", "config.json"))  # needed by sarvey_export
        with h5py.File(join(self.out, "update", "latest", "ifg_network.h5"), 'r') as f:
            np.testing.assert_allclose(f["pbase"][:], self.pbase, atol=1e-3)
            np.testing.assert_allclose(f["tbase"][:], self.tbase, atol=1e-6)
            ifgs = f["ifg_list"][:]
            np.testing.assert_allclose(f["tbase_ifg"][:], self.tbase[ifgs[:, 1]] - self.tbase[ifgs[:, 0]], atol=1e-6)
            assert f.attrs["num_ifgs"] == ifgs.shape[0]

    def testFixedModelAndInterpolation(self):
        """Other options for the prediction and the APS."""
        self.config.filtering.interpolation_method = "linear"
        ts = self.update(fix_model=True, num_anchors=1)[0]
        assert np.std(self.getError(ts, -1)) < 0.5

    def testDegradedStablePoints(self):
        """Stable points which degrade after the finished processing do not affect their surrounding."""
        bad = self.stable[[10, 60, 110]]
        dist = np.sqrt(((self.coord_xy[:, np.newaxis] - self.coord_xy[bad]) ** 2).sum(axis=2)).min(axis=1)
        near = (dist < 6) & ~np.isin(np.arange(self.point_id.size), bad)
        self.phase[(slice(NUM_BASE, None),) + tuple(self.coord_xy[bad].T)] += 1.5
        self.writeSlc(self.phase)
        bias = dict()
        for max_deviation in (0, 2.5):
            shutil.rmtree(join(self.out, "update"), ignore_errors=True)
            ts, _, accepted, _ = self.update(aps_max_deviation=max_deviation)
            assert len(accepted) == NUM_NEW
            error = np.stack([self.getError(ts, NUM_BASE + i) for i in range(NUM_NEW)])
            bias[max_deviation] = abs(error[:, near].mean())
        assert accepted[0]["num_aps_outliers"] >= 3
        assert bias[2.5] < 0.1 and bias[2.5] < 0.5 * bias[0]

    def testDegradedInHistory(self):
        """Stable points which degraded at the end of the finished processing are not used for new images."""
        self.ts[self.stable[7], -4:] += 1.5
        self.writeTimeSeries()
        accepted = self.update()[2]
        assert accepted[0]["num_aps_degraded"] >= 1
        with h5py.File(join(self.out, "update", "latest", "update_state.h5"), 'r') as f:
            degraded = findDegradedPoints(outlier=f["aps_outlier"][:, :10])
        assert degraded[self.stable[7]] and degraded.sum() < 5

    def testFindDegradedPoints(self):
        """Three out of five consecutive images with the same sign."""
        outlier = np.array([[1, 1, 0, 0, 0, 1], [0, 1, 0, 1, 1, 0], [-1, 0, -1, 0, -1, 0], [1, -1, 1, -1, 0, 0]])
        np.testing.assert_array_equal(findDegradedPoints(outlier=outlier), [False, True, True, False])
        assert not findDegradedPoints(outlier=outlier[:, :1]).any()

    def testVelocityCorrection(self):
        """A smooth change of the velocity is assigned to the APS and has to be returned to the velocity."""
        x = (self.coord_xy[:, 1] - SHAPE[1] / 2) / SHAPE[1]
        ramp = 3.0 * (np.arange(SHAPE[1]) - SHAPE[1] / 2) / SHAPE[1]  # rad, permanent change in the new images
        self.phase[NUM_BASE:] += ramp
        self.writeSlc(self.phase)
        before = self.ts.astype(np.float32)
        ts = self.update()[0]
        np.testing.assert_array_equal(ts[:, :NUM_BASE], before)
        file = join(self.out, "update", "latest", "p2_coh80_ts.h5")
        correction = readVelocityCorrection(file_path=file)
        with h5py.File(join(self.out, "update", "latest", "update_state.h5"), 'r') as f:
            vel = f["velocity"][:]
        truth = np.zeros((self.point_id.size, NUM_BASE + NUM_NEW))
        truth[:, NUM_BASE:] = 3.0 * x[:, np.newaxis]
        truth = fitLinearModel(phase_ts=self.truth + truth, tbase=self.tbase, pbase=self.pbase)[:, 0] / FACTOR
        assert abs(np.polyfit(x, vel - correction - truth, 1)[0]) > 2 * abs(np.polyfit(x, vel - truth, 1)[0])
        assert readVelocityCorrection(file_path=join(self.out, "p2_coh80_ts.h5")) is None

    def testJumpInHistory(self):
        """Points with an unwrapping error in the past stay on their level."""
        jump = np.zeros(self.point_id.size)
        jump[3::20] = 2 * np.pi
        self.ts[:, 25:] += jump[:, np.newaxis]
        self.writeTimeSeries()
        ts = self.update()[0]
        assert np.abs(self.getError(ts, -1) - jump).max() < np.pi

    def testDetectJump(self):
        """Displacement of more than half a cycle since the last image is kept and flagged."""
        step = -9 * self.bowl  # rad
        self.phase[NUM_BASE] += step
        self.writeSlc(self.phase)
        ts, flag, accepted, _ = self.update(dates=[self.dates[NUM_BASE]], max_jump_fraction=0.5)
        step = step[self.points]
        assert np.abs(self.getError(ts, NUM_BASE) - step).max() < np.pi
        detected = flag[:, 0] & FLAG_JUMP > 0
        assert detected[step < -5].all() and not detected[step > -1.5].any()

        shutil.rmtree(join(self.out, "update"))
        _, _, accepted, rejected = self.update(dates=[self.dates[NUM_BASE]])
        assert not accepted and "prediction" in rejected[0]["rejected"][0]

    def testRejectedImage(self):
        """A decorrelated image is not appended and does not affect the next image."""
        self.phase[NUM_BASE] = np.random.default_rng(2).uniform(-np.pi, np.pi, SHAPE)
        self.writeSlc(self.phase)
        ts, _, accepted, rejected = self.update()
        assert [r["date"] for r in rejected] == [self.dates[NUM_BASE]]
        assert [r["date"] for r in accepted] == self.dates[NUM_BASE + 1:]
        assert np.std(self.getError(np.insert(ts, NUM_BASE, 0, axis=1), -1)) < 0.4
        assert len(glob(join(self.out, "update", "rejected_*.json"))) == 1

    def testMissingData(self):
        """Few points without data get the prediction, many points lead to rejection."""
        slc_phase = self.phase.copy()
        self.writeSlc(slc_phase)
        with h5py.File(self.slc_file, 'a') as f:
            for i in self.coord_xy[::50]:
                f["slc"][NUM_BASE, i[0], i[1]] = 0
            f["slc"][NUM_BASE + 1] = 0
        ts, flag, accepted, rejected = self.update(dates=self.dates[NUM_BASE:NUM_BASE + 2])
        assert len(accepted) == 1 and len(rejected) == 1
        np.testing.assert_array_equal(np.where(flag[:, 0] & FLAG_NO_DATA)[0], np.arange(0, self.point_id.size, 50))
        assert np.isfinite(ts).all() and np.abs(self.getError(ts, NUM_BASE)).max() < np.pi

    def testInterruptedUpdate(self):
        """An interrupted update leaves the previous product in place and can be repeated."""
        self.update(dates=[self.dates[NUM_BASE]])
        with mock.patch("sarvey.incremental.os.rename", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.update()
        assert glob(join(self.out, "update", ".tmp_*"))
        assert os.readlink(join(self.out, "update", "latest")).startswith(self.dates[NUM_BASE].replace("-", ""))
        ts, _, accepted, _ = self.update()
        assert len(accepted) == NUM_NEW - 1 and ts.shape[1] == NUM_BASE + NUM_NEW
        assert not glob(join(self.out, "update", ".tmp_*"))

    def testRepeatedAndOldDates(self):
        """Dates are appended only once and only at the end."""
        first = self.update()[0]
        ts, _, accepted, rejected = self.update(dates=[self.dates[NUM_BASE], self.dates[-1]])
        assert not accepted and not rejected
        np.testing.assert_array_equal(ts, first)
        assert self.update()[2] == []

        shutil.rmtree(join(self.out, "update"))
        self.update(dates=[self.dates[NUM_BASE + 1]])
        with self.assertRaises(ValueError):
            self.update(dates=[self.dates[NUM_BASE]])

    def testNewBase(self):
        """Updates of a previous processing are not continued after a full processing."""
        self.update()
        self.ts = self.ts + 0.01
        self.writeTimeSeries()
        with h5py.File(join(self.out, "p1_aps.h5"), 'a') as f:
            f["phase"][0, 0] += 0.01
        obj = IncrementalUpdate(config=self.config, logger=self.logger)
        assert obj.getCurrentPath() == self.out
        assert len(obj.run()[0]) == NUM_NEW

    def testLock(self):
        """Only one update can run at the same time."""
        obj = IncrementalUpdate(config=self.config, logger=self.logger)
        with obj.lock():
            with self.assertRaises(RuntimeError):
                obj.run()

    def testPhaseLinking(self):
        """The datum of each phase linking run differs, but only phase differences within one run are used."""
        rng = np.random.default_rng(3)
        self.config.phase_linking.use_phase_linking_results = True
        is_ds = np.zeros(SHAPE, dtype=np.bool_)
        is_ds[:, 50:] = True
        attrs = dict(LENGTH=str(SHAPE[0]), WIDTH=str(SHAPE[1]), FILE_TYPE="timeseries", PROCESSOR="isce")
        with h5py.File(join(self.path, "phase_series.h5"), 'w') as f:  # used for selection only
            f["phase"] = np.zeros((NUM_BASE,) + SHAPE, dtype=np.float32)
            f["date"] = np.array([d.replace("-", "") for d in self.dates[:NUM_BASE]], dtype=np.bytes_)
            f["temporalCoherence"] = np.stack([np.where(is_ds, 0.9, 0.1)] * 2)
            f["shp"] = np.where(is_ds, 50, 1)
            f.attrs.update(attrs)
        # original phase of DS is useless
        original = self.phase.copy()
        self.phase[:, is_ds] = rng.uniform(-np.pi, np.pi, (self.phase.shape[0], is_ds.sum()))
        self.writeSlc(self.phase)
        # first-order points in the DS area keep the phase from the SLC
        p1 = np.unravel_index(self.point_id[self.stable], SHAPE)
        with h5py.File(self.slc_file, 'a') as f:
            slc = f["slc"][:]
            slc[(slice(None),) + p1] = np.exp(1j * original[(slice(None),) + p1])
            f["slc"][:] = slc

        for idx in range(NUM_BASE, NUM_BASE + NUM_NEW):
            sel = np.arange(idx - 6, idx + 1)
            datum = rng.uniform(-np.pi, np.pi, SHAPE)
            file = join(self.path, f"new_{idx}.h5")
            with h5py.File(file, 'w') as f:
                f["phase"] = np.angle(np.exp(1j * (original[sel] + rng.normal(0, 0.1, (7,) + SHAPE) + datum)))
                f["date"] = np.array([self.dates[i].replace("-", "") for i in sel], dtype=np.bytes_)
            ts, flag, accepted, _ = self.update(dates=[self.dates[idx]], phase_series_file=file)
            assert len(accepted) == 1
            assert np.std(self.getError(ts, idx)) < 0.45
            assert (flag == 0).all()
        with open(join(self.out, "update", "latest", "report.json")) as f:
            assert json.load(f)["anchors"] == self.dates[NUM_BASE + NUM_NEW - 7:NUM_BASE + NUM_NEW - 1]


if __name__ == '__main__':
    unittest.main()
