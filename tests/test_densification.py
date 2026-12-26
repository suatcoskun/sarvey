#!/usr/bin/env python

# SARvey - A multitemporal InSAR time series tool for the derivation of displacements.
#
# Copyright (C) 2021-2024 Andreas Piter (IPI Hannover, piter@ipi.uni-hannover.de)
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

"""Tests for the numerically equivalent, but faster functions used in the densification."""

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.sparse.linalg import lsqr
from scipy.spatial import KDTree

from sarvey.densification import densificationInitializer, launchDensifyNetworkConsistencyCheck
from sarvey.ifg_network import IfgNetwork
from sarvey.unwrapping import findOptimum
from sarvey.utils import invertIfgNetwork, splitDatasetForParallelProcessing


def createNetwork(*, num_images: int, ifg_list: list):
    """Create a network from a list of interferograms."""
    ifg_net_obj = IfgNetwork()
    ifg_net_obj.num_images = num_images
    ifg_net_obj.ifg_list = ifg_list
    ifg_net_obj.num_ifgs = len(ifg_list)
    return ifg_net_obj


class TestDensification(unittest.TestCase):
    """Compare with the reference solutions."""

    def setUp(self) -> None:
        """Define the Class method SetUp."""
        self.rng = np.random.default_rng(0)
        self.logger = logging.getLogger(__name__)

    def compareWithLsqr(self, *, num_images: int, ifg_list: list, ref_idx: int, num_cores: int):
        """Compare the network inversion with a point-wise lsqr solution."""
        ifg_net_obj = createNetwork(num_images=num_images, ifg_list=ifg_list)
        phase = self.rng.normal(0, 5, (20, len(ifg_list)))
        phase_ts = invertIfgNetwork(phase=phase, num_points=20, ifg_net_obj=ifg_net_obj, num_cores=num_cores,
                                    ref_idx=ref_idx, logger=self.logger)
        design_mat = np.delete(ifg_net_obj.getDesignMatrix(), ref_idx, axis=1)
        expected = np.array([lsqr(design_mat, p, atol=1e-13, btol=1e-13)[0] for p in phase])
        np.testing.assert_allclose(np.delete(phase_ts, ref_idx, axis=1), expected, atol=1e-5)
        assert (phase_ts[:, ref_idx] == 0).all()
        assert phase_ts.dtype == np.float32

    def testInvertIfgNetwork(self):
        """Connected network, also with less than ten cores (formerly zero processes)."""
        ifg_list = [(i, i + k) for i in range(12) for k in (1, 2, 3) if i + k < 12]
        for num_cores in (1, 4, 40):
            self.compareWithLsqr(num_images=12, ifg_list=ifg_list, ref_idx=0, num_cores=num_cores)
        self.compareWithLsqr(num_images=12, ifg_list=ifg_list, ref_idx=5, num_cores=1)

    def testInvertIfgNetwork_disconnected(self):
        """Disconnected network yields the minimum norm solution."""
        self.compareWithLsqr(num_images=6, ifg_list=[(0, 1), (1, 2), (0, 2), (3, 4), (4, 5)], ref_idx=0, num_cores=1)

    def testSplitDataset_large(self):
        """More than 32767 samples must not overflow."""
        idx = splitDatasetForParallelProcessing(num_samples=100001, num_cores=2)
        np.testing.assert_array_equal(np.concatenate(idx), np.arange(100001))

    def testDensification_manyPointsPerCore(self):
        """More than 32767 points in one process must not overflow the progress counter."""
        num_points = 32800
        ifg_net_obj = SimpleNamespace(num_ifgs=2, pbase_ifg=np.ones(2), tbase_ifg=np.ones(2))
        point2_obj = SimpleNamespace(
            ifg_net_obj=ifg_net_obj, wavelength=0.055, phase=np.zeros((num_points, 2)),
            coord_utm=self.rng.random((num_points, 2)), slant_range=np.full(num_points, 8e5),
            loc_inc=np.full(num_points, 0.6)
        )
        densificationInitializer(tree_p1=KDTree(self.rng.random((5, 2))), point2_obj=point2_obj,
                                 demod_phase1=np.zeros((5, 2)))
        with patch("sarvey.densification.oneDimSearchTemporalCoherence", return_value=(1., 2., 0.5)):
            gamma = launchDensifyNetworkConsistencyCheck(
                (np.arange(num_points), num_points, 3, 2000, 0.1, 100, 10))[3]
        assert (gamma == 0.5).all()

    def testFindOptimum_severalArcs(self):
        """Averaging the arcs first yields the same coherence as using all residuals."""
        design_mat = self.rng.normal(0, 1, 30).astype(np.float32)
        val_range = np.linspace(-3, 3, 100)
        obs_phase = np.angle(np.exp(1j * (design_mat * 1.2 + self.rng.normal(0, 0.5, (5, 30))))).astype(np.float32)
        opt_val, gamma, pred_phase = findOptimum(obs_phase=obs_phase, design_mat=design_mat, val_range=val_range)
        gamma_all = np.array([np.abs(np.mean(np.exp(1j * (obs_phase - design_mat * v)))) for v in val_range])
        assert opt_val == val_range[np.argmax(gamma_all)]
        np.testing.assert_allclose(gamma, gamma_all.max(), atol=1e-6)


if __name__ == '__main__':
    unittest.main()
