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

"""Incremental module for SARvey: append new acquisitions to a finished time series without reprocessing the stack."""
import datetime
import fcntl
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from glob import glob
from logging import Logger
from os.path import basename, dirname, exists, join
from typing import Optional

import h5py
import numpy as np
from mintpy.utils import readfile
from scipy.spatial import Delaunay, KDTree

from sarvey.filtering import estimateAtmosphericPhaseScreen, simpleInterpolation
from sarvey.ifg_network import IfgNetwork
from sarvey.objects import Points
from sarvey.unwrapping import spatialUnwrapping

FLAG_JUMP = 1  # residual to the prediction is larger than pi, i.e. the ambiguity is not confirmed by the temporal model
FLAG_NO_DATA = 2  # no valid phase in the new acquisition, the prediction is stored instead
FLAG_ANCHOR = 4  # phase differences to the previous acquisitions contradict the existing time series

UPDATE_DIR = "update"


class UpdateRejectedError(Exception):
    """Raised if a new acquisition does not pass the quality control."""

    def __init__(self, *, message: str, report: dict):
        """Init."""
        super().__init__(message)
        self.report = report


def wrap(phase: np.ndarray):
    """Wrap phase to [-pi, pi]."""
    return np.angle(np.exp(1j * phase))


def nmad(values: np.ndarray):
    """Compute the normalized median absolute deviation."""
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def getDelaunayArcs(*, coord_xy: np.ndarray):
    """Compute the unique arcs of the global delaunay triangulation."""
    simplices = Delaunay(points=coord_xy).simplices
    arcs = np.concatenate([simplices[:, [0, 1]], simplices[:, [0, 2]], simplices[:, [1, 2]]])
    return np.unique(np.sort(arcs, axis=1), axis=0)


def alignAnchors(*, phase_new: np.ndarray, phase_anchors: np.ndarray, history: np.ndarray):
    """Combine the phase differences between the new image and several previous images (anchors).

    Only differences between images of the same input stack are used. Hence, the datum of the input stack (e.g. the
    reference of a phase linking mini stack) cancels out.

    Parameters
    ----------
    phase_new: np.ndarray
        wrapped phase of the new image (size: num_points)
    phase_anchors: np.ndarray
        wrapped phase of the anchor images from the same stack as the new image (size: num_points x num_anchors)
    history: np.ndarray
        existing phase time series including APS at the anchor images (size: num_points x num_anchors)

    Returns
    -------
    phase: np.ndarray
        wrapped phase of the new image in the datum of the time series. NaN if no valid observation exists.
        Contains an unknown offset, which is constant for all points.
    coherence: np.ndarray
        consistency of the anchors for each point. Always 1 in case of a single anchor.
    """
    obs = np.exp(1j * (phase_new[:, np.newaxis] - phase_anchors + history))
    valid = np.isfinite(obs)
    obs[~valid] = 0

    # each anchor image has its own spatially constant offset
    for k in range(obs.shape[1] - 2, -1, -1):
        obs[:, k] *= np.exp(-1j * np.angle(np.sum(obs[:, k] * np.conjugate(obs[:, -1]))))

    num_valid = valid.sum(axis=1)
    total = obs.sum(axis=1)
    phase = np.where(num_valid > 0, np.angle(total), np.nan)
    coherence = np.abs(total) / np.maximum(num_valid, 1)
    return phase, coherence


def fitLinearModel(*, phase_ts: np.ndarray, tbase: np.ndarray, pbase: np.ndarray):
    """Fit velocity, DEM error and offset to the time series of all points at once.

    The geometry factor of the DEM error is constant for each point and is absorbed by the parameter.

    Returns
    -------
    param: np.ndarray
        parameters (size: num_points x 3), to be multiplied with [tbase, pbase, 1]
    """
    design_mat = np.stack([tbase, pbase, np.ones_like(tbase)], axis=1).astype(np.float64)
    return np.matmul(phase_ts, np.linalg.pinv(design_mat).T)


def checkStablePoints(*, values: np.ndarray, coord_utm: np.ndarray, mask_stable: np.ndarray, valid: np.ndarray,
                      max_deviation: float = 2.5, num_neighbours: int = 30, max_dist: float = 250.0):
    """Protect the APS of the new image against first-order points which degraded after the finished processing.

    The stable points were selected from the previous images. If one of them changes later, its error is spread to all
    surrounding points by the interpolation. Therefore, stable points are excluded if they deviate from the median of
    the points around them.

    Parameters
    ----------
    values: np.ndarray
        deviation from the linear model in the new image for all points
    coord_utm: np.ndarray
        UTM coordinates of all points
    mask_stable: np.ndarray
        points selected for the estimation of the APS
    valid: np.ndarray
        points with data in the new image
    max_deviation: float
        maximum deviation in multiples of the NMAD of all deviations. Zero disables the check.
    num_neighbours: int
        maximum number of neighbours, including the point itself
    max_dist: float
        maximum distance of the neighbours in [m]

    Returns
    -------
    outlier: np.ndarray
        sign of the deviation for stable points to be excluded, zero for all other points
    """
    outlier = np.zeros(mask_stable.shape, dtype=np.int8)
    idx = np.where(mask_stable & valid)[0]
    if max_deviation == 0 or idx.size == 0:
        return outlier

    idx_valid = np.where(valid)[0]
    dist, neighbours = KDTree(coord_utm[idx_valid]).query(coord_utm[idx], k=min(num_neighbours, idx_valid.size))
    neighbour_values = values[idx_valid][neighbours]
    neighbour_values[dist > max_dist] = np.nan  # the point itself always remains
    diff = values[idx] - np.nanmedian(neighbour_values, axis=1)
    diff -= np.median(diff)
    outlier[idx] = np.where(np.abs(diff) > max(max_deviation * nmad(diff), 0.3), np.sign(diff), 0)
    return outlier


def findDegradedPoints(*, outlier: np.ndarray):
    """Find points which deviate in the same direction in at least three out of five consecutive images.

    Parameters
    ----------
    outlier: np.ndarray
        sign of the deviation of excluded stable points in chronological order (size: num_points x num_images)

    Returns
    -------
    degraded: np.ndarray
        mask of points which should not be used for the APS anymore
    """
    degraded = np.zeros((outlier.shape[0],), dtype=np.bool_)
    for sign in (-1, 1):
        count = np.cumsum(np.pad((outlier == sign).astype(np.int32), ((0, 0), (5, 0))), axis=1)
        degraded |= (count[:, 5:] - count[:, :-5] >= 3).any(axis=1)
    return degraded


def computeVelocity(*, phase_ts: np.ndarray, aps: np.ndarray, tbase: np.ndarray, pbase: np.ndarray,
                    num_base_images: int, mask_ref: np.ndarray, wavelength: float):
    """Compute the velocity including the change of the velocity which was assigned to the APS of new images.

    The APS of a new image is estimated from the deviation from the previous velocity. Hence, it absorbs a smooth
    change of the velocity, which would be part of the velocity if all images were processed together. The trend of
    the APS that arises from the new images is therefore added to the velocity. The time series remains unchanged.

    Parameters
    ----------
    phase_ts: np.ndarray
        displacement phase time series (size: num_points x num_images)
    aps: np.ndarray
        APS (size: num_points x num_images)
    tbase: np.ndarray
        temporal baselines in [years]
    pbase: np.ndarray
        perpendicular baselines in [m]
    num_base_images: int
        number of images of the finished processing
    mask_ref: np.ndarray
        points which define the spatial reference
    wavelength: float
        wavelength in [m]

    Returns
    -------
    vel: np.ndarray
        corrected velocity in [m/year], same sign convention as in sarvey_export
    vel_correction: np.ndarray
        difference to the velocity derived from the time series in [m/year]
    """
    end = num_base_images
    correction = (fitLinearModel(phase_ts=aps, tbase=tbase, pbase=pbase)[:, 0]
                  - fitLinearModel(phase_ts=aps[:, :end], tbase=tbase[:end], pbase=pbase[:end])[:, 0])
    correction -= np.mean(correction[mask_ref])
    vel = fitLinearModel(phase_ts=phase_ts, tbase=tbase, pbase=pbase)[:, 0] + correction
    factor = wavelength / (4 * np.pi)
    return (vel * factor).astype(np.float32), (correction * factor).astype(np.float32)


def readVelocityCorrection(*, file_path: str):
    """Read the velocity correction which belongs to a time series created by sarvey_update.

    Parameters
    ----------
    file_path: str
        path to the time series

    Returns
    -------
    vel_correction: np.ndarray
        velocity correction in [m/year]. None, if the file was not created by sarvey_update.
    """
    state_path = join(dirname(file_path), "update_state.h5")
    if not basename(file_path).endswith("_ts.h5") or not exists(state_path):
        return None
    with h5py.File(state_path, 'r') as f:
        return f["vel_correction"][:]


def checkPreviousImages(*, phase: np.ndarray, tbase: np.ndarray, pbase: np.ndarray, coord_utm: np.ndarray,
                        mask_stable: np.ndarray, max_deviation: float, num_check: int = 10):
    """Apply the check of the stable points to the latest images of the existing time series.

    Parameters
    ----------
    phase: np.ndarray
        phase time series including APS (size: num_points x num_images)
    tbase: np.ndarray
        temporal baselines
    pbase: np.ndarray
        perpendicular baselines
    coord_utm: np.ndarray
        UTM coordinates of the points
    mask_stable: np.ndarray
        points selected for the estimation of the APS
    max_deviation: float
        see checkStablePoints
    num_check: int
        number of latest images to check

    Returns
    -------
    outlier: np.ndarray
        sign of the deviation of stable points to be excluded (size: num_points x num_check)
    """
    param = fitLinearModel(phase_ts=phase, tbase=tbase, pbase=pbase)
    design_mat = np.stack([tbase, pbase, np.ones_like(tbase)])[:, -num_check:]
    residual = phase[:, -num_check:] - np.matmul(param, design_mat)
    valid = np.ones(mask_stable.shape, dtype=np.bool_)
    return np.stack([checkStablePoints(values=values, coord_utm=coord_utm, mask_stable=mask_stable, valid=valid,
                                       max_deviation=max_deviation) for values in residual.T], axis=1)


def estimateNewImage(*, phase: np.ndarray, phase_ts: np.ndarray, aps_first: np.ndarray, tbase: np.ndarray,
                     pbase: np.ndarray, tbase_new: float, pbase_new: float, arcs: np.ndarray, coord_utm: np.ndarray,
                     mask_stable: np.ndarray, mask_ref: np.ndarray, apply_aps_filtering: bool = True,
                     use_moving_points: bool = True, interpolation_method: str = "kriging",
                     unwrapping_method: str = "puma", num_model_images: int = None, num_recent: int = 5,
                     aps_max_deviation: float = 2.5,
                     logger: Logger):
    """Estimate displacement phase and APS of the new image for a fixed set of points.

    Follows the filtering and densification steps, but only for a single image: (1) subtract the phase predicted from
    the existing time series, (2) unwrap in space, (3) estimate the APS from the stable first-order points,
    (4) subtract the APS from the wrapped phase and unwrap again.

    Parameters
    ----------
    phase: np.ndarray
        wrapped phase of the new image in the datum of the time series (size: num_points), NaN for missing data.
    phase_ts: np.ndarray
        displacement phase time series, corrected for APS (size: num_points x num_images)
    aps_first: np.ndarray
        APS of the first image
    tbase: np.ndarray
        temporal baselines in [years]
    pbase: np.ndarray
        perpendicular baselines in [m]
    tbase_new: float
        temporal baseline of the new image
    pbase_new: float
        perpendicular baseline of the new image
    arcs: np.ndarray
        arcs for spatial unwrapping
    coord_utm: np.ndarray
        UTM coordinates of the points
    mask_stable: np.ndarray
        points used for the estimation of the APS
    mask_ref: np.ndarray
        points whose mean defines the spatial reference
    apply_aps_filtering: bool
        same as in filtering step
    use_moving_points: bool
        same as in filtering step
    interpolation_method: str
        same as in filtering step
    unwrapping_method: str
        same as in general settings
    num_model_images: int
        number of images used to fit velocity and DEM error (default: None, i.e. use all images).
    num_recent: int
        number of latest images from which the current deviation from the linear model is derived
    aps_max_deviation: float
        exclusion of stable points from the APS estimation, see checkStablePoints
    logger: Logger
        Logging handler.

    Returns
    -------
    phase_new: np.ndarray
        displacement phase of the new image
    aps_new: np.ndarray
        APS of the new image
    residual: np.ndarray
        difference between observation and prediction
    flag: np.ndarray
        quality flags
    aps_valid: bool
        False if the APS estimation failed
    aps_outlier: np.ndarray
        sign of the deviation of stable points excluded from the APS estimation in this image
    """
    num_points = phase.shape[0]
    valid = np.isfinite(phase)

    end = num_model_images
    param = fitLinearModel(phase_ts=phase_ts[:, :end], tbase=tbase[:end], pbase=pbase[:end])
    linear = np.matmul(param, np.array([tbase_new, pbase_new, 1.0]))
    recent_model = np.matmul(param, np.stack([tbase, pbase, np.ones_like(tbase)])[:, -num_recent:])
    recent = np.median(phase_ts[:, -num_recent:] - recent_model, axis=1)

    def unwrapInSpace(wr_phase: np.ndarray):
        """Unwrap in space relative to the median of the valid points."""
        unw = spatialUnwrapping(num_ifgs=1, num_points=num_points, phase=wr_phase[:, np.newaxis], edges=arcs,
                                method=unwrapping_method, num_cores=1, logger=logger)[:, 0].astype(np.float64)
        return unw - np.median(unw[valid])

    def fillMissing(values: np.ndarray):
        """Use the value of the nearest valid point, so that missing points do not disturb the unwrapping."""
        if valid.all():
            return values
        filled = values.copy()
        filled[~valid] = simpleInterpolation(residuals=values[valid][:, np.newaxis], coord_utm1=coord_utm[valid],
                                             coord_utm2=coord_utm[~valid], interp_method="nearest")[1][:, 0]
        return filled

    wr_res = fillMissing(wrap(phase + aps_first - linear - recent))

    aps_new = np.zeros((num_points,), dtype=np.float32)
    aps_valid = True
    aps_outlier = np.zeros((num_points,), dtype=np.int8)
    if apply_aps_filtering:
        unw_res = unwrapInSpace(wr_res)
        aps_input = unw_res + recent  # deviation from the linear model like in the filtering step
        if not use_moving_points:
            aps_input += linear - aps_first
        aps_outlier = checkStablePoints(values=aps_input, coord_utm=coord_utm, mask_stable=mask_stable, valid=valid,
                                        max_deviation=aps_max_deviation)
        mask = mask_stable & valid & (aps_outlier == 0)
        aps_input = aps_input[mask]
        aps_input = (aps_input - np.median(aps_input))[:, np.newaxis].astype(np.float32)

        if interpolation_method == "kriging":
            aps_new = estimateAtmosphericPhaseScreen(residuals=aps_input, coord_utm1=coord_utm[mask],
                                                     coord_utm2=coord_utm, num_cores=1, logger=logger)[1][:, 0]
        else:
            aps_new = simpleInterpolation(residuals=aps_input, coord_utm1=coord_utm[mask], coord_utm2=coord_utm,
                                          interp_method=interpolation_method)[1][:, 0]
        aps_valid = bool(np.isfinite(aps_new).all() and np.any(aps_new != 0))

    residual = unwrapInSpace(wrap(wr_res - aps_new))

    flag = np.zeros((num_points,), dtype=np.uint8)
    flag[~valid] |= FLAG_NO_DATA
    residual[~valid] = 0
    flag[np.abs(residual) > np.pi] |= FLAG_JUMP

    phase_new = linear + recent + residual

    # keep the spatial reference of the existing time series
    mask = mask_ref & (flag == 0)
    if not mask.any():
        mask = mask_ref
    phase_new -= np.mean(phase_new[mask])
    return (phase_new.astype(np.float32), aps_new.astype(np.float32), residual.astype(np.float32), flag, aps_valid,
            aps_outlier)


def selectPhaseLinkingPoints(*, config, path: str, point_id: np.ndarray):
    """Find points whose phase was taken from the phase linking results in the filtering and densification step.

    Parameters
    ----------
    config: Config
        configuration of the finished processing
    path: str
        path to the results of the finished processing
    point_id: np.ndarray
        ID of the points

    Returns
    -------
    mask: np.ndarray
        True for points with phase from phase linking, False for points with phase from the SLC stack.
    """
    if not config.phase_linking.use_phase_linking_results:
        return np.zeros(point_id.shape, dtype=np.bool_)

    file = join(config.phase_linking.inverted_path, "phase_series.h5")
    mask_img = readfile.read(file, datasetName='temporalCoherence')[0][1, :, :] > config.filtering.coherence_p2
    if config.phase_linking.use_ps:
        mask_img |= readfile.read(config.phase_linking.mask_ps_file, datasetName='mask')[0].astype(np.bool_)
    else:
        mask_img[readfile.read(file, datasetName='shp')[0] <= config.phase_linking.num_siblings] = False
    if config.phase_linking.mask_phase_linking_file is not None:
        mask_img &= readfile.read(config.phase_linking.mask_phase_linking_file, datasetName='mask')[0].astype(np.bool_)
    mask = mask_img.ravel()[point_id]

    if config.general.apply_temporal_unwrapping:
        # first-order points keep their original phase during densification
        file = "p1_ifg_wr.h5" if config.filtering.mask_p2_file is None else "p1_aps.h5"
        with h5py.File(join(path, file), 'r') as f:
            mask &= ~np.isin(point_id, f["point_id"][:])
    return mask


def selectReferencePoints(*, file_unw: str, ifg_net_obj: IfgNetwork, point_id: np.ndarray, num_bins: int = 300):
    """Find the points which define the spatial reference, i.e. the peak of the velocity histogram.

    Reproduces the selection of sarvey.utils.setReferenceToPeakOfHistogram for the finished processing.
    """
    with h5py.File(file_unw, 'r') as f:
        if not np.array_equal(f["point_id"][:], point_id):
            raise ValueError(f"Points in {file_unw} do not fit to the time series.")
        phase = f["phase"][:]
    vel = fitLinearModel(phase_ts=phase, tbase=ifg_net_obj.tbase_ifg, pbase=ifg_net_obj.pbase_ifg)[:, 0]
    hist, bin_edges = np.histogram(vel, bins=10 if vel.shape[0] < 40 else num_bins)
    idx = np.argmax(hist)
    return (vel >= bin_edges[idx]) & (vel < bin_edges[idx + 1])


class InputStack:
    """Read the phase of single images at the selected points from slcStack.h5 or phase_series.h5."""

    def __init__(self, *, file: str, dataset_name: str, dates: list = None):
        """Init.

        Parameters
        ----------
        file: str
            path to file
        dataset_name: str
            'slc' for slcStack.h5 or 'phase' for phase_series.h5
        dates: list
            dates of the images. Only used if the file does not contain the dates.
        """
        self.file = file
        self.dataset_name = dataset_name
        with h5py.File(file, 'r') as f:
            self.shape = f[dataset_name].shape
            if "date" in f:
                dates = [d.decode("utf-8") for d in f["date"][:]]
            self.pbase = f["bperp"][:].astype(np.float64) if "bperp" in f else None
        if dates is None or len(dates) != self.shape[0]:
            raise ValueError(f"Number of dates does not fit to number of images in {file}.")
        self.dates = [datetime.date(int(d[:4]), int(d[4:6]), int(d[6:8])).isoformat()
                      for d in (date.replace("-", "") for date in dates)]

    def readPhase(self, *, date: str, coord_xy: np.ndarray):
        """Read wrapped phase of one image. Missing data is NaN."""
        y0, x0 = coord_xy.min(axis=0)
        y1, x1 = coord_xy.max(axis=0) + 1
        with h5py.File(self.file, 'r') as f:
            img = f[self.dataset_name][self.dates.index(date), y0:y1, x0:x1]
        values = img[coord_xy[:, 0] - y0, coord_xy[:, 1] - x0]
        if self.dataset_name == "slc":
            return np.where(values == 0, np.nan, np.angle(values)).astype(np.float64)
        return values.astype(np.float64)


class IncrementalUpdate:
    """Append new images to the results of a finished processing.

    The results of the finished processing are never modified. Each accepted image creates a new directory
    'update/<date>_<base id>' with a complete product, which is moved into place only after it was written completely.
    """

    def __init__(self, *, config, slc_file: str = None, phase_series_file: str = None, num_anchors: int = 10,
                 fix_model: bool = False, max_noise: float = 1.5, max_jump_fraction: float = 0.05,
                 max_invalid_fraction: float = 0.05, aps_max_deviation: float = 2.5, logger: Logger):
        """Init.

        Parameters
        ----------
        config: Config
            configuration of the finished processing
        slc_file: str
            stack containing the new images and at least one previous image (default: slcStack.h5 in input_path)
        phase_series_file: str
            phase linking results containing the new images (default: phase_series.h5 in inverted_path)
        num_anchors: int
            maximum number of latest images to which the new image is connected
        fix_model: bool
            predict from velocity and DEM error of the finished processing, instead of refitting them to the
            updated time series.
        max_noise: float
            maximum NMAD of the residuals in [rad]
        max_jump_fraction: float
            maximum fraction of points with residuals larger than pi
        max_invalid_fraction: float
            maximum fraction of points with missing data
        aps_max_deviation: float
            exclusion of stable points from the APS estimation, see checkStablePoints
        logger: Logger
            Logging handler.
        """
        self.config = config
        self.logger = logger
        self.path = config.general.output_path
        self.update_path = join(self.path, UPDATE_DIR)
        self.num_anchors = num_anchors
        self.fix_model = fix_model
        self.aps_max_deviation = aps_max_deviation
        self.max_noise = max_noise
        self.max_jump_fraction = max_jump_fraction
        self.max_invalid_fraction = max_invalid_fraction

        self.prefix = f"p2_coh{int(config.filtering.coherence_p2 * 100)}"
        self.slc_stack = InputStack(file=slc_file or join(config.general.input_path, "slcStack.h5"),
                                    dataset_name="slc")
        self.pl_stack = None
        if config.phase_linking.use_phase_linking_results:
            self.pl_stack = InputStack(
                file=phase_series_file or join(config.phase_linking.inverted_path, "phase_series.h5"),
                dataset_name="phase", dates=self.slc_stack.dates)
        self.base_id = self.computeBaseId()

    def computeBaseId(self):
        """Compute an ID of the finished processing. Updates of a previous processing are thereby never continued."""
        sha = hashlib.sha256()
        for name in (f"{self.prefix}_ts.h5", "p1_aps.h5", "ifg_network.h5"):
            with open(join(self.path, name), 'rb') as f:
                while chunk := f.read(2 ** 24):
                    sha.update(chunk)
        return sha.hexdigest()[:8]

    def getCurrentPath(self):
        """Return directory of the latest accepted product."""
        paths = sorted(glob(join(self.update_path, f"[0-9]*_{self.base_id}")))
        return paths[-1] if paths else self.path

    @contextmanager
    def lock(self):
        """Avoid that two updates run at the same time. The lock is released automatically if the process dies."""
        os.makedirs(self.update_path, exist_ok=True)
        with open(join(self.update_path, ".lock"), 'w') as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"Another update is running in {self.update_path}.")
            yield

    def loadState(self):
        """Load the latest accepted product, or the results of the finished processing."""
        path = self.getCurrentPath()
        self.logger.info(msg=f"Continue from {path}")
        point_obj = Points(file_path=join(path, f"{self.prefix}_ts.h5"), logger=self.logger)
        point_obj.open(input_path=self.config.general.input_path)
        if point_obj.ifg_net_obj.dates is None:
            raise ValueError("ifg_network.h5 does not contain dates. Run step 0 again with a recent version.")
        if self.slc_stack.shape[1:] != (point_obj.length, point_obj.width):
            raise ValueError("Image size of the new SLC stack does not fit to the finished processing.")
        if self.pl_stack is not None and self.pl_stack.shape[1:] != (point_obj.length, point_obj.width):
            raise ValueError("Image size of the phase linking results does not fit to the finished processing.")

        if path != self.path:
            with h5py.File(join(path, "update_state.h5"), 'r') as f:
                state = {key: f[key][:] for key in f.keys()}
                state["num_base_images"] = int(f.attrs["num_base_images"])
            with h5py.File(join(path, f"{self.prefix}_aps.h5"), 'r') as f:
                state["aps"] = f["phase"][:]
            return point_obj, state

        state = dict(num_base_images=point_obj.ifg_net_obj.num_images)
        state["aps"] = np.zeros_like(point_obj.phase)
        found = np.zeros((point_obj.num_points,), dtype=np.bool_)
        for file in ("p1_aps.h5", f"{self.prefix}_aps.h5"):
            with h5py.File(join(self.path, file), 'r') as f:
                point_id = f["point_id"][:]
                idx = np.searchsorted(point_id, point_obj.point_id).clip(max=point_id.shape[0] - 1)
                mask = point_id[idx] == point_obj.point_id
                state["aps"][mask] = f["phase"][:][idx[mask]]
                found |= mask
                if file == "p1_aps.h5":
                    state["mask_stable"] = mask
        if not found.all():
            raise ValueError(f"No APS available for {np.sum(~found)} points.")

        state["mask_pl"] = selectPhaseLinkingPoints(config=self.config, path=self.path, point_id=point_obj.point_id)
        state["mask_ref"] = selectReferencePoints(file_unw=join(self.path, f"{self.prefix}_ifg_unw.h5"),
                                                  ifg_net_obj=point_obj.ifg_net_obj, point_id=point_obj.point_id)
        ref_error = np.abs(point_obj.phase[state["mask_ref"]].mean(axis=0)).max()
        if ref_error > 0.1:
            self.logger.warning(msg=f"Reference points could not be reproduced exactly (max. offset {ref_error:.2f} "
                                    f"rad). Velocities of new images may be shifted by a constant.")
        state["flag"] = np.zeros((point_obj.num_points, 0), dtype=np.uint8)
        state["residual"] = np.zeros((point_obj.num_points, 0), dtype=np.float32)
        return point_obj, state

    def computeNewBaselines(self, *, date: str, ifg_net_obj: IfgNetwork):
        """Compute baselines of the new image relative to the datum of the existing network."""
        days = (datetime.date.fromisoformat(date) - datetime.date.fromisoformat(ifg_net_obj.dates[-1])).days
        tbase_new = ifg_net_obj.tbase[-1] + days / 365.25

        if self.slc_stack.pbase is None:
            raise ValueError(f"No perpendicular baselines (bperp) in {self.slc_stack.file}.")
        common = [d for d in ifg_net_obj.dates if d in self.slc_stack.dates]
        diff = np.array([ifg_net_obj.pbase[ifg_net_obj.dates.index(d)]
                         - self.slc_stack.pbase[self.slc_stack.dates.index(d)] for d in common])
        offset = np.median(diff)
        if np.abs(diff - offset).max() > 5:
            raise ValueError("Perpendicular baselines of the new stack contradict the existing network "
                             f"(max. difference: {np.abs(diff - offset).max():.1f} m).")
        return tbase_new, self.slc_stack.pbase[self.slc_stack.dates.index(date)] + offset

    def readObservations(self, *, date: str, point_obj: Points, state: dict):
        """Read the phase of the new image and connect it to the existing time series."""
        dates = point_obj.ifg_net_obj.dates
        history = point_obj.phase.astype(np.float64) + state["aps"] - state["aps"][:, :1]

        sources = [(self.slc_stack, ~state["mask_pl"]), (self.pl_stack, state["mask_pl"])]
        sources = [(stack, mask) for stack, mask in sources if mask.any()]
        for stack, _ in sources:
            if date not in stack.dates:
                raise ValueError(f"{date} is missing in {stack.file}.")

        # use the same anchors for all points. Otherwise, there would be an offset between both types of points.
        anchors = [i for i, d in enumerate(dates) if all(d in stack.dates for stack, _ in sources)][-self.num_anchors:]
        if not anchors:
            raise ValueError("New images have no image in common with the existing time series.")
        if anchors[-1] != len(dates) - 1:
            self.logger.warning(msg=f"Latest image {dates[-1]} is missing in the input stacks.")

        phase = np.full((point_obj.num_points,), np.nan)
        coherence = np.zeros((point_obj.num_points,))
        for stack, mask in sources:
            coord_xy = point_obj.coord_xy[mask]
            phase[mask], coherence[mask] = alignAnchors(
                phase_new=stack.readPhase(date=date, coord_xy=coord_xy),
                phase_anchors=np.stack([stack.readPhase(date=dates[i], coord_xy=coord_xy) for i in anchors], axis=1),
                history=history[mask][:, anchors]
            )
        return phase, coherence, anchors

    def addDate(self, *, date: str):
        """Append one image to the latest accepted product.

        Parameters
        ----------
        date: str
            date of the new image (YYYY-MM-DD)

        Returns
        -------
        report: dict
            quality of the new image. None, if the image is already part of the time series.

        Raises
        ------
        UpdateRejectedError
            the image does not pass the quality control. The previous product stays the latest one.
        """
        start_time = time.time()
        point_obj, state = self.loadState()
        net = point_obj.ifg_net_obj
        if date in net.dates:
            self.logger.info(msg=f"{date} is already part of the time series. Skip.")
            return None
        if date < net.dates[-1]:
            raise ValueError(f"{date} is older than the latest image {net.dates[-1]}. Run the full processing instead.")

        if "aps_outlier" not in state:
            state["aps_outlier"] = checkPreviousImages(
                phase=point_obj.phase + state["aps"] - state["aps"][:, :1], tbase=net.tbase, pbase=net.pbase,
                coord_utm=point_obj.coord_utm, mask_stable=state["mask_stable"], max_deviation=self.aps_max_deviation)
        mask_aps = state["mask_stable"] & ~findDegradedPoints(outlier=state["aps_outlier"])

        tbase_new, pbase_new = self.computeNewBaselines(date=date, ifg_net_obj=net)
        phase, anchor_coherence, anchors = self.readObservations(date=date, point_obj=point_obj, state=state)
        report = dict(date=date, base_id=self.base_id, num_points=int(point_obj.num_points),
                      num_images=int(net.num_images) + 1, pbase=round(float(pbase_new), 2),
                      anchors=[net.dates[i] for i in anchors],
                      invalid_fraction=float(np.mean(~np.isfinite(phase))))
        if report["invalid_fraction"] > self.max_invalid_fraction:
            self.reject(report=report, reasons=[f"{report['invalid_fraction']:.1%} of the points have no data"])

        phase_new, aps_new, residual, flag, aps_valid, aps_outlier = estimateNewImage(
            phase=phase, phase_ts=point_obj.phase, aps_first=state["aps"][:, 0], tbase=net.tbase, pbase=net.pbase,
            tbase_new=tbase_new, pbase_new=pbase_new, arcs=getDelaunayArcs(coord_xy=point_obj.coord_xy),
            coord_utm=point_obj.coord_utm, mask_stable=mask_aps, mask_ref=state["mask_ref"],
            apply_aps_filtering=self.config.filtering.apply_aps_filtering,
            use_moving_points=self.config.filtering.use_moving_points,
            interpolation_method=self.config.filtering.interpolation_method,
            unwrapping_method=self.config.general.spatial_unwrapping_method,
            num_model_images=state["num_base_images"] if self.fix_model else None,
            aps_max_deviation=self.aps_max_deviation, logger=self.logger)
        flag[(anchor_coherence < 0.7) & (flag & FLAG_NO_DATA == 0)] |= FLAG_ANCHOR

        valid = flag & FLAG_NO_DATA == 0
        report.update(noise=nmad(residual[valid]), jump_fraction=float(np.mean(flag & FLAG_JUMP > 0)),
                      anchor_fraction=float(np.mean(flag & FLAG_ANCHOR > 0)), aps_std=float(np.std(aps_new)),
                      num_aps_points=int(np.sum(mask_aps)), num_aps_outliers=int(np.sum(aps_outlier != 0)),
                      num_aps_degraded=int(np.sum(state["mask_stable"] & ~mask_aps)))
        if report["num_aps_points"] < 0.7 * np.sum(state["mask_stable"]):
            self.logger.warning(msg=f"Only {report['num_aps_points']} of {np.sum(state['mask_stable'])} stable points "
                                    f"are left for the estimation of the APS. Run the full processing.")
        reasons = list()
        if report["noise"] > self.max_noise:
            reasons.append(f"noise of {report['noise']:.2f} rad")
        if report["jump_fraction"] > self.max_jump_fraction:
            reasons.append(f"{report['jump_fraction']:.1%} of the points differ by more than pi from the prediction")
        if not aps_valid:
            reasons.append("estimation of the APS failed")
        if reasons:
            self.reject(report=report, reasons=reasons)

        # append the new image
        net.ifg_list = np.concatenate([np.asarray(net.ifg_list), [[i, net.num_images] for i in anchors]])
        net.tbase_ifg = np.append(net.tbase_ifg, tbase_new - net.tbase[anchors])
        net.pbase_ifg = np.append(net.pbase_ifg, pbase_new - net.pbase[anchors])
        net.tbase = np.append(net.tbase, tbase_new)
        net.pbase = np.append(net.pbase, pbase_new)
        net.dates = net.dates + [date]
        net.num_images += 1
        net.num_ifgs = net.ifg_list.shape[0]
        point_obj.phase = np.column_stack([point_obj.phase, phase_new])
        state["aps"] = np.column_stack([state["aps"], aps_new])
        state["flag"] = np.column_stack([state["flag"], flag])
        state["residual"] = np.column_stack([state["residual"], residual])
        state["aps_outlier"] = np.column_stack([state["aps_outlier"], aps_outlier])
        state["velocity"], state["vel_correction"] = computeVelocity(
            phase_ts=point_obj.phase, aps=state["aps"], tbase=net.tbase, pbase=net.pbase,
            num_base_images=state["num_base_images"], mask_ref=state["mask_ref"], wavelength=point_obj.wavelength)
        report["vel_correction_std"] = float(np.std(state["vel_correction"]))

        report["seconds"] = round(time.time() - start_time, 1)
        self.writeProduct(point_obj=point_obj, state=state, report=report)
        self.logger.info(msg=f"Added {date}: noise {report['noise']:.2f} rad, "
                             f"{report['jump_fraction']:.2%} of the points with possible jumps.")
        return report

    def reject(self, *, report: dict, reasons: list):
        """Store the reasons and raise UpdateRejectedError."""
        report["rejected"] = reasons
        with open(join(self.update_path, f"rejected_{report['date'].replace('-', '')}_{self.base_id}.json"), 'w') as f:
            json.dump(report, f, indent=2)
        raise UpdateRejectedError(message=f"{report['date']} rejected: {', '.join(reasons)}.", report=report)

    def writeProduct(self, *, point_obj: Points, state: dict, report: dict):
        """Write a complete product to a temporary directory and move it into place."""
        for path in glob(join(self.update_path, ".tmp_*")):  # left over from an interrupted update
            if os.path.islink(path):
                os.remove(path)
            else:
                shutil.rmtree(path)
        name = f"{report['date'].replace('-', '')}_{self.base_id}"
        tmp_path = join(self.update_path, f".tmp_{name}")
        os.mkdir(tmp_path)

        # files needed to open the product with the other tools
        for file in ("coordinates_utm.h5", "background_map.h5", "config.json"):
            if exists(join(self.path, file)):
                shutil.copyfile(join(self.path, file), join(tmp_path, file))
        point_obj.ifg_net_obj.writeToFile(path=join(tmp_path, "ifg_network.h5"), logger=self.logger)
        point_obj.file_path = join(tmp_path, f"{self.prefix}_ts.h5")
        point_obj.writeToFile()
        phase_ts, point_obj.phase = point_obj.phase, state["aps"]
        point_obj.file_path = join(tmp_path, f"{self.prefix}_aps.h5")
        point_obj.writeToFile()
        point_obj.phase = phase_ts

        with h5py.File(join(tmp_path, "update_state.h5"), 'w') as f:
            f.attrs["num_base_images"] = state["num_base_images"]
            for key in ("mask_stable", "mask_ref", "mask_pl", "flag", "residual", "aps_outlier", "velocity",
                        "vel_correction"):
                f.create_dataset(key, data=state[key])
        with open(join(tmp_path, "report.json"), 'w') as f:
            json.dump(report, f, indent=2)

        for path in glob(join(tmp_path, "*")) + [tmp_path]:
            fd = os.open(path, os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)
        os.rename(tmp_path, join(self.update_path, name))

        # link for convenience, not used to continue the time series
        link = join(self.update_path, "latest")
        tmp_link = join(self.update_path, ".tmp_latest")
        os.symlink(name, tmp_link)
        os.replace(tmp_link, link)

    def run(self, *, dates: Optional[list] = None):
        """Append several images one after another in chronological order.

        Parameters
        ----------
        dates: list
            dates (YYYY-MM-DD) of the new images (default: None, all images newer than the time series).

        Returns
        -------
        accepted: list
            reports of the appended images
        rejected: list
            reports of the rejected images
        """
        accepted, rejected = list(), list()
        with self.lock():
            if dates is None:
                with h5py.File(join(self.getCurrentPath(), "ifg_network.h5"), 'r') as f:
                    last = f["dates"][-1].decode("utf-8")
                dates = [d for d in self.slc_stack.dates if d > last]
            self.logger.info(msg=f"Dates to add: {', '.join(sorted(dates)) or 'none'}")
            for date in sorted(dates):
                try:
                    report = self.addDate(date=date)
                    if report is not None:
                        accepted.append(report)
                except UpdateRejectedError as err:
                    self.logger.error(msg=f"{err} The previous product stays the latest one.")
                    rejected.append(err.report)
        return accepted, rejected
