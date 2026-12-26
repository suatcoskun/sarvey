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

"""Console script to append new acquisitions to finished SARvey results."""
import argparse
import datetime
import logging
import os
import sys
import time
from os.path import join

from sarvey import version
from sarvey.config import loadConfiguration
from sarvey.console import showLogoSARvey
from sarvey.incremental import IncrementalUpdate

EXAMPLE = """Example:
  sarvey_update -f config.json                          # add all images which are newer than the time series
  sarvey_update -f config.json -d 2026-12-14            # add only one image
  sarvey_update -f config.json --slc_stack new/slcStack.h5 --phase_series new/phase_series.h5

The results are stored in 'update/<date>_<id>' inside the output_path, the latest one is linked by 'update/latest'.
Exit code 2: at least one image was rejected by the quality control.
"""


def parseDate(value: str):
    """Convert YYYYMMDD or YYYY-MM-DD to YYYY-MM-DD."""
    try:
        return datetime.datetime.strptime(value.replace("-", ""), "%Y%m%d").date().isoformat()
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid date: {value}")


def createParser():
    """Create_parser."""
    parser = argparse.ArgumentParser(
        description="Append new acquisitions to the results of a finished SARvey processing (steps 0 to 4).",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=EXAMPLE)
    parser.add_argument("-f", "--filepath", type=str, required=True, metavar="FILE",
                        help="Path to the config.json file of the finished processing.")
    parser.add_argument("-w", "--workdir", default=None, dest="workdir",
                        help="Working directory (default: current directory).")
    parser.add_argument("-d", "--dates", nargs="+", type=parseDate, default=None,
                        help="Dates to add (default: all images newer than the time series).")
    parser.add_argument("--slc_stack", type=str, default=None, metavar="FILE",
                        help="Stack with the new and at least one previous image (default: slcStack.h5 in input_path).")
    parser.add_argument("--phase_series", type=str, default=None, metavar="FILE",
                        help="Phase linking results with the new and at least one previous image\n"
                             "(default: phase_series.h5 in inverted_path).")
    parser.add_argument("--num_anchors", type=int, default=10,
                        help="Maximum number of latest images to which a new image is connected (default: 10).")
    parser.add_argument("--fix_model", action="store_true", default=False,
                        help="Predict with velocity and DEM error of the finished processing\n"
                             "(default: refit them to the updated time series).")
    parser.add_argument("--aps_max_deviation", type=float, default=2.5,
                        help="Exclude stable points from the APS if they deviate more from the median of their\n"
                             "neighbours, in multiples of the NMAD (default: 2.5, 0: no check).")
    parser.add_argument("--max_noise", type=float, default=1.5,
                        help="Reject image if NMAD of the residuals is larger [rad] (default: 1.5).")
    parser.add_argument("--max_jump_fraction", type=float, default=0.05,
                        help="Reject image if more points differ by more than pi from the prediction (default: 0.05).")
    parser.add_argument("--max_invalid_fraction", type=float, default=0.05,
                        help="Reject image if more points have no data (default: 0.05).")
    parser.add_argument("--version", action="version",
                        version=f"SARvey version {version.__version__} - {version.__versionalias__}, "
                                f"{version.__versiondate__}")
    return parser


def main(iargs=None):
    """Run Main.

    :param iargs:
    """
    args = createParser().parse_args(iargs)
    if args.num_anchors < 1:
        raise SystemExit("--num_anchors must be at least 1.")
    workdir = os.path.abspath(args.workdir or os.path.curdir)

    config = loadConfiguration(path=join(workdir, args.filepath))
    config.general.output_path = join(workdir, config.general.output_path)

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    log_format = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(config.general.logging_level)
    os.makedirs(config.general.logfile_path, exist_ok=True)
    file_handler = logging.FileHandler(
        filename=join(config.general.logfile_path, f"sarvey_update_{time.strftime('%Y-%m-%d-%H-%M-%S')}.log"))
    for handler in (console_handler, file_handler):
        handler.setFormatter(log_format)
        logger.addHandler(handler)

    try:
        showLogoSARvey(logger=logger, step="Incremental update")
        update_obj = IncrementalUpdate(
            config=config, slc_file=args.slc_stack, phase_series_file=args.phase_series, num_anchors=args.num_anchors,
            fix_model=args.fix_model, aps_max_deviation=args.aps_max_deviation,
            max_noise=args.max_noise, max_jump_fraction=args.max_jump_fraction,
            max_invalid_fraction=args.max_invalid_fraction, logger=logger)
        accepted, rejected = update_obj.run(dates=args.dates)
        logger.info(msg=f"{len(accepted)} image(s) added, {len(rejected)} rejected.")
    except Exception:
        logger.exception(msg="Update failed. The previous product stays the latest one.")
        return 1
    finally:
        for handler in (console_handler, file_handler):
            logger.removeHandler(handler)
        file_handler.close()
    return 2 if rejected else 0


if __name__ == "__main__":
    sys.exit(main())
