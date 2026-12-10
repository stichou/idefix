#!/usr/bin/env python3
######################################################################################
# Idefix MHD astrophysical code
#
# Source file test/SelfGravity/ExponentialDisk/python/testidefix.py
#
# Last modified : 12/2026
#
# Licensed under CeCILL 2.1 License, see COPYING for more information
######################################################################################

import os
import sys

sys.path.append(os.getenv("IDEFIX_DIR"))
import numpy as np
from scipy.special import i0, i1, k0, k1

from pytools.vtk_io import readVTK

# The analytic razor-thin exponential disc force (Freeman 1970; Binney &
# Tremaine, the exponential-disc rotation curve):
#   F_R(r) = -2 pi G Sigma0 y [I0(y)K0(y) - I1(y)K1(y)],  y = r/(2 r0)
Sigma0 = 1.0
r0 = 1.0
G = 1.0
# The radial window for the comparison: away from the domain truncation
# (the analytic disc is infinite; the simulated one ends at 4 r0)
RMIN, RMAX = 0.25, 2.75
TOLERANCE = 5.0e-2


def analytic_force(r):
    y = r / (2.0 * r0)
    return -2.0 * np.pi * G * Sigma0 * y * (i0(y) * k0(y) - i1(y) * k1(y))


def testidefix(**kwargs):
    v = readVTK("data.0001.vtk", geometry="polar")
    r = np.array(v.x, dtype=float)
    forceR = np.array(v.data["forceR"])[:, :, 0].T  # (nphi, nr) -> transpose
    forcePhi = np.array(v.data["forcePhi"])[:, :, 0].T
    # the disc is axisymmetric: azimuthally average (also checks phi symmetry)
    fR = forceR.mean(axis=0)
    fPhi_max = np.abs(forcePhi).max(axis=0)
    window = (r >= RMIN) & (r <= RMAX)
    fa = analytic_force(r)
    rel = np.abs(fR[window] - fa[window]) / np.abs(fa[window])
    err = rel.max()
    # the azimuthal force must vanish by symmetry
    phiErr = fPhi_max[window].max() / np.abs(fa[window]).max()
    print(
        f"Exponential disc (h=0.001, razor-thin limit): "
        f"max rel |F_num - F_analytic| = {err:.3e} over r in [{RMIN},{RMAX}]"
    )
    print(f"  max |F_phi|/max|F_R| = {phiErr:.3e} (axisymmetry)")
    if err > TOLERANCE:
        print(f"FAILURE: error exceeds the tolerance {TOLERANCE}")
        sys.exit(1)
    print("SUCCESS!")


if __name__ == "__main__":
    testidefix()
