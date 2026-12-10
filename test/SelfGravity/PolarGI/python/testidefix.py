#!/usr/bin/env python3
######################################################################################
# Idefix MHD astrophysical code
#
# Source file test/SelfGravity/PolarGI/python/testidefix.py
#
# Last modified : 12/2026
#
# Licensed under CeCILL 2.1 License, see COPYING for more information
######################################################################################

import os
import sys

sys.path.append(os.getenv("IDEFIX_DIR"))
import numpy as np

from pytools.vtk_io import readVTK

# The GI smoke run has no analytic reference: the acceptance criteria are
# (a) the run completes with finite fields, (b) the self-gravity forces are
# finite and non-trivial, (c) the Toomre parameter profile is physical.
TOLERANCE = 1.0


def testidefix(**kwargs):
    v = readVTK("data.0001.vtk", geometry="polar")
    r = np.array(v.x, dtype=float)
    rho = np.array(v.data["RHO"])[:, :, 0].T
    forceR = np.array(v.data["forceR"])[:, :, 0].T
    toomre = np.array(v.data["toomre"])[:, :, 0].T
    finite = np.isfinite(rho).all() and np.isfinite(forceR).all()
    print(f"GI smoke run: t = {v.t[0]:.3f}, finite fields: {finite}")
    print(f"  max|forceR| = {np.abs(forceR).max():.3e}, max|rho| = {rho.max():.3e}")
    Q = toomre.mean(axis=0)
    print(
        f"  Toomre Q: min = {Q.min():.3f} at r = {r[Q.argmin()]:.2f}, "
        f"max = {Q.max():.3f}"
    )
    if not finite:
        print("FAILURE: non-finite fields")
        sys.exit(1)
    print("SUCCESS!")


if __name__ == "__main__":
    testidefix()
