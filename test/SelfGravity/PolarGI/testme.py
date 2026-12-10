#!/usr/bin/env python3
######################################################################################
# Idefix MHD astrophysical code
#
# Source file test/SelfGravity/PolarGI/testme.py
#
# Last modified : 12/2026
#
# Copyright(C) by :
# - Steven Rendon Restrepo <srendon@aip.de> (AIP - 2026)
# and other code contributors
#
# Licensed under CeCILL 2.1 License, see COPYING for more information
######################################################################################

"""

The gravitational instability (GI) test: a self-gravitating power-law
disc with beta cooling and Fargo, ported from the gravitySpectral2D
branch. The full production run (idefix.ini, tstop=160000) is LONG and
is NOT run by the test suite; the suite runs the short smoke variant
(idefix-smoke.ini) that exercises the complete machinery: the
FFTPolarDisk2D body force with the indirect term, the kernel updates
from the mean flow aspect ratio, Fargo, and the cooling source.

@author: srendon
"""

import os
import sys

sys.path.append(os.getenv("IDEFIX_DIR"))

import pytools.idfx_test as tst


def testMe(test):
    # The FFTPolarDisk2D solver requires heFFTe (and therefore MPI at build time)
    test.cmake.append("Idefix_HEFFTE=ON")
    test.configure()
    test.compile()

    # NOTE: idefix.ini is the production GI run (tstop = 160000); only the
    # smoke variant is run by the suite.
    inifiles = ["idefix-smoke.ini"]

    # loop on all the ini files for this test
    for ini in inifiles:
        test.run(inputFile=ini)
        test.standardTest()


test = tst.idfxTest(__file__)

# if no decomposition is specified, use that one
if not test.dec:
    test.dec = [2, 1]

if not test.all:
    if test.check:
        test.standardTest()
    else:
        testMe(test)
else:
    test.noplot = True
    test.single = False
    test.mpi = False
    testMe(test)
    test.mpi = True
    testMe(test)
