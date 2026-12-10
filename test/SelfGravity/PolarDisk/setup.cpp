// ***********************************************************************************
// Idefix MHD astrophysical code
//
// Source file test/SelfGravity/PolarDisk/setup.cpp
//
// Last modified : 12/2026
//
// Copyright(C) by :
// - Steven Rendon Restrepo <srendon@aip.de> (AIP - 2026)
// and other code contributors
//
// Licensed under CeCILL 2.1 License, see COPYING for more information
// ***********************************************************************************

#include "idefix.hpp"
#include "setup.hpp"

// A smooth non-axisymmetric disc for the log-polar spectral solver test.

void ComputeUserVars(DataBlock &data, UserDefVariablesContainer &variables) {
  // Dump the self-gravity body force components for the parity test
  IdefixHostArray3D<real> forceR = variables["forceR"];
  IdefixHostArray3D<real> forcePhi = variables["forcePhi"];
  IdefixArray4D<real> bodyForce = data.gravity->bodyForceVector;
  Kokkos::deep_copy(forceR, Kokkos::subview(bodyForce, IDIR, Kokkos::ALL(),
                                           Kokkos::ALL(), Kokkos::ALL()));
  Kokkos::deep_copy(forcePhi, Kokkos::subview(bodyForce, JDIR, Kokkos::ALL(),
                                             Kokkos::ALL(), Kokkos::ALL()));
}

Setup::Setup(Input &input, Grid &grid, DataBlock &data, Output &output) {
  output.EnrollUserDefVariables(&ComputeUserVars);
}

void Setup::InitFlow(DataBlock &data) {
  IdefixArray4D<real> Vc = data.hydro->Vc;
  IdefixArray1D<real> r = data.x[IDIR];
  IdefixArray1D<real> phi = data.x[JDIR];
  idefix_for("InitDisk", 0, data.np_tot[KDIR], 0, data.np_tot[JDIR],
             0, data.np_tot[IDIR],
    KOKKOS_LAMBDA(int k, int j, int i) {
      const real rr = r(i);
      const real pp = phi(j);
      Vc(RHO, k, j, i) = pow(rr, -1.0)
                         * (1.0 + 0.3*exp(-(rr-3.0)*(rr-3.0)/0.5)*cos(3.0*pp)
                              + 0.1*exp(-(rr-8.0)*(rr-8.0)/1.0)*sin(2.0*pp));
      Vc(VX1, k, j, i) = 0.0;
      Vc(VX2, k, j, i) = 0.0;
    });
}
