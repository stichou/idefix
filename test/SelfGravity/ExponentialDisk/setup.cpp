// ***********************************************************************************
// Idefix MHD astrophysical code
//
// Source file test/SelfGravity/ExponentialDisk/setup.cpp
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

// The exponential disc benchmark of Rendon Restrepo et al. (2026):
// Sigma(r) = Sigma0 exp(-r/r0), compared against the analytic razor-thin
// force (Freeman 1970) in the python analysis.

real Sigma0{1.0};
real r0{1.0};

void ComputeUserVars(DataBlock &data, UserDefVariablesContainer &variables) {
  // Dump the self-gravity body force components for the analysis
  IdefixHostArray3D<real> forceR = variables["forceR"];
  IdefixHostArray3D<real> forcePhi = variables["forcePhi"];
  IdefixArray4D<real> bodyForce = data.gravity->bodyForceVector;
  Kokkos::deep_copy(forceR, Kokkos::subview(bodyForce, IDIR, Kokkos::ALL(),
                                           Kokkos::ALL(), Kokkos::ALL()));
  Kokkos::deep_copy(forcePhi, Kokkos::subview(bodyForce, JDIR, Kokkos::ALL(),
                                             Kokkos::ALL(), Kokkos::ALL()));
}

Setup::Setup(Input &input, Grid &grid, DataBlock &data, Output &output) {
  Sigma0 = input.GetOrSet<real>("Setup", "Sigma0", 0, 1.0);
  r0 = input.GetOrSet<real>("Setup", "r0", 0, 1.0);
  output.EnrollUserDefVariables(&ComputeUserVars);
}

void Setup::InitFlow(DataBlock &data) {
  IdefixArray4D<real> Vc = data.hydro->Vc;
  IdefixArray1D<real> r = data.x[IDIR];
  // locals: host globals cannot be read inside device lambdas on CUDA
  const real sigma0 = Sigma0;
  const real rr0 = r0;
  idefix_for("InitDisk", 0, data.np_tot[KDIR], 0, data.np_tot[JDIR],
             0, data.np_tot[IDIR],
    KOKKOS_LAMBDA(int k, int j, int i) {
      const real rr = r(i);
      Vc(RHO, k, j, i) = sigma0*exp(-rr/rr0);
      Vc(VX1, k, j, i) = 0.0;
      Vc(VX2, k, j, i) = 0.0;
    });
}
