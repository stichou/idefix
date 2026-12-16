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
#ifdef WITH_HEFFTE  // the FFTPolarDisk2D solver exists only with heFFTe
#include "selfGravityPolar2D.hpp"
#endif

// A smooth non-axisymmetric disc for the log-polar spectral solver test.

void ComputeUserVars(DataBlock &data, UserDefVariablesContainer &variables) {
  // Dump the self-gravity body force components for the parity test
  IdefixHostArray3D<real> forceR = variables["forceR"];
  IdefixHostArray3D<real> forcePhi = variables["forcePhi"];
  IdefixHostArray3D<real> forceIndR = variables["forceIndR"];
  IdefixHostArray3D<real> forceIndPhi = variables["forceIndPhi"];
  IdefixArray4D<real> bodyForce = data.gravity->bodyForceVector;
  Kokkos::deep_copy(forceR, Kokkos::subview(bodyForce, IDIR, Kokkos::ALL(),
                                           Kokkos::ALL(), Kokkos::ALL()));
  Kokkos::deep_copy(forcePhi, Kokkos::subview(bodyForce, JDIR, Kokkos::ALL(),
                                             Kokkos::ALL(), Kokkos::ALL()));
  // The indirect force components need the solver's own arrays: reach the
  // solver through the self-gravity factory type
#ifdef WITH_HEFFTE
  auto *solver = dynamic_cast<SelfGravityPolar2D *>(data.gravity->selfGravity.get());
  if(solver != nullptr && solver->GetForceIndR().size() > 0) {
    Kokkos::deep_copy(forceIndR, solver->GetForceIndR());
    Kokkos::deep_copy(forceIndPhi, solver->GetForceIndPhi());
  } else {
    Kokkos::deep_copy(forceIndR, 0.0);
    Kokkos::deep_copy(forceIndPhi, 0.0);
  }
#else
  Kokkos::deep_copy(forceIndR, 0.0);
  Kokkos::deep_copy(forceIndPhi, 0.0);
#endif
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
                         * (1.0 + 0.05*cos(pp)
                              + 0.3*exp(-(rr-3.0)*(rr-3.0)/0.5)*cos(3.0*pp)
                              + 0.1*exp(-(rr-8.0)*(rr-8.0)/1.0)*sin(2.0*pp));
      Vc(VX1, k, j, i) = 0.0;
      Vc(VX2, k, j, i) = 0.0;
      // cs = 0.2 Omega_K r: the flow aspect ratio (0.2) differs from the
      // input aspectRatio (0.1), so the kernel-update machinery rebuilds.
      const real cs = 0.2*pow(rr, -1.5)*rr;
      Vc(PRS, k, j, i) = Vc(RHO, k, j, i)*cs*cs;
    });
}
