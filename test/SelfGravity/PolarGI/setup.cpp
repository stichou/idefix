// ***********************************************************************************
// Idefix MHD astrophysical code
//
// Source file test/SelfGravity/PolarGI/setup.cpp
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

// The gravitational instability (GI) test, ported from the
// gravitySpectral2D branch (test/SelfGravity/BesselKernel): a
// self-gravitating power-law disc with beta cooling and Fargo.
// The self-gravity (direct + indirect forces) is computed by the
// FFTPolarDisk2D solver as a body force; this setup carries only the
// physics: the initial condition, the cooling source term, and the
// Fargo velocity.

real aspect_ratio{-1};
real jump_radius{-1};
real jump_width{-1};
real sigma0{-1};
real sigma_slope{-1};
real beta_cooling_target{-1};
real output_vtk{-1};

// Locally isothermal temperature profile (no disc flaring): cs = h r Omega_K.
// The aspect ratio is passed as an argument: a host global cannot be read
// in device code on CUDA builds (nvcc: identifier undefined in device code).
KOKKOS_INLINE_FUNCTION real cs0(real r, real h) {
  return h*pow(r,-1.5)*r;
}

/* Fargo velocity = Keplerian rotation */
void FargoVelocity(DataBlock &data, IdefixArray2D<real> &Vphi) {
  IdefixArray1D<real> x1 = data.x[IDIR];

  idefix_for("FargoVphi",0,data.np_tot[KDIR], 0,data.np_tot[IDIR],
      KOKKOS_LAMBDA (int k, int i) {
      Vphi(k,i) = 1.0/sqrt(x1(i));
  });
}

// The beta-cooling source term (the self-gravity is handled by the solver):
//   dE/dt = -(P - 0.001 rho T0)/(gamma-1) * Omega_K / beta
// with T0 = 0 (the tip's final form: radiating to zero pressure), and the
// cooling time ramped from 30 to beta_cooling_target over a few inner
// orbits around t0 = 110 t_in.
void MySourceTerm(Hydro *hydro, const real t, const real dtin) {
  auto *data = hydro->data;
  IdefixArray4D<real> Vc = hydro->Vc;  // Main cell-centered primitive variables index
  IdefixArray4D<real> Uc = hydro->Uc;  // Main cell-centered conservative variables
  IdefixArray1D<real> x1 = data->x[IDIR];
  real gamma = hydro->eos->GetGamma();   // the adiabatic index of the energy EOS
  const real xbeg = data->xbeg[IDIR];
  const real omega_in = sqrt(1.0/pow(xbeg,3.0));
  const real t_in = 2.0*M_PI/omega_in;
  const real t_0 = 110.0*t_in;
  const real t_ramp = 3.0*t_in;
  real beta_cooling = 30.0 + 0.5*(1+tanh((t-t_0)/t_ramp))*(beta_cooling_target-30.0);

  idefix_for("MyCoolingSource",
    0, data->np_tot[KDIR], 0, data->np_tot[JDIR], 0, data->np_tot[IDIR],
    KOKKOS_LAMBDA (int k, int j, int i) {
      real R = x1(i);
      real omega_k = pow(R,-1.5);
      /* Beta-cooling */
      Uc(ENG,k,j,i) += -dtin*(Vc(PRS,k,j,i)-0.001*Vc(RHO,k,j,i)*static_cast<real>(0.0))
                       /(gamma-1.0)*omega_k/beta_cooling;
  });
}

void ComputeUserVars(DataBlock &data, UserDefVariablesContainer &variables) {
  // Dump the self-gravity body force components and the Toomre parameter
  IdefixHostArray3D<real> forceR = variables["forceR"];
  IdefixHostArray3D<real> forcePhi = variables["forcePhi"];
  IdefixArray4D<real> bodyForce = data.gravity->bodyForceVector;
  Kokkos::deep_copy(forceR, Kokkos::subview(bodyForce, IDIR, Kokkos::ALL(),
                                           Kokkos::ALL(), Kokkos::ALL()));
  Kokkos::deep_copy(forcePhi, Kokkos::subview(bodyForce, JDIR, Kokkos::ALL(),
                                             Kokkos::ALL(), Kokkos::ALL()));

  IdefixHostArray3D<real> toomre = variables["toomre"];
  DataBlockHost d(data);
  d.SyncFromDevice();
  real gamma = data.hydro->eos->GetGamma();
  for(int k = d.beg[KDIR]; k < d.end[KDIR]; k++) {
    for(int j = d.beg[JDIR]; j < d.end[JDIR]; j++) {
      for(int i = d.beg[IDIR]; i < d.end[IDIR]; i++) {
        real r = d.x[IDIR](i);
        real omega_k = pow(r,-1.5);
        real cs = sqrt(gamma*d.Vc(PRS,k,j,i)/d.Vc(RHO,k,j,i));
        /* Self-gravity contribution */
        toomre(k,j,i) = cs*omega_k/M_PI/d.Vc(RHO,k,j,i);
      }
    }
  }
}

void Setup::InitFlow(DataBlock &data) {
  DataBlockHost d(data);
  d.SyncFromDevice();
  real gamma = data.hydro->eos->GetGamma();

  /* Initialise density: a simple power-law disc */
  for(int k = 0; k < d.np_tot[KDIR]; k++) {
    for(int j = 0; j < d.np_tot[JDIR]; j++) {
      for(int i = 0; i < d.np_tot[IDIR]; i++) {
        real r = d.x[IDIR](i);
        d.Vc(RHO,k,j,i) = sigma0*pow(r, sigma_slope);
        d.Vc(VX1,k,j,i) = 0.0;
        d.Vc(VX2,k,j,i) = 0.0;
        real cs = cs0(r, aspect_ratio);
        d.Vc(PRS,k,j,i) = d.Vc(RHO,k,j,i)*cs*cs/gamma;
      }
    }
  }
  d.SyncToDevice();

  /* Compute the self-gravity forces once at t=0 (through the solver), so
     that the initial azimuthal velocity is at centrifugal equilibrium.
     Without heFFTe the solver cannot exist: fall back to the rotational
     support only (the test requires heFFTe anyway). */
#ifdef WITH_HEFFTE
  data.gravity->selfGravity->SolvePoisson();
  auto *solver = dynamic_cast<SelfGravityPolar2D *>(data.gravity->selfGravity.get());
  IdefixArray3D<real> forceR = solver->GetForceR();
  auto fR_host = Kokkos::create_mirror_view(forceR);
  Kokkos::deep_copy(fR_host, forceR);
#else
  Kokkos::View<real***, Kokkos::HostSpace> fR_host("fR0", d.np_tot[KDIR],
                                                   d.np_tot[JDIR],
                                                   d.np_tot[IDIR]);
#endif

  /* Update velocity profile to be at centrifugal equilibrium */
  for(int k = 0; k < d.np_tot[KDIR]; k++) {
    for(int j = 0; j < d.np_tot[JDIR]; j++) {
      for(int i = 0; i < d.np_tot[IDIR]; i++) {
        real r = d.x[IDIR](i);
        real omega_k = pow(r,-1.5);
        real vk_sqr = pow(omega_k*r,2.0);
        real vphi_sqr = vk_sqr
                      + pow(aspect_ratio, 2.0)*(sigma_slope-1.0)/r
                      - r*fR_host(k,j,i);
        if(vphi_sqr < 0.0) vphi_sqr = vk_sqr;

        d.Vc(VX1,k,j,i) = 0.0;
        d.Vc(VX2,k,j,i) = sqrt(vphi_sqr);

        // add some noise to the radial velocity component to break the
        // axial symmetry and let the instability grow
        d.Vc(VX1,k,j,i) = d.Vc(VX2,k,j,i)*aspect_ratio*0.1*(0.5-idfx::randm());
      }
    }
  }
  d.SyncToDevice();
}

Setup::Setup(Input &input, Grid &grid, DataBlock &data, Output &output) {
  aspect_ratio = input.Get<real>("Setup","aspect_ratio",0);
  jump_radius = input.Get<real>("Setup","jump_radius",0);
  jump_width = input.Get<real>("Setup","jump_width",0);
  sigma0 = input.Get<real>("Setup","sigma0",0);
  sigma_slope = input.Get<real>("Setup","sigma_slope",0);
  beta_cooling_target = input.Get<real>("Setup","beta_cooling",0);
  output_vtk = input.GetOrSet<real>("Output","vtk",0,1.0);

  data.hydro->EnrollUserSourceTerm(&MySourceTerm);
  if(data.haveFargo) {
    data.fargo->EnrollVelocity(&FargoVelocity);
  }
  output.EnrollUserDefVariables(&ComputeUserVars);
}
