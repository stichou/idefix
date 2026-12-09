// ***********************************************************************************
// Idefix MHD astrophysical code
//
// Source file src/gravity/selfGravityShearingBox2D.cpp
//
// Last modified : 11/2026
//
// Copyright(C) by :
// - Geoffroy Lesur <geoffroy.lesur@univ-grenoble-alpes.fr> (IPAG/UGA/CNRS - 2025)
// - Steven Rendon Restrepo <srendon@aip.de> (AIP - 2026)
// and other code contributors
//
// Licensed under CeCILL 2.1 License, see COPYING for more information
// ***********************************************************************************

#ifdef WITH_HEFFTE

#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "idefix.hpp"
#include "selfGravityShearingBox2D.hpp"

#include "heffteFft.hpp"
#include "dataBlock.hpp"
#include "fluid.hpp"
#include "grid.hpp"

namespace {
// Scaled complementary error function exp(q^2) erfc(q), overflow-safe on device
KOKKOS_INLINE_FUNCTION real ErfcX(real q) {
  if(q*q > 600.0) {
    return (1.0/(q*1.772453850905516027))*(1.0 - 0.5/(q*q));
  }
  return exp(q*q)*erfc(q);
}
}

void SelfGravityShearingBox2D::Init(Input &input, DataBlock *datain) {
  idfx::pushRegion("SelfGravityShearingBox2D::Init");
  this->data = datain;
  Grid *grid = data->mygrid;
  sbS = data->hydro->sbS;
  CheckCompatibility();

  // Work arrays on the active (ghost-free) local domain
  rho = IdefixArray3D<real>("SGSB2D_Density", data->np_int[KDIR],
                                            data->np_int[JDIR],
                                            data->np_int[IDIR]);
  phi = IdefixArray3D<real>("SGSB2D_Phi", data->np_tot[KDIR],
                                        data->np_tot[JDIR],
                                        data->np_tot[IDIR]);
  ghostScratch = IdefixArray3D<real>("SGSB2D_GhostScratch", data->np_tot[KDIR],
                                               data->np_tot[JDIR],
                                               2*data->nghost[IDIR]);

  // Compact pipeline layout (see SolvePoisson): the y-spectral slab and
  // the ky pencils. The pencil is the slab itself when x is already
  // local (no transpose at all).
  const int nx = grid->np_int[IDIR];      // global
  const int ny = grid->np_int[JDIR];      // global (nproc(X2) = 1)
  const int nyh = ny/2 + 1;
  const int nproc = grid->nproc[IDIR];
  const int rank = idfx::prank;
  const int nxLoc = data->np_int[IDIR];
  kyLocal = nyh/nproc + ((rank < nyh % nproc) ? 1 : 0);
  kyOffset = (nyh/nproc)*rank + std::min(rank, nyh % nproc);
  rhoY = IdefixArray3D<complex>("SGSB2D_RhoY", data->np_int[KDIR], nyh, nxLoc);
  if(nproc == 1) {
    rhoX = rhoY;   // the pencil aliases the slab: the x transform runs on it
  } else {
    rhoX = IdefixArray3D<complex>("SGSB2D_RhoX", data->np_int[KDIR], kyLocal,
                                  nx);
  }
  fftY = std::make_unique<LocalFft>(
      std::array<int,3>{nxLoc, ny, data->np_int[KDIR]}, 1, LocalFftKind::R2C);
  fftYinv = std::make_unique<LocalFft>(
      std::array<int,3>{nxLoc, ny, data->np_int[KDIR]}, 1, LocalFftKind::C2R);
  fftX = std::make_unique<LocalFft>(
      std::array<int,3>{nx, kyLocal, data->np_int[KDIR]}, 0, LocalFftKind::C2C);
  if(nproc > 1) {
    transpose = std::make_unique<SpectralTranspose>(
        std::array<int,3>{nx, nyh, data->np_int[KDIR]},
        std::array<int,3>{nxLoc, nyh, data->np_int[KDIR]},
        std::array<int,3>{data->gbeg[IDIR] - data->nghost[IDIR], 0, 0},
        std::array<int,3>{nx, kyLocal, data->np_int[KDIR]},
        std::array<int,3>{0, kyOffset, 0});
  }

  // Kernel parameters
  std::string strKernel = input.GetOrSet<std::string>("SelfGravity","kernel",0,"razor");
  if(strKernel == "razor" || strKernel == "razor-thin") {
    kernelType = RAZOR;
  } else if(strKernel == "bessel") {
    kernelType = BESSEL;
  } else {
    std::stringstream msg;
    msg << "SelfGravityShearingBox2D: Unknown kernel \"" << strKernel << "\". "
        << "Use \"razor\" or \"bessel\".";
    IDEFIX_ERROR(msg);
  }
  scaleHeight = input.Get<real>("SelfGravity","scaleHeight",0);
  if(scaleHeight <= 0.0) {
    IDEFIX_ERROR("SelfGravityShearingBox2D: scaleHeight must be strictly positive.");
  }
  if(kernelType == RAZOR) {
    lambda = input.Get<real>("SelfGravity","lambda",0);
    if(lambda < 0.0) {
      IDEFIX_ERROR("SelfGravityShearingBox2D: lambda must be positive.");
    }
    if(lambda >= scaleHeight) {
      IDEFIX_ERROR("SelfGravityShearingBox2D: lambda must be smaller than the "
                   "disc scale height (scaleHeight).");
    }
  } else {
    eta = input.Get<real>("SelfGravity","eta",0);
    if(eta <= 0.0) {
      IDEFIX_ERROR("SelfGravityShearingBox2D: eta must be strictly positive.");
    }
  }

  #ifdef WITH_MPI
  std::vector<int> mapVars;
  mapVars.push_back(0);
  this->mpi.Init(data->mygrid, mapVars, data->nghost,
                 data->np_int, data->lbound, data->rbound, false);
  #endif

  idfx::popRegion();
}

void SelfGravityShearingBox2D::CheckCompatibility() {
  #if GEOMETRY != CARTESIAN
  IDEFIX_ERROR("SelfGravityShearingBox2D supports CARTESIAN geometry only.");
  #endif
  #if DIMENSIONS != 2
  IDEFIX_ERROR("SelfGravityShearingBox2D requires a two-dimensional setup "
               "(DIMENSIONS = 2).");
  #endif
  Grid *grid = data->mygrid;
  if(!data->hydro->haveShearingBox) {
    IDEFIX_ERROR("SelfGravityShearingBox2D requires the shearing box module: "
                 "define [Hydro] shearingBox in the input file "
                 "(use 0 for a non-shearing setup).");
  }
  if(sbS != 0.0) {
    // A non-zero shear makes the problem shear-periodic in x
    for(int dir = 0; dir < DIMENSIONS; dir++) {
      const bool lOk = (grid->lbound[dir] == periodic || grid->lbound[dir] == shearingbox);
      const bool rOk = (grid->rbound[dir] == periodic || grid->rbound[dir] == shearingbox);
      if(!lOk || !rOk) {
        IDEFIX_ERROR("SelfGravityShearingBox2D requires periodic or shearing box "
                     "boundary conditions in the shearing box plane.");
      }
    }
  } else {
    for(int dir = 0; dir < DIMENSIONS; dir++) {
      if(grid->lbound[dir] != periodic || grid->rbound[dir] != periodic) {
        IDEFIX_ERROR("SelfGravityShearingBox2D requires periodic boundary "
                     "conditions in the shearing box plane.");
      }
    }
  }
  // The compact pipeline performs a local y transform followed by exact
  // spectral shear phases (SAFI): the y direction must be local at all
  // times, and the single pencil transpose gathers x while splitting the
  // ky modes across ranks, so the rank count along X1 is bounded by the
  // number of ky modes.
  if(grid->nproc[JDIR] > 1) {
    IDEFIX_ERROR("SelfGravityShearingBox2D requires no domain decomposition "
                 "along X2: use -dec n 1.");
  }
  const int nyh = grid->np_int[JDIR]/2 + 1;
  if(grid->nproc[IDIR] > nyh) {
    std::stringstream msg;
    msg << "SelfGravityShearingBox2D: the compact pipeline splits the "
        << nyh << " ky modes of the y spectrum across ranks and requires "
        << "nproc(X1) <= " << nyh << " (use -dec n 1 with n <= " << nyh
        << ").";
    IDEFIX_ERROR(msg);
  }
}

void SelfGravityShearingBox2D::ShowConfig() {
  idfx::cout << "SelfGravityShearingBox2D: Using the compact 2D shearing box "
             << "spectral solver (local transforms, SAFI spectral shear "
             << "phases, single pencil transpose)." << std::endl;
  if(kernelType == RAZOR) {
    idfx::cout << "SelfGravityShearingBox2D: razor-thin disc kernel with lambda = "
               << lambda << " (H = " << scaleHeight << ")." << std::endl;
  } else {
    idfx::cout << "SelfGravityShearingBox2D: Bessel kernel with eta = " << eta
               << " (H = " << scaleHeight << ")." << std::endl;
  }
  if(skipSelfGravity > 1) {
    idfx::cout << "SelfGravityShearingBox2D: self-gravity field will be updated every "
               << skipSelfGravity << " cycles." << std::endl;
  }
}

void SelfGravityShearingBox2D::EnforcePeriodic(int dir, BoundarySide side,
                                               IdefixArray3D<real> &array) {
  idfx::pushRegion("SelfGravityShearingBox2D::EnforcePeriodic");

  IdefixArray3D<real> localVar = array;

  const int nxi = data->np_int[IDIR];
  const int nxj = data->np_int[JDIR];
  const int nxk = data->np_int[KDIR];

  const int ighost = data->nghost[IDIR];
  const int jghost = data->nghost[JDIR];
  const int kghost = data->nghost[KDIR];

  const int ibeg = (dir == IDIR) ? side*(ighost+nxi) : 0;
  const int iend = (dir == IDIR) ? ighost + side*(ighost+nxi) : data->np_tot[IDIR];
  const int jbeg = (dir == JDIR) ? side*(jghost+nxj) : 0;
  const int jend = (dir == JDIR) ? jghost + side*(jghost+nxj) : data->np_tot[JDIR];
  const int kbeg = (dir == KDIR) ? side*(kghost+nxk) : 0;
  const int kend = (dir == KDIR) ? kghost + side*(kghost+nxk) : data->np_tot[KDIR];

  // Periodicity across MPI boundaries is already enforced by the Mpi exchanges
  if(data->mygrid->nproc[dir] == 1) {
    idefix_for("SGSB2D_BoundaryPeriodic", kbeg, kend, jbeg, jend, ibeg, iend,
        KOKKOS_LAMBDA (int k, int j, int i) {
            int iref, jref, kref;
            if(dir==IDIR)
              iref = ighost + (i+ighost*(nxi-1))%nxi;
            else
              iref = i;
            if(dir==JDIR)
              jref = jghost + (j+jghost*(nxj-1))%nxj;
            else
              jref = j;
            if(dir==KDIR)
              kref = kghost + (k+kghost*(nxk-1))%nxk;
            else
              kref = k;

            localVar(k,j,i) = localVar(kref,jref,iref);
    });
  }
  idfx::popRegion();
}

void SelfGravityShearingBox2D::EnforceShearingBoxPhi(real t, int dir, BoundarySide side,
                                                      IdefixArray3D<real> &arr) {
  idfx::pushRegion("SelfGravityShearingBox2D::EnforceShearingBoxPhi");
  if(dir != IDIR) {
    IDEFIX_ERROR("Shearing box boundaries can only be applied along the X1 direction");
  }

  IdefixArray3D<real> localVar = arr;

  const int nxi = data->np_int[IDIR];
  const int nxj = data->np_int[JDIR];
  const int ighost = data->nghost[IDIR];
  const int jghost = data->nghost[JDIR];

  const int istart = side*(ighost+nxi);
  const int iend = ighost + side*(ighost+nxi);

  const real Lx = data->mygrid->xend[IDIR] - data->mygrid->xbeg[IDIR];
  const real Ly = data->mygrid->xend[JDIR] - data->mygrid->xbeg[JDIR];
  const real dy = Ly/nxj;

  // Offset of the shear-periodic boundary, following the hydro Boundary module
  const int sign = 2*side-1;
  const real dL = ShearRemap::PositiveMod(sign*sbS*Lx*t, Ly);

  IdefixArray3D<real> scratch = ghostScratch;
  idefix_for("SGSB2D_ShearingBoxPhiCopy", 0, data->np_tot[KDIR], 0, data->np_tot[JDIR],
                                            0, ighost,
      KOKKOS_LAMBDA (int k, int j, int q) {
        scratch(k,j,q) = localVar(k,j,istart+q);
      });
  idefix_for("SGSB2D_ShearingBoxPhi", 0, data->np_tot[KDIR], 0, data->np_tot[JDIR],
                                           istart, iend,
      KOKKOS_LAMBDA (int k, int j, int i) {
        // sample the periodic-filled neighbour state at y_j - dL
        const real pos = j - dL/dy;
        const int j0 = static_cast<int>(Kokkos::floor(pos));
        const real frac = pos - j0;
        const int ja = jghost + (((j0 - jghost) % nxj + nxj) % nxj);
        const int jb = jghost + (((j0+1 - jghost) % nxj + nxj) % nxj);
        const int q = i - istart;
        localVar(k,j,i) = (1.0-frac)*scratch(k,ja,q) + frac*scratch(k,jb,q);
      });
  idfx::popRegion();
}

void SelfGravityShearingBox2D::SetBoundaries(IdefixArray3D<real> &arr) {
  idfx::pushRegion("SelfGravityShearingBox2D::SetBoundaries");

  #ifdef WITH_MPI
  IdefixArray4D<real> arr4D = IdefixArray4D<real> (arr.data(), 1, data->np_tot[KDIR],
                                                    data->np_tot[JDIR],
                                                    data->np_tot[IDIR]);
  #endif

  const real t = data->t;
  const bool haveShear = (sbS != 0.0);
  for(int dir = 0 ; dir < DIMENSIONS ; dir++) {
    #ifdef WITH_MPI
    if(data->mygrid->nproc[dir]>1) {
      switch(dir) {
        case 0:
          this->mpi.ExchangeX1(arr4D);
          break;
        case 1:
          this->mpi.ExchangeX2(arr4D);
          break;
        case 2:
          this->mpi.ExchangeX3(arr4D);
          break;
      }
    }
    #endif

    if(dir == IDIR && haveShear) {
      // Periodicity (or MPI exchange) first, then the shear offset.
      // The shear-periodic condition only applies at the domain edges:
      // internal MPI boundaries are continuous and must not be shifted.
      if(data->mygrid->nproc[dir] == 1) {
        EnforcePeriodic(dir, left, arr);
        EnforcePeriodic(dir, right, arr);
      }
      if(data->lbound[IDIR] != internal) EnforceShearingBoxPhi(t, dir, left, arr);
      if(data->rbound[IDIR] != internal) EnforceShearingBoxPhi(t, dir, right, arr);
    } else {
      EnforcePeriodic(dir, left, arr);
      EnforcePeriodic(dir, right, arr);
    }
  }

  idfx::popRegion();
}

// Compact (SAFI) pipeline:
//   1. pack rho into the local slab (np_int[KDIR], Ny, nx_loc)
//   2. local y-r2c                     -> (nz, Ny/2+1, nx_loc)
//   2b. SAFI unshear: rho_hat(ky) *= exp(+i ky delta(x)) per x-column,
//       while x is still real. delta(x) = ddy*x is the residual shear
//       accumulated since the last completed wrap; the phase is
//       2*pi-periodic in delta, so no wrapping is needed and the shift
//       is exact (this replaces the interpolated remap of the original
//       solver).
//   3. transpose to the ky pencils   -> (nz, ky_loc, Nx)  [the only
//      communication; skipped when x is already local, the pencil
//      aliases the slab]
//   4. local x-c2c (in place)
//   5. kernel multiply: the exact Fourier-space kernel at the sheared
//      in-plane wave number kx_eff = kx - ddy*ky
//   6. local x-inverse (scaled 1/Nx)
//   7. transpose back to the slab      [the only communication]
//   7b. SAFI re-shear: the conjugate phase
//   8. local y-c2r (scaled 1/Ny) -> the packed potential
//   9. unpack and fill the ghost cells
// The composed normalisation 1/(Nx*Ny) matches the scale::full convention
// of the original distributed transform, so the kernels are unchanged.
void SelfGravityShearingBox2D::SolvePoisson() {
  idfx::pushRegion("SelfGravityShearingBox2D::SolvePoisson");
  Kokkos::Timer timer;
  elapsedTime -= timer.seconds();

  Grid *grid = data->mygrid;

  const int nx = grid->np_int[IDIR];      // global
  const int ny = grid->np_int[JDIR];      // global (nproc(X2) = 1)
  const int nyh = ny/2 + 1;
  const int nz = data->np_int[KDIR];
  const int ibeg = data->beg[IDIR];
  const int jbeg = data->beg[JDIR];
  const int kbeg = data->beg[KDIR];

  // --- 1. Pack the active density into the compact slab
  IdefixArray4D<real> Vc = data->hydro->Vc;
  IdefixArray3D<real> rhoC = rho;
  idefix_for("SGSB2D_PackRho", data->beg[KDIR], data->end[KDIR],
                              data->beg[JDIR], data->end[JDIR],
                              data->beg[IDIR], data->end[IDIR],
    KOKKOS_LAMBDA (int k, int j, int i) {
      rhoC(k - kbeg, j - jbeg, i - ibeg) = Vc(RHO, k, j, i);
    });

  // Residual shear slope (time wrapped at the shear period): both the SAFI
  // phase below and the kx shift of the kernel use this slope - the shift
  // slope applied to the field MUST equal the kernel's kx-shift slope
  // (the remap/kernel pairing invariant; see validateShearPairing.py).
  const real Lx = grid->xend[IDIR]-grid->xbeg[IDIR];
  const real Ly = grid->xend[JDIR]-grid->xbeg[JDIR];
  const real ddy = (sbS != 0.0)
                   ? sbS*ShearRemap::WrappedTime(data->t, sbS, Lx, Ly)
                   : 0.0;

  // --- 2. y transform (local)
  fftY->Forward(rho, rhoY);

  // --- 2b. SAFI unshear (exact spectral shift, while x is real)
  if(sbS != 0.0) {
    IdefixArray1D<real> xglob = grid->x[IDIR];
    const int iOffset = data->gbeg[IDIR];  // grid->x is ghost-padded
    IdefixArray3D<complex> rY = rhoY;
    const real TWO_PI_SAFI = 2.0*M_PI;
    idefix_for("SGSB2D_SafiUnshear", 0, nyh, 0, data->np_int[IDIR],
      KOKKOS_LAMBDA (int m, int i) {
        const real ky = TWO_PI_SAFI*m/Ly;
        const real ph = ky*ddy*xglob(iOffset+i);
        const complex w(cos(ph), sin(ph));
        for(int k = 0; k < nz; k++) rY(k,m,i) *= w;
      });
  }

  // --- 3. transpose to the ky pencils (skipped when x is local)
  if(transpose) {
    transpose->Forward(rhoY, rhoX);
  }

  // --- 4. x transform (local, in place)
  fftX->Forward(rhoX, rhoX);

  // --- 5. Kernel multiply: the exact Fourier-space kernel at the sheared
  // in-plane wave number. The pencil owns the full signed kx range and
  // the non-negative ky range (y-r2c); the Hermitian half is left
  // implicit by the c2r.
  {
    IdefixArray3D<complex> rX = rhoX;
    const int kyOff = this->kyOffset;
    const real gravCst = data->gravity->gravCst;
    const real lambdaLoc = this->lambda;
    const real etaLoc = this->eta;
    const real hLoc = this->scaleHeight;
    const KernelType kernelLoc = this->kernelType;
    const real TWO_PI = 2.0*M_PI;
    const real Lx0 = Lx;
    const real Lx1 = Ly;
    idefix_for("SGSB2D_Kernel", 0, nz, 0, kyLocal, 0, nx,
      KOKKOS_LAMBDA (int k, int j, int i) {
        // Global mode numbers: signed kx, non-negative ky
        const int ni = (2*i <= nx) ? i : i - nx;
        const int gj = kyOff + j;
        const real ky = TWO_PI*gj/Lx1;
        const real kx = TWO_PI*ni/Lx0;
        // Sheared in-plane wave number (eq. 3 of Rendon Restrepo &
        // Gressel 2026): the shift slope ddy equals the SAFI phase slope.
        const real kxeff = kx - ddy*ky;
        const real k2 = kxeff*kxeff + ky*ky;
        real kern = 0.0;
        if(k2 > 0.0) {
          const real kmod = sqrt(k2);
          const real inv_k = 1.0/kmod;
          if(kernelLoc == RAZOR) {
            kern = TWO_PI*gravCst*exp(-lambdaLoc*kmod)*inv_k;
          } else {
            kern = TWO_PI*gravCst*inv_k*ErfcX(etaLoc*kmod*hLoc);
          }
        }
        rX(k,j,i) *= (-kern);
      });
  }

  // --- 6. x inverse (local, in place)
  fftX->Backward(rhoX, rhoX, 1.0/nx);

  // --- 7. transpose back to the slab (skipped when x is local)
  if(transpose) {
    transpose->Backward(rhoX, rhoY);
  }

  // --- 7b. SAFI re-shear: the conjugate phase (while x is real)
  if(sbS != 0.0) {
    IdefixArray1D<real> xglob = grid->x[IDIR];
    const int iOffset = data->gbeg[IDIR];  // grid->x is ghost-padded
    IdefixArray3D<complex> rY = rhoY;
    const real TWO_PI_SAFI = 2.0*M_PI;
    idefix_for("SGSB2D_SafiReshear", 0, nyh, 0, data->np_int[IDIR],
      KOKKOS_LAMBDA (int m, int i) {
        const real ky = TWO_PI_SAFI*m/Ly;
        const real ph = ky*ddy*xglob(iOffset+i);
        const complex w(cos(ph), -sin(ph));
        for(int k = 0; k < nz; k++) rY(k,m,i) *= w;
      });
  }

  // --- 8. y inverse (local): the packed potential overwrites the slab
  fftYinv->Backward(rhoY, rho, 1.0/ny);

  // --- 9. Unpack the potential and fill the ghost cells
  IdefixArray3D<real> phiLocal = phi;
  const int ibegPhi = data->beg[IDIR];
  const int jbegPhi = data->beg[JDIR];
  const int kbegPhi = data->beg[KDIR];
  idefix_for("SGSB2D_UnpackPhi", data->beg[KDIR], data->end[KDIR],
                                data->beg[JDIR], data->end[JDIR],
                                data->beg[IDIR], data->end[IDIR],
    KOKKOS_LAMBDA (int k, int j, int i) {
      phiLocal(k, j, i) = rhoC(k - kbegPhi, j - jbegPhi, i - ibegPhi);
    });

  SetBoundaries(phi);

  elapsedTime += timer.seconds();

  idfx::popRegion();
}

void SelfGravityShearingBox2D::AddSelfGravityPotential(IdefixArray3D<real> &phiP) {
  idfx::pushRegion("SelfGravityShearingBox2D::AddSelfGravityPotential");
  // The 2 pi G factor of the kernels is already included in the potential
  IdefixArray3D<real> localPot = phiP;
  IdefixArray3D<real> pot = this->phi;

  idefix_for("SGSB2D_AddSelfGravityPotential", 0, data->np_tot[KDIR],
                                               0, data->np_tot[JDIR],
                                               0, data->np_tot[IDIR],
    KOKKOS_LAMBDA (int k, int j, int i) {
      localPot(k,j,i) += pot(k, j, i);
    });
  idfx::popRegion();
}

void SelfGravityShearingBox2D::EnrollUserDefBoundary(Laplacian::UserDefBoundaryFunc myFunc) {
  (void) myFunc;
  IDEFIX_ERROR("SelfGravityShearingBox2D only supports periodic boundaries; "
               "userdef boundaries are not supported.");
}

#endif // WITH_HEFFTE
