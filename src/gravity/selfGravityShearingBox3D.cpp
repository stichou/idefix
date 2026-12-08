// ***********************************************************************************
// Idefix MHD astrophysical code
//
// Source file src/gravity/selfGravityShearingBox3D.cpp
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

// Implementation of the VGF-HybridBC spectral Poisson solver
// (Rendon Restrepo & Gressel 2026, A&A 706, A65, arXiv:2510.10070),
// for shearing boxes with periodic boundaries in the x-y plane and
// vacuum (free-space) boundary conditions in the vertical direction.
// The y / kx shear shift is ignored at this stage.

#ifdef WITH_HEFFTE

#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "idefix.hpp"
#include "selfGravityShearingBox3D.hpp"
#include "heffteFft.hpp"
#include "dataBlock.hpp"
#include "fluid.hpp"
#include "grid.hpp"

namespace {
// Vertical zero-padding factor required by the VGF-HybridBC method when the
// Green's function is applied spectrally (eq. 14 sampled on the padded kz
// grid): the oscillatory nature of the kernel and the aperiodic convolution
// in z demand quadrupling the vertical domain.
constexpr int VGF_PADDING_SPECTRAL = 4;
// Padding of the analytic-kernel variant: the closed-form real-space Green's
// function is compactly supported in |z| < alpha*Lz, and only lags
// |z| <= Lz-dz occur in the convolution, so the doubled grid is exact.
constexpr int VGF_PADDING_ANALYTIC = 2;
}  // namespace

void SelfGravityShearingBox3D::Init(Input &input, DataBlock *datain) {
  idfx::pushRegion("SelfGravityShearingBox3D::Init");
  this->data = datain;
  Grid *grid = data->mygrid;
  sbS = data->hydro->sbS;
  CheckCompatibility();

  // Two equivalent formulations of the VGF-HybridBC Green's function:
  // - "spectral": eq. 14 of Rendon Restrepo & Gressel 2026, sampled at the
  //   discrete kz modes of the quadrupled grid (historical behaviour).
  // - "analytic": the free-space kernel
  //     g_k(z) = -exp(-k|z|)/(2k)   (k > 0),   g_0(z) = |z|/2,
  //   sampled on the doubled (2Nz) grid and applied in Fourier space through
  //   its exact closed-form z-DFT (see SolvePoisson). This computes the
  //   composite midpoint rule for the box-restricted integral
  //   4 pi G int_a^b g_k(z-z') rho(z') dz' - accurate to 2nd order on its
  //   own. Two corrections raise it to clean 4th order (see
  //   test/SelfGravity/validateVerticalSolver.py):
  //   - the kink correction +h_z^2/12 * 4 pi G * rho (the slope kink of g_k
  //     at d = 0; mode-independent, applied once in real space);
  //   - the Euler-Maclaurin boundary correction h_z^2/24 * 4 pi G *
  //     [f'(b) - f'(a)] with f = g_k*rho, per mode, from inside-the-box
  //     3-cell quadratic edge stencils.
  std::string strKernel = input.GetOrSet<std::string>("SelfGravity","kernel",0,"spectral");
  if(strKernel == "spectral") {
    useAnalyticKernel = false;
    vgfPadding = VGF_PADDING_SPECTRAL;
  } else if(strKernel == "analytic") {
    useAnalyticKernel = true;
    vgfPadding = VGF_PADDING_ANALYTIC;
  } else {
    std::stringstream msg;
    msg << "SelfGravityShearingBox3D: unknown [SelfGravity] kernel \"" << strKernel
        << "\". Use \"spectral\" or \"analytic\".";
    IDEFIX_ERROR(msg);
  }

  // FFT pipeline: "padded" (historical, one distributed transform of the
  // vertically padded grid) or "compact" (SAFI pipeline on the unpadded
  // grid, with a single compact pencil transpose; all FFT stages local).
  std::string strPipeline = input.GetOrSet<std::string>("SelfGravity","pipeline",0,"padded");
  if(strPipeline == "padded") {
    useCompactPipeline = false;
    if(grid->nproc[KDIR] > 1) {
      IDEFIX_ERROR("SelfGravityShearingBox3D: the padded pipeline requires no "
                   "domain decomposition along X3 (its packing and padding "
                   "need the global column locally): use -dec n m 1, or the "
                   "compact pipeline.");
    }
  } else if(strPipeline == "compact") {
    useCompactPipeline = true;
    if(grid->nproc[JDIR] > 1) {
      IDEFIX_ERROR("SelfGravityShearingBox3D: the compact pipeline requires no domain "
                   "decomposition along X2: use -dec n 1 1.");
    }
  } else {
    std::stringstream msg;
    msg << "SelfGravityShearingBox3D: unknown [SelfGravity] pipeline \"" << strPipeline
        << "\". Use \"padded\" or \"compact\".";
    IDEFIX_ERROR(msg);
  }

  if(useCompactPipeline) {
    // Compact pipeline: pencil layouts make every transform stage local.
    // The layout follows the input decomposition (only nproc(X2) = 1 is
    // required): the transposes gather what the next transform needs.
    //   P1 (x-transform stage): full x. Either the input slab itself
    //     (nproc(X1) = 1: no transpose at all, P1 aliases the slab) or the
    //     output of the first transpose, slicing (ky, kz) across ranks.
    //   P2 (z-transform stage): full z. Either P1 (when it already owns the
    //     full column) or the output of a second transpose, slicing (kx, ky)
    //     across ranks - a space with nx*(Ny/2+1) entries, so any rank
    //     count fits. The second transpose writes/reads the compact
    //     (nz-extent) data directly at the head of the padded P2 buffer.
    const int nx = grid->np_int[IDIR];      // global
    const int ny = grid->np_int[JDIR];      // global (nproc(X2) = 1)
    const int nzGlob = grid->np_int[KDIR];  // global
    const int nyh = ny/2 + 1;
    const int nprocX = grid->nproc[IDIR];
    const int nprocZ = grid->nproc[KDIR];
    const int nproc = nprocX*nprocZ;        // total ranks of the solver
    const int rank = idfx::prank;
    const int nxLoc = data->np_int[IDIR];
    const int nzLoc = data->np_int[KDIR];
    const int xOff = data->gbeg[IDIR] - data->nghost[IDIR];
    const int zOff = data->gbeg[KDIR] - data->nghost[KDIR];
    // Even split of n cells among np parts: part i owns size/offset
    auto splitSize = [](int n, int part, int nparts) {
      return n/nparts + ((part < n % nparts) ? 1 : 0);
    };
    auto splitOffset = [](int n, int part, int nparts) {
      return (n/nparts)*part + std::min(part, n % nparts);
    };

    if(nprocX == 1) {
      // z-slab input: x (and ky) already full, P1 is the slab itself
      kyLocal = nyh; kyOffset = 0;
      zLocal = nzLoc; zOffset = zOff;
    } else if(nproc <= nyh) {
      // x-split input, few ranks: the first transpose gathers x (and z if
      // decomposed); P1 splits ky only and owns the full z column
      kyLocal = splitSize(nyh, rank, nproc);
      kyOffset = splitOffset(nyh, rank, nproc);
      zLocal = nzGlob; zOffset = 0;
    } else {
      // x-split input, many ranks: P1 slices the (ky, kz) space. Find the
      // pencil factorisation: the largest divisor of the rank count
      // satisfying the extent limits.
      int nKy1 = 0;
      for(int d = std::min(nyh, nproc); d >= 1; d--) {
        if(nproc % d == 0 && nproc/d <= nzGlob) { nKy1 = d; break; }
      }
      if(nKy1 == 0) {
        std::stringstream msg;
        msg << "SelfGravityShearingBox3D: the compact pipeline cannot split "
            << nproc << " ranks into the (" << nyh << " ky modes x " << nzGlob
            << " z planes) pencil space; reduce the rank count or increase "
               "the grid.";
        IDEFIX_ERROR(msg);
      }
      const int nKz1 = nproc/nKy1;
      kyLocal = splitSize(nyh, rank % nKy1, nKy1);
      kyOffset = splitOffset(nyh, rank % nKy1, nKy1);
      zLocal = splitSize(nzGlob, rank / nKy1, nKz1);
      zOffset = splitOffset(nzGlob, rank / nKy1, nKz1);
    }

    if(zLocal == nzGlob) {
      // P1 owns the full column: P2 = P1, no second transpose
      x2Local = nx; x2Offset = 0;
      ky2Local = kyLocal; ky2Offset = kyOffset;
    } else {
      // P2 slices the (kx, ky) space: any rank count fits
      int nKx2 = 0;
      for(int d = std::min(nx, nproc); d >= 1; d--) {
        if(nproc % d == 0 && nproc/d <= nyh) { nKx2 = d; break; }
      }
      if(nKx2 == 0) {
        std::stringstream msg;
        msg << "SelfGravityShearingBox3D: the compact pipeline cannot split "
            << nproc << " ranks into the (" << nx << " kx modes x " << nyh
            << " ky modes) pencil space; reduce the rank count or increase "
               "the grid.";
        IDEFIX_ERROR(msg);
      }
      const int nKy2 = nproc/nKx2;
      x2Local = splitSize(nx, rank % nKx2, nKx2);
      x2Offset = splitOffset(nx, rank % nKx2, nKx2);
      ky2Local = splitSize(nyh, rank / nKx2, nKy2);
      ky2Offset = splitOffset(nyh, rank / nKx2, nKy2);
    }

    if(nprocZ > 1 && nzLoc == 1) {
      IDEFIX_WARNING("SelfGravityShearingBox3D: the compact pipeline runs with "
                     "a single active z plane per rank (nproc(X3) = Nz); the "
                     "solution is correct to roundoff but not bitwise "
                     "reproducible across decompositions at this extreme; "
                     "prefer nproc(X3) <= Nz/2 for bitwise reproducibility.");
    }
    rhoCompact = IdefixArray3D<real>("SGSB3C_Rho", nzLoc, ny, nxLoc);
    rhoY = IdefixArray3D<complex>("SGSB3C_RhoY", nzLoc, nyh, nxLoc);
    rhoX = IdefixArray3D<complex>("SGSB3C_RhoX", zLocal, kyLocal, nx);
    rhoXP = IdefixArray3D<complex>("SGSB3C_RhoXP", vgfPadding*nzGlob, ky2Local,
                                   x2Local);
    emEdge = IdefixArray3D<complex>("SGSB3C_EmEdge", 4, ky2Local, x2Local);
    fftY = std::make_unique<LocalFft>(std::array<int,3>{nxLoc, ny, nzLoc}, 1,
                                       LocalFftKind::R2C);
    fftYinv = std::make_unique<LocalFft>(std::array<int,3>{nxLoc, ny, nzLoc}, 1,
                                         LocalFftKind::C2R);
    fftX = std::make_unique<LocalFft>(std::array<int,3>{nx, kyLocal, zLocal}, 0,
                                       LocalFftKind::C2C);
    fftZ = std::make_unique<LocalFft>(std::array<int,3>{x2Local, ky2Local,
                                       vgfPadding*nzGlob}, 2, LocalFftKind::C2C);
    if(nprocX > 1) {
      // First transpose: gather x (and z if decomposed) into P1. The input
      // boxes follow the actual domain decomposition, z-offset included.
      transpose = std::make_unique<SpectralTranspose>(
          std::array<int,3>{nx, nyh, nzGlob},
          std::array<int,3>{nxLoc, nyh, nzLoc},
          std::array<int,3>{xOff, 0, zOff},
          std::array<int,3>{nx, kyLocal, zLocal},
          std::array<int,3>{0, kyOffset, zOffset});
    }
    if(zLocal != nzGlob) {
      // Second transpose P1 -> P2 (compact z extent, written into the head
      // of the padded P2 buffer)
      transpose2 = std::make_unique<SpectralTranspose>(
          std::array<int,3>{nx, nyh, nzGlob},
          std::array<int,3>{nx, kyLocal, zLocal},
          std::array<int,3>{0, kyOffset, zOffset},
          std::array<int,3>{x2Local, ky2Local, nzGlob},
          std::array<int,3>{x2Offset, ky2Offset, 0});
    }
  }

  phi = IdefixArray3D<real>("SGSB3D_Phi", data->np_tot[KDIR],
                                        data->np_tot[JDIR],
                                        data->np_tot[IDIR]);
  ghostScratch = IdefixArray3D<real>("SGSB3D_GhostScratch", data->np_tot[KDIR],
                                               data->np_tot[JDIR],
                                               2*data->nghost[IDIR]);

  if(!useCompactPipeline) {
    // Work arrays of the padded pipeline on the active (ghost-free) local
    // domain, vertically padded
    rho = IdefixArray3D<real>("SGSB3D_Density", vgfPadding*data->np_int[KDIR],
                                              data->np_int[JDIR],
                                              data->np_int[IDIR]);
    phiPacked = IdefixArray3D<real>("SGSB3D_Potential", vgfPadding*data->np_int[KDIR],
                                                   data->np_int[JDIR],
                                                   data->np_int[IDIR]);
    remapScratch = IdefixArray3D<real>("SGSB3D_Remap", vgfPadding*data->np_int[KDIR],
                                                   data->np_int[JDIR],
                                                   data->np_int[IDIR]);

    // Global and local descriptions of the padded FFT domain (i,j,k order)
    worldSize = {grid->np_int[IDIR], grid->np_int[JDIR], grid->np_int[KDIR]};
    worldSizePad = {grid->np_int[IDIR], grid->np_int[JDIR],
                    vgfPadding*grid->np_int[KDIR]};
    std::array<int,3> localSize = {data->np_int[IDIR], data->np_int[JDIR],
                                    vgfPadding*data->np_int[KDIR]};
    std::array<int,3> localOffset = {data->gbeg[IDIR] - data->nghost[IDIR],
                                     data->gbeg[JDIR] - data->nghost[JDIR],
                                     0};

    // r2c along z: heFFTe transforms the r2c direction first, so the FFT runs
    // z -> y -> x. With the x/y directions already local (recommended -dec), the
    // z and y transforms are transpose-free and the complex output is
    // distributed in x-pencils, leaving a single reshape per transform (the
    // x-pencil gather). The complex spectrum is halved along z.
    fft = std::make_unique<HeffteFft>(worldSizePad, localSize, localOffset, 2);

    outLow = fft->getOutboxLow();
    outSize = fft->getOutboxSize();
    rhoF = IdefixArray3D<complex>("SGSB3D_rhoHat", outSize[2],
                                                outSize[1],
                                                outSize[0]);
    phiF = IdefixArray3D<complex>("SGSB3D_phiHat", outSize[2],
                                                outSize[1],
                                                outSize[0]);
  }

  #ifdef WITH_MPI
  std::vector<int> mapVars;
  mapVars.push_back(0);
  this->mpi.Init(data->mygrid, mapVars, data->nghost,
                 data->np_int, data->lbound, data->rbound, false);
  #endif

  idfx::popRegion();
}

void SelfGravityShearingBox3D::CheckCompatibility() {
  #if GEOMETRY != CARTESIAN
  IDEFIX_ERROR("SelfGravityShearingBox3D supports CARTESIAN geometry only.");
  #endif
  #if DIMENSIONS != 3
  IDEFIX_ERROR("SelfGravityShearingBox3D requires a three-dimensional setup "
               "(DIMENSIONS = 3).");
  #endif
  Grid *grid = data->mygrid;
  if(!data->hydro->haveShearingBox) {
    IDEFIX_ERROR("SelfGravityShearingBox3D requires the shearing box module: "
                 "define [Hydro] shearingBox in the input file "
                 "(use 0 for a non-shearing setup).");
  }
  if(sbS != 0.0) {
    // A non-zero shear makes the problem shear-periodic in x
    for(int dir = IDIR; dir <= JDIR; dir++) {
      const bool lOk = (grid->lbound[dir] == periodic || grid->lbound[dir] == shearingbox);
      const bool rOk = (grid->rbound[dir] == periodic || grid->rbound[dir] == shearingbox);
      if(!lOk || !rOk) {
        IDEFIX_ERROR("SelfGravityShearingBox3D requires periodic or shearing box "
                     "boundary conditions in the shearing box plane (X1 and X2).");
      }
    }
    if(grid->nproc[JDIR] > 1) {
      IDEFIX_ERROR("SelfGravityShearingBox3D with a non-zero shear requires no domain "
                   "decomposition along X2: use -dec n 1 1.");
    }
  } else {
    for(int dir = IDIR; dir <= JDIR; dir++) {
      if(grid->lbound[dir] != periodic || grid->rbound[dir] != periodic) {
        IDEFIX_ERROR("SelfGravityShearingBox3D requires periodic boundary "
                     "conditions in the shearing box plane (X1 and X2).");
      }
    }
  }
  if(grid->lbound[KDIR] == periodic || grid->rbound[KDIR] == periodic) {
    IDEFIX_ERROR("SelfGravityShearingBox3D imposes vacuum boundary conditions "
                 "in the vertical direction; fully periodic setups should use "
                 "the FFT solver instead.");
  }
  // Note: the X3 decomposition is checked after the pipeline is parsed (the
  // compact pipeline supports it, the padded pipeline does not).
}

void SelfGravityShearingBox3D::ShowConfig() {
  idfx::cout << "SelfGravityShearingBox3D: Using the VGF-HybridBC spectral solver "
             << "(vacuum vertical BCs, vertical padding x"
             << vgfPadding << ", alpha = " << alpha << ", kernel = "
             << (useAnalyticKernel ? "analytic" : "spectral")
             << (useCompactPipeline ? ", pipeline = compact" : "") << ")." << std::endl;
  if(skipSelfGravity > 1) {
    idfx::cout << "SelfGravityShearingBox3D: self-gravity field will be updated every "
               << skipSelfGravity << " cycles." << std::endl;
  }
}

void SelfGravityShearingBox3D::EnforcePeriodic(int dir, BoundarySide side,
                                               IdefixArray3D<real> &array) {
  idfx::pushRegion("SelfGravityShearingBox3D::EnforcePeriodic");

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
    idefix_for("SGSB3D_BoundaryPeriodic", kbeg, kend, jbeg, jend, ibeg, iend,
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

void SelfGravityShearingBox3D::ExtrapolateVerticalGhost(IdefixArray3D<real> &arr) {
  idfx::pushRegion("SelfGravityShearingBox3D::ExtrapolateVerticalGhost");

  // The linear extrapolation implements the vacuum (free-space) vertical
  // boundary condition of the VGF closure, which only applies at the GLOBAL
  // top/bottom of the domain. MPI-internal z boundaries are continuous:
  // their ghosts are filled by the exchange in SetBoundaries, and must NOT
  // be extrapolated. With nproc(X3) == 1 both flags are always set and the
  // behaviour is identical to the historical unconditional extrapolation.
  const bool extrapolateDown = (data->lbound[KDIR] != internal);
  const bool extrapolateUp = (data->rbound[KDIR] != internal);

  IdefixArray3D<real> localVar = arr;
  const int kbeg = data->beg[KDIR];
  const int kend = data->end[KDIR] - 1;
  const int kghost = data->nghost[KDIR];

  idefix_for("SGSB3D_VerticalGhost", 0, data->np_tot[JDIR], 0, data->np_tot[IDIR],
      KOKKOS_LAMBDA (int j, int i) {
        if(extrapolateDown) {
          const real gradDown = localVar(kbeg+1,j,i) - localVar(kbeg,j,i);
          for(int m = 1; m <= kghost; m++) {
            localVar(kbeg-m,j,i) = localVar(kbeg,j,i) - m*gradDown;
          }
        }
        if(extrapolateUp) {
          const real gradUp = localVar(kend,j,i) - localVar(kend-1,j,i);
          for(int m = 1; m <= kghost; m++) {
            localVar(kend+m,j,i) = localVar(kend,j,i) + m*gradUp;
          }
        }
      });
  idfx::popRegion();
}

void SelfGravityShearingBox3D::EnforceShearingBoxPhi(real t, int dir, BoundarySide side,
                                                      IdefixArray3D<real> &arr) {
  idfx::pushRegion("SelfGravityShearingBox3D::EnforceShearingBoxPhi");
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
  idefix_for("SGSB3D_ShearingBoxPhiCopy", 0, data->np_tot[KDIR], 0, data->np_tot[JDIR],
                                            0, ighost,
      KOKKOS_LAMBDA (int k, int j, int q) {
        scratch(k,j,q) = localVar(k,j,istart+q);
      });
  idefix_for("SGSB3D_ShearingBoxPhi", 0, data->np_tot[KDIR], 0, data->np_tot[JDIR],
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

void SelfGravityShearingBox3D::SetBoundaries(IdefixArray3D<real> &arr) {
  idfx::pushRegion("SelfGravityShearingBox3D::SetBoundaries");

  #ifdef WITH_MPI
  IdefixArray4D<real> arr4D = IdefixArray4D<real> (arr.data(), 1, data->np_tot[KDIR],
                                                    data->np_tot[JDIR],
                                                    data->np_tot[IDIR]);
  #endif

  const real t = data->t;
  const bool haveShear = (sbS != 0.0);
  for(int dir = IDIR; dir <= JDIR; dir++) {
    #ifdef WITH_MPI
    if(data->mygrid->nproc[dir]>1) {
      switch(dir) {
        case 0:
          this->mpi.ExchangeX1(arr4D);
          break;
        case 1:
          this->mpi.ExchangeX2(arr4D);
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

  // Vertical direction: exchange the ghosts between z-neighbours first
  // (MPI-internal boundaries are continuous: the neighbour's active cells,
  // not an extrapolation, must fill the ghosts), then extrapolate to the
  // vacuum far-field at the global box edges only (ExtrapolateVerticalGhost
  // is side-conditional). Same ordering as the in-plane boundaries above:
  // exchange first, boundary condition at the domain edges last.
  #ifdef WITH_MPI
  if(data->mygrid->nproc[KDIR] > 1) {
    this->mpi.ExchangeX3(arr4D);
  }
  #endif

  ExtrapolateVerticalGhost(arr);

  idfx::popRegion();
}


// Compact (SAFI) pipeline:
//   1. pack rho into the compact slab (nz, ny, nxLoc)
//   2. local y-r2c                -> (nz, ny/2+1, nxLoc)
//   2b. SAFI unshear: exact spectral shift of each x-column by the residual
//       shear delta(x) = ddy*x (phase exp(+i ky delta) on the y-spectrum,
//       while x is still real); replaces the interpolated remap of the
//       padded pipeline
//   3. transpose to ky-pencils   -> (nz, kyLoc, nx)   [the only communication]
//   4. local x-c2c (in place)
//   5. pad z (zeros above the active planes)
//   6. local z-c2c (in place)    -> (vgfPadding*nz, kyLoc, nx)
//   7. pointwise Green's function (closed form, no transform of the kernel)
//   8. local z-inverse (scaled 1/(vgfPadding*nz))
//   9. truncate to the active planes
//  10. local x-inverse (scaled 1/nx)
//  11. transpose back to the slab [the only communication]
//  11b. SAFI re-shear: conjugate phase of the unshear
//  12. local y-c2r (scaled 1/ny)
//  13. unpack the potential and fill the ghost cells
// The composed normalisation 1/(nx*ny*vgfPadding*nz) matches the scale::full
// convention of the padded pipeline, so the Green's function (defined with
// respect to the unscaled forward transform) is unchanged.
void SelfGravityShearingBox3D::SolvePoissonCompact() {
  idfx::pushRegion("SelfGravityShearingBox3D::SolvePoissonCompact");
  Grid *grid = data->mygrid;

  const int nx = grid->np_int[IDIR];
  const int ny = grid->np_int[JDIR];
  const int nz = data->np_int[KDIR];       // local z extent
  const int nzGlob = grid->np_int[KDIR];   // global z extent
  const int nzPad = vgfPadding*nzGlob;
  const int nyh = ny/2 + 1;
  const int ibeg = data->beg[IDIR];
  const int jbeg = data->beg[JDIR];
  const int kbeg = data->beg[KDIR];

  // --- 1. Pack the active density into the compact slab
  IdefixArray4D<real> Vc = data->hydro->Vc;
  IdefixArray3D<real> rhoC = rhoCompact;
  idefix_for("SGSB3C_PackRho", 0, nz,
                              data->beg[JDIR], data->end[JDIR],
                              data->beg[IDIR], data->end[IDIR],
    KOKKOS_LAMBDA (int k, int j, int i) {
      rhoC(k, j - jbeg, i - ibeg) = Vc(RHO, k + kbeg, j, i);
    });

  // Residual shear slope (time wrapped at the shear period, as in the
  // linear remap of the padded pipeline; see ShearRemap::ShiftAlongJ). Both
  // the SAFI phase below and the kx shift of the kernel use this slope: the
  // shift slope applied to the field MUST equal the kernel's kx-shift slope.
  const real Lx = grid->xend[IDIR]-grid->xbeg[IDIR];
  const real Ly = grid->xend[JDIR]-grid->xbeg[JDIR];
  const real ddy = (sbS != 0.0)
                   ? sbS*ShearRemap::WrappedTime(data->t, sbS, Lx, Ly)
                   : 0.0;

  // --- 2. y transform (local)
  fftY->Forward(rhoCompact, rhoY);

  // --- SAFI unshear (step 2 of the compact pipeline): exact spectral
  // shift of each x-column along y by the residual shear delta(x) =
  // ddy*x, applied as the phase exp(+i ky delta) on the y-spectrum while x
  // is still real. This replaces the interpolated remap of the padded
  // pipeline: the shift is exact (no interpolation error), and the phase
  // is 2*pi-periodic in delta so no wrapping is needed.
  if(sbS != 0.0) {
    IdefixArray1D<real> xglob = grid->x[IDIR];
    const int iOffset = data->gbeg[IDIR];  // grid->x is ghost-padded
    IdefixArray3D<complex> rY = rhoY;
    const real TWO_PI_SAFI = 2.0*M_PI;
    idefix_for("SGSB3C_SafiUnshear", 0, nyh, 0, data->np_int[IDIR],
      KOKKOS_LAMBDA(int m, int i) {
        const real ky = TWO_PI_SAFI*m/Ly;
        const real ph = ky*ddy*xglob(iOffset+i);
        const complex w(cos(ph), sin(ph));
        for(int k = 0; k < nz; k++) rY(k,m,i) *= w;
      });
  }

  // --- 3. transpose to the P1 pencil (skipped when x is already local:
  // P1 aliases the slab)
  if(transpose) {
    transpose->Forward(rhoY, rhoX);
  } else {
    Kokkos::deep_copy(rhoX, rhoY);
  }

  // --- 4. x transform (local, in place)
  fftX->Forward(rhoX, rhoX);

  // --- 5. Move the data to the P2 pencil (full z) and zero-pad the vertical
  // direction. In the general case the second transpose writes the compact
  // (nz-extent) data directly into the head of the padded P2 buffer and only
  // the padding planes need to be zeroed; in the simple case P1 = P2 and the
  // move is a copy.
  IdefixArray3D<complex> rX = rhoX;
  IdefixArray3D<complex> rXP = rhoXP;
  if(transpose2) {
    transpose2->Forward(rhoX, rhoXP);
    idefix_for("SGSB3C_PadZ", nzGlob, nzPad, 0, ky2Local, 0, x2Local,
      KOKKOS_LAMBDA (int k, int j, int i) {
        rXP(k,j,i) = complex(0.0, 0.0);
      });
  } else {
    idefix_for("SGSB3C_Pad", 0, nzPad, 0, kyLocal, 0, nx,
      KOKKOS_LAMBDA (int k, int j, int i) {
        rXP(k,j,i) = (k < nzGlob) ? rX(k,j,i) : complex(0.0, 0.0);
      });
  }

  // --- 5b. Euler-Maclaurin boundary correction, part 1: per-mode
  // inside-the-box quadratic edge fits of the mode amplitude, from the
  // compact planes of the padded pencil (analytic kernel only). The pencil
  // owns the full z column, so the fits are decomposition-invariant.
  if(useAnalyticKernel) {
    IdefixArray3D<complex> rXP2 = rhoXP;
    IdefixArray3D<complex> ed = emEdge;
    const real hz = (grid->xend[KDIR]-grid->xbeg[KDIR])/nzGlob;
    idefix_for("SGSB3C_EmFit", 0, ky2Local, 0, x2Local,
      KOKKOS_LAMBDA (int j, int i) {
        const complex r0 = rXP2(0,j,i);
        const complex r1 = rXP2(1,j,i);
        const complex r2 = rXP2(2,j,i);
        const complex rN1 = rXP2(nzGlob-1,j,i);
        const complex rN2 = rXP2(nzGlob-2,j,i);
        const complex rN3 = rXP2(nzGlob-3,j,i);
        ed(0,j,i) = (15.0*r0 - 10.0*r1 + 3.0*r2)/8.0;        // rho(a)
        ed(1,j,i) = -(2.0*r0 - 3.0*r1 + r2)/hz;             // rho'(a)
        ed(2,j,i) = (15.0*rN1 - 10.0*rN2 + 3.0*rN3)/8.0;     // rho(b)
        ed(3,j,i) = (2.0*rN1 - 3.0*rN2 + rN3)/hz;           // rho'(b)
      });
  }

  // --- 6. z transform (local, in place)
  fftZ->Forward(rhoXP, rhoXP);

  // --- 7. Pointwise Green's function in Fourier space. Identical kernels as
  // the padded pipeline; the index mapping differs: the pencil owns the full
  // signed kx range, the non-negative ky range (y-r2c) and the full signed kz
  // range (z-c2c). The kernels are even in kz, so both kz signs get the same
  // value, and ky >= 0 covers the Hermitian half left implicit by the c2r.
  {
    const real Lx0 = grid->xend[IDIR]-grid->xbeg[IDIR];
    const real Lx1 = grid->xend[JDIR]-grid->xbeg[JDIR];
    const real Lx2 = grid->xend[KDIR]-grid->xbeg[KDIR];
    const real gravCst = data->gravity->gravCst;
    const real L = this->alpha * Lx2;
    const real TWO_PI = 2.0*M_PI;
    const real PI4G = 4.0*M_PI*gravCst;
    const real dz = Lx2/nzGlob;
    const int x2Off = this->x2Offset;
    const int ky2Off = this->ky2Offset;
    const bool analytic = this->useAnalyticKernel;
    idefix_for("SGSB3C_Kernel", 0, nzPad, 0, ky2Local, 0, x2Local,
      KOKKOS_LAMBDA (int k, int j, int i) {
        // Global mode numbers: signed kx, non-negative ky, signed kz
        const int gi = x2Off + i;
        const int ni = (2*gi <= nx) ? gi : gi - nx;
        const int gj = ky2Off + j;
        const int gk = (2*k <= nzPad) ? k : k - nzPad;
        const real ky = TWO_PI*gj/Lx1;
        // Sheared in-plane wave number (eq. 3 of Rendon Restrepo & Gressel
        // 2026): the shift slope ddy equals the SAFI phase slope above.
        const real kx = TWO_PI*ni/Lx0 - ddy*ky;
        const real k2d = kx*kx + ky*ky;

        real Gk = 0.0;
        if(analytic) {
          // Closed-form z-DFT of the packed real-space kernel (see the
          // padded pipeline for the derivation); even in the signed kz mode.
          const real theta = TWO_PI*gk/nzPad;
          if(k2d == 0.0) {
            real s = 0.0;
            for(int q = 1; q < nzGlob; q++) s += q*cos(theta*q);
            Gk = dz*dz*s;
          } else {
            const real kmod = sqrt(k2d);
            const real w = exp(-kmod*dz);
            const real cq = w*cos(theta);
            const real sq = w*sin(theta);
            const real wN = exp(-kmod*Lx2)*((gk % 2 == 0) ? 1.0 : -1.0);
            const real numRe = cq - wN;
            const real denRe = 1.0 - cq;
            const real den = denRe*denRe + sq*sq;
            const real Sre = (numRe*denRe - sq*sq)/den;
            Gk = -dz/(2.0*kmod)*(1.0 + 2.0*Sre);
          }
        } else {
          // Eq. 14 of Rendon Restrepo & Gressel 2026, with L = alpha Lz
          const real kz = TWO_PI*gk/(vgfPadding*Lx2);
          if(k2d == 0.0 && kz == 0.0) {
            Gk = 0.5*L*L;
          } else if(k2d == 0.0) {
            Gk = (kz*L*sin(kz*L) + cos(kz*L) - 1.0)/(kz*kz);
          } else {
            const real kmod = sqrt(k2d);
            Gk = -(exp(-kmod*L)*((kz/kmod)*sin(kz*L) - cos(kz*L)) + 1.0)
                 /(k2d + kz*kz);
          }
        }
        rXP(k,j,i) *= (PI4G*Gk);
      });
  }

  // --- 8. z inverse (local, in place)
  fftZ->Backward(rhoXP, rhoXP, 1.0/nzPad);

  // --- 8b. Euler-Maclaurin boundary correction, part 2 (analytic kernel
  // only): add h^2/24 * 4 pi G * [f'(b) - f'(a)] with
  // f(z') = g_k(z_i - z') rho(z'), to each compact plane of the pencil head.
  // The k is the same sheared in-plane wavenumber as the kernel multiply.
  if(useAnalyticKernel) {
    IdefixArray3D<complex> rXP2 = rhoXP;
    IdefixArray3D<complex> ed = emEdge;
    const real Lx0 = grid->xend[IDIR]-grid->xbeg[IDIR];
    const real Lx1 = grid->xend[JDIR]-grid->xbeg[JDIR];
    const real Lx2 = grid->xend[KDIR]-grid->xbeg[KDIR];
    const real zA = grid->xbeg[KDIR];
    const real zB = grid->xend[KDIR];
    const real hz = Lx2/nzGlob;
    const real gravCst = data->gravity->gravCst;
    const real TWO_PI = 2.0*M_PI;
    const real PI4G = 4.0*M_PI*gravCst;
    const int x2Off = this->x2Offset;
    const int ky2Off = this->ky2Offset;
    idefix_for("SGSB3C_EmCorrect", 0, nzGlob, 0, ky2Local, 0, x2Local,
      KOKKOS_LAMBDA (int k, int j, int i) {
        const int gi = x2Off + i;
        const int ni = (2*gi <= nx) ? gi : gi - nx;
        const int gj = ky2Off + j;
        const real ky = TWO_PI*gj/Lx1;
        const real kx = TWO_PI*ni/Lx0 - ddy*ky;
        const real k2d = kx*kx + ky*ky;
        const real z = zA + (k + 0.5)*hz;
        complex fb, fa;
        if(k2d == 0.0) {
          fb = 0.5*ed(2,j,i) + 0.5*(zB - z)*ed(3,j,i);
          fa = -0.5*ed(0,j,i) + 0.5*(z - zA)*ed(1,j,i);
        } else {
          const real kmod = sqrt(k2d);
          const real eB = exp(-kmod*(zB - z));
          const real eA = exp(-kmod*(z - zA));
          // g_k(z - b) = -exp(-k|z-b|)/(2k), z < b
          fb = 0.5*eB*ed(2,j,i) - (eB/(2.0*kmod))*ed(3,j,i);
          fa = -0.5*eA*ed(0,j,i) - (eA/(2.0*kmod))*ed(1,j,i);
        }
        rXP2(k,j,i) += (hz*hz/24.0)*PI4G*(fb - fa);
      });
  }

  // --- 9. Truncate to the active planes: in the general case the second
  // transpose reads them directly from the head of the P2 buffer; in the
  // simple case the truncation is a copy.
  if(transpose2) {
    transpose2->Backward(rhoXP, rhoX);
  } else {
    idefix_for("SGSB3C_Truncate", 0, nzGlob, 0, kyLocal, 0, nx,
      KOKKOS_LAMBDA (int k, int j, int i) {
        rX(k,j,i) = rXP(k,j,i);
      });
  }

  // --- 10-11. x inverse (local) and transpose back to the slab (skipped
  // when P1 aliases the slab)
  fftX->Backward(rhoX, rhoX, 1.0/nx);
  if(transpose) {
    transpose->Backward(rhoX, rhoY);
  } else {
    Kokkos::deep_copy(rhoY, rhoX);
  }

  // --- SAFI re-shear (step 10): exact spectral shift back to the shearing
  // frame, the conjugate phase of the unshear (applied while x is real).
  if(sbS != 0.0) {
    IdefixArray1D<real> xglob = grid->x[IDIR];
    const int iOffset = data->gbeg[IDIR];  // grid->x is ghost-padded
    IdefixArray3D<complex> rY = rhoY;
    const real TWO_PI_SAFI = 2.0*M_PI;
    idefix_for("SGSB3C_SafiReshear", 0, nyh, 0, data->np_int[IDIR],
      KOKKOS_LAMBDA(int m, int i) {
        const real ky = TWO_PI_SAFI*m/Ly;
        const real ph = ky*ddy*xglob(iOffset+i);
        const complex w(cos(ph), -sin(ph));
        for(int k = 0; k < nz; k++) rY(k,m,i) *= w;
      });
  }

  // --- 12. y inverse (local)
  {
    IdefixArray3D<complex> r = rhoY;
    const int zl = (zLocal < nz) ? zLocal : nz;
    for(int k = 0; k < zl; k++) {
    }
  }
  fftYinv->Backward(rhoY, rhoCompact, 1.0/ny);
  {
    IdefixArray3D<real> r = rhoCompact;
    const int zl = (zLocal < nz) ? zLocal : nz;
    for(int k = 0; k < zl; k++) {
      double s = 0.0;
      Kokkos::parallel_reduce("dbgpost", Kokkos::RangePolicy<>(0, ny*data->np_int[IDIR]),
        KOKKOS_LAMBDA(int n, double &l) {
          const int i = n % data->np_int[IDIR];
          const int j = n / data->np_int[IDIR];
          l += r(k, j, i);
        }, Kokkos::Sum<double>(s));
    }
  }

  // --- 13. Unpack the potential and fill the ghost cells. The analytic
  // kernel also receives the kink correction +h_z^2/12 * 4 pi G * rho
  // (mode-independent, so applied once here in real space): the slope
  // discontinuity of g_k at d = 0 gives a local O(h^2) quadrature error of
  // the raw convolution, which this term cancels to O(h^4).
  IdefixArray3D<real> phiLocal = phi;
  const real hzEnd = (grid->xend[KDIR]-grid->xbeg[KDIR])/nzGlob;
  const real kinkC = useAnalyticKernel
                     ? (hzEnd*hzEnd/12.0)*4.0*M_PI*data->gravity->gravCst
                     : 0.0;
  idefix_for("SGSB3C_UnpackPhi", data->beg[KDIR], data->end[KDIR],
                                data->beg[JDIR], data->end[JDIR],
                                data->beg[IDIR], data->end[IDIR],
    KOKKOS_LAMBDA (int k, int j, int i) {
      phiLocal(k, j, i) = rhoC(k - kbeg, j - jbeg, i - ibeg)
                          + kinkC*Vc(RHO, k, j, i);
    });

  SetBoundaries(phi);

  idfx::popRegion();
}

void SelfGravityShearingBox3D::SolvePoisson() {
  idfx::pushRegion("SelfGravityShearingBox3D::SolvePoisson");
  Kokkos::Timer timer;
  elapsedTime -= timer.seconds();

  if(useCompactPipeline) {
    SolvePoissonCompact();
    elapsedTime += timer.seconds();
    idfx::popRegion();
    return;
  }

  Grid *grid = data->mygrid;

  // Pack the active density into the lower (active) part of the padded input box
  IdefixArray4D<real> Vc = data->hydro->Vc;
  IdefixArray3D<real> rhoLocal = rho;
  const int ibeg = data->beg[IDIR];
  const int jbeg = data->beg[JDIR];
  const int kbeg = data->beg[KDIR];
  const int nk = data->np_int[KDIR];
  const int nkPad = vgfPadding*nk;
  idefix_for("SGSB3D_PackRho", 0, nkPad,
                              data->beg[JDIR], data->end[JDIR],
                              data->beg[IDIR], data->end[IDIR],
    KOKKOS_LAMBDA (int k, int j, int i) {
      rhoLocal(k, j - jbeg, i - ibeg) = (k < nk) ? Vc(RHO, k + kbeg, j, i) : 0.0;
    });

  // Forward shear remap: map the density to the fully periodic frame at
  // the nearest fully periodic point in time (each x-column is shifted
  // along y by the residual shear accumulated since the last completed
  // wrap, see ShearRemap::ShiftAlongJ)
  IdefixArray3D<real> fftInput = rho;
  if(sbS != 0.0) {
    const real Lx = grid->xend[IDIR]-grid->xbeg[IDIR];
    const real Ly = grid->xend[JDIR]-grid->xbeg[JDIR];
    const real dy = Ly/grid->np_int[JDIR];
    const int iOffset = data->gbeg[IDIR];  // grid->x is ghost-padded
    ShearRemap::ShiftAlongJ("SGSB3D_RemapFwd", rho, remapScratch, grid->x[IDIR],
                            +1.0, sbS, data->t, Lx, Ly, dy, iOffset,
                            vgfPadding*data->np_int[KDIR], data->np_int[JDIR],
                            data->np_int[IDIR]);
    fftInput = remapScratch;
  }

  fft->R2C(fftInput, rhoF);

  // Effective in-plane wavevector: kx -> kx - ddy*ky, with the residual
  // shear slope
  //   ddy = S*Om * mod(t, Ly/(S*Om*Lx)) = mod(S*Om*Lx*t, Ly)/Lx
  // (eq. 3 of Rendon Restrepo & Gressel 2026), i.e. the shear accumulated
  // since the last completed wrap. This MUST equal the shift slope applied
  // by the remap (ShearRemap::ShiftAlongJ): the remap reindexes the
  // shear-periodic eigenmodes K_m = 2*pi*m/Lx - (S*Om*t)*ky onto the regular
  // kx grid, and the Laplacian is only diagonal in that eigenbasis.
  const real ddy = (sbS != 0.0)
                   ? sbS*ShearRemap::WrappedTime(data->t, sbS,
                                                 grid->xend[IDIR]-grid->xbeg[IDIR],
                                                 grid->xend[JDIR]-grid->xbeg[JDIR])
                   : 0.0;

  // Apply the VGF-HybridBC Green's function in Fourier space
  // (eq. 14 of Rendon Restrepo & Gressel 2026), with L = alpha Lz:
  //   G = L^2/2                                     if k = 0, kz = 0
  //   G = [kz L sin(kz L) + cos(kz L) - 1] / kz^2    if k = 0
  //   G = -[e^{-kL}((kz/k) sin(kz L) - cos(kz L)) + 1] / (k^2+kz^2)  otherwise
  // and phiHat = 4 pi G_cst * G * rhoHat
  IdefixArray3D<complex> rhoFLocal = rhoF;
  IdefixArray3D<complex> phiFLocal = phiF;
  const std::array<int,3> nloc = outSize;
  const int low0 = outLow[0];
  const int low1 = outLow[1];
  const int low2 = outLow[2];
  const int nGlob0 = worldSizePad[0];
  const int nGlob1 = worldSizePad[1];
  const real Lx0 = grid->xend[IDIR]-grid->xbeg[IDIR];
  const real Lx1 = grid->xend[JDIR]-grid->xbeg[JDIR];
  const real Lx2 = grid->xend[KDIR]-grid->xbeg[KDIR];
  const real gravCst = data->gravity->gravCst;
  const real L = this->alpha * Lx2;
  const real TWO_PI = 2.0*M_PI;
  const real PI4G = 4.0*M_PI*gravCst;
  if(useAnalyticKernel) {
    // Analytic kernel (doubled grid): the closed-form z-DFT of the
    // mirror-packed free-space kernel samples,
    //   k2[q] = dz*g_k(q*dz)  for q = 0..Nz-1,  k2[2Nz-q] = k2[q],
    // i.e. the raw (midpoint-rule) convolution of g_k with the padded
    // density, computed per bin without a kernel FFT. For k > 0,
    // g_k(q*dz) = -exp(-k*q*dz)/(2k) is geometric in q, so its cosine
    // transform sums in closed form:
    //   Ghat(kz) = -dz/(2k) * (1 + 2*Re[ (z - z^Nz)/(1 - z) ]),
    // with z = exp(-k*dz - i*theta), theta = 2*pi*kz/(2*Nz) and
    // z^Nz = exp(-k*Lz)*(-1)^kz. For k = 0, g_0(z) = |z|/2 on |z| < L and the
    // (single) kx = ky = 0 mode is summed directly.
    // The shear enters exactly as in the spectral kernel, through the
    // shifted in-plane wave number kx -> kx - ddy*ky.
    const int nkz = nk;               // global Nz (no decomposition along z)
    const int nPad = vgfPadding*nkz;  // = 2*Nz
    const real dz = Lx2/nkz;
    idefix_for("SGSB3D_KernelAnalytic", 0, nloc[2], 0, nloc[1], 0, nloc[0],
      KOKKOS_LAMBDA(int k, int j, int i) {
        const int gi = low0 + i;
        const int gj = low1 + j;
        const int gk = low2 + k;
        const int ni = (2*gi <= nGlob0) ? gi : gi - nGlob0;
        const int njs = (2*gj <= nGlob1) ? gj : gj - nGlob1;
        const real ky = TWO_PI*njs/Lx1;
        const real kx = TWO_PI*ni/Lx0 - ddy*ky;
        const real k2d = kx*kx + ky*ky;
        const real theta = TWO_PI*gk/nPad;

        real Gk = 0.0;
        if(k2d == 0.0) {
          real s = 0.0;
          for(int q = 1; q < nkz; q++) s += q*cos(theta*q);
          Gk = dz*dz*s;
        } else {
          const real kmod = sqrt(k2d);
          const real w = exp(-kmod*dz);
          const real cq = w*cos(theta);
          const real sq = w*sin(theta);
          const real wN = exp(-kmod*Lx2)*((gk % 2 == 0) ? 1.0 : -1.0);
          const real numRe = cq - wN;
          const real denRe = 1.0 - cq;
          const real den = denRe*denRe + sq*sq;
          const real Sre = (numRe*denRe - sq*sq)/den;
          Gk = -dz/(2.0*kmod)*(1.0 + 2.0*Sre);
        }
        phiFLocal(k,j,i) = rhoFLocal(k,j,i) * (PI4G*Gk);
      });
  } else {
  idefix_for("SGSB3D_KernelFFT", 0, nloc[2], 0, nloc[1], 0, nloc[0],
      KOKKOS_LAMBDA(int k, int j, int i) {
        const int gi = low0 + i;
        const int gj = low1 + j;
        const int gk = low2 + k;
        // In-plane wave numbers (periodic dimensions). The x spectrum is full:
        // use signed mode numbers so that the ddy shear shift is applied to
        // both signs of kx.
        const int ni = (2*gi <= nGlob0) ? gi : gi - nGlob0;
        const int njs = (2*gj <= nGlob1) ? gj : gj - nGlob1;
        const real ky = TWO_PI*njs/Lx1;
        const real kx = TWO_PI*ni/Lx0 - ddy*ky;
        const real k2d = kx*kx + ky*ky;
        // Vertical wave number of the padded domain. The z spectrum is halved
        // (r2c along z): gk spans the non-negative modes only, and the
        // negative modes are reconstructed by the c2r via Hermitian symmetry
        // (the Green's function is even in kz).
        const real kz = TWO_PI*gk/(vgfPadding*Lx2);

        real Gk = 0.0;
        if(k2d == 0.0 && kz == 0.0) {
          Gk = 0.5*L*L;
        } else if(k2d == 0.0) {
          Gk = (kz*L*sin(kz*L) + cos(kz*L) - 1.0)/(kz*kz);
        } else {
          const real k = sqrt(k2d);
          Gk = -(exp(-k*L)*((kz/k)*sin(kz*L) - cos(kz*L)) + 1.0)/(k2d + kz*kz);
        }
        phiFLocal(k,j,i) = rhoFLocal(k,j,i) * (PI4G*Gk);
      });
  }

  fft->C2R(phiF, phiPacked);

  // Inverse shear remap: map the potential back to the shearing frame
  IdefixArray3D<real> fftOutput = phiPacked;
  if(sbS != 0.0) {
    const real Lx = grid->xend[IDIR]-grid->xbeg[IDIR];
    const real Ly = grid->xend[JDIR]-grid->xbeg[JDIR];
    const real dy = Ly/grid->np_int[JDIR];
    const int iOffset = data->gbeg[IDIR];  // grid->x is ghost-padded
    ShearRemap::ShiftAlongJ("SGSB3D_RemapBwd", phiPacked, remapScratch, grid->x[IDIR],
                            -1.0, sbS, data->t, Lx, Ly, dy, iOffset,
                            vgfPadding*data->np_int[KDIR], data->np_int[JDIR],
                            data->np_int[IDIR]);
    fftOutput = remapScratch;
  }

  // Unpack the potential (lower part of the padded box) and fill the ghosts
  IdefixArray3D<real> phiPackedLocal = fftOutput;
  IdefixArray3D<real> phiLocal = phi;
  const int ibegPhi = data->beg[IDIR];
  const int jbegPhi = data->beg[JDIR];
  const int kbegPhi = data->beg[KDIR];
  idefix_for("SGSB3D_UnpackPhi", data->beg[KDIR], data->end[KDIR],
                                data->beg[JDIR], data->end[JDIR],
                                data->beg[IDIR], data->end[IDIR],
    KOKKOS_LAMBDA (int k, int j, int i) {
      phiLocal(k, j, i) = phiPackedLocal(k - kbegPhi, j - jbegPhi, i - ibegPhi);
    });

  SetBoundaries(phi);

  elapsedTime += timer.seconds();

  idfx::popRegion();
}

void SelfGravityShearingBox3D::AddSelfGravityPotential(IdefixArray3D<real> &phiP) {
  idfx::pushRegion("SelfGravityShearingBox3D::AddSelfGravityPotential");
  // The 4 pi G factor of the VGF-HybridBC kernel is already included
  IdefixArray3D<real> localPot = phiP;
  IdefixArray3D<real> pot = this->phi;

  idefix_for("SGSB3D_AddSelfGravityPotential", 0, data->np_tot[KDIR],
                                               0, data->np_tot[JDIR],
                                               0, data->np_tot[IDIR],
    KOKKOS_LAMBDA (int k, int j, int i) {
      localPot(k,j,i) += pot(k, j, i);
    });
  idfx::popRegion();
}

void SelfGravityShearingBox3D::EnrollUserDefBoundary(Laplacian::UserDefBoundaryFunc myFunc) {
  (void) myFunc;
  IDEFIX_ERROR("SelfGravityShearingBox3D only supports periodic boundaries in the "
               "shearing box plane; userdef boundaries are not supported.");
}

#endif // WITH_HEFFTE
