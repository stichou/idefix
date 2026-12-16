// ***********************************************************************************
// Idefix MHD astrophysical code
//
// Source file src/gravity/selfGravityPolar2D.cpp
//
// Last modified : 12/2026
//
// Copyright(C) by :
// - Geoffroy Lesur <geoffroy.lesur@univ-grenoble-alpes.fr> (IPAG/UGA - 2025)
// - Steven Rendon Restrepo <srendon@aip.de> (AIP - 2026)
// and other code contributors
//
// Licensed under CeCILL 2.1 License, see COPYING for more information
// ***********************************************************************************

#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef WITH_HEFFTE

#include "idefix.hpp"
#include "selfGravityPolar2D.hpp"
#include "dataBlock.hpp"
#include "fluid.hpp"

namespace {
// The softened Bessel function of the force kernels (Rendon Restrepo et al
// 2026): L(x) = sqrt(pi) x e^x [K1(x) - K0(x)], with a Taylor branch beyond
// x = 60 that avoids the overflow of e^x (the bracket is asymptotically
// sqrt(pi/2) x^{-3/2} (1 - 3/8 x^-2 + ...)). Host-only: K0/K1 come from the
// standard library; the kernel build runs on the host.
real ComputeLsg(real x) {
  if(x < 60.0) {
    return sqrt(M_PI) * x * exp(x)
           * static_cast<real>(std::cyl_bessel_kl(1.0L, static_cast<long double>(x))
                               - std::cyl_bessel_kl(0.0L, static_cast<long double>(x)));
  }
  return sqrt(M_PI) * x * 0.5 * sqrt(M_PI/2.0)
         * (pow(x, -1.5)
            - 3.0/8.0*pow(x, -2.5)
            + 45.0/128.0*pow(x, -3.5));
}
}  // namespace

void SelfGravityPolar2D::Init(Input &input, DataBlock *datain) {
  idfx::pushRegion("SelfGravityPolar2D::Init");
  this->data = datain;
  Grid *grid = data->mygrid;
  sbS = data->hydro->sbS;
  CheckCompatibility();

  // Options
  std::string strKernel = input.GetOrSet<std::string>("SelfGravity","kernel",0,"bessel");
  if(strKernel == "bessel") {
    kernelType = BESSEL;
  } else if(strKernel == "razor-thin" || strKernel == "razor") {
    IDEFIX_ERROR("SelfGravityPolar2D: the razor-thin kernel prescription "
                 "is a reserved slot and not implemented yet; use "
                 "\"bessel\" with a small aspectRatio for a near "
                 "razor-thin disc.");
  } else if(strKernel == "smoothing") {
    IDEFIX_ERROR("SelfGravityPolar2D: the smoothing-length kernel "
                 "prescription is a reserved slot and not implemented "
                 "yet; use \"bessel\".");
  } else {
    std::stringstream msg;
    msg << "SelfGravityPolar2D: unknown [SelfGravity] kernel \"" << strKernel
        << "\". Use \"bessel\".";
    IDEFIX_ERROR(msg);
  }
  aspectRatio = input.Get<real>("SelfGravity","aspectRatio",0);
  if(aspectRatio <= 0.0) {
    IDEFIX_ERROR("SelfGravityPolar2D: [SelfGravity] aspectRatio must be "
                 "strictly positive.");
  }
  indirectTerm = input.GetOrSet<bool>("SelfGravity","indirectTerm",0,false);
  kernelUpdateSteps = input.GetOrSet<int>("SelfGravity","kernelUpdate",0,0);
  if(kernelUpdateSteps < 0) {
    IDEFIX_ERROR("SelfGravityPolar2D: [SelfGravity] kernelUpdate must be "
                 "positive (the number of solves between kernel updates).");
  }
  #ifdef ISOTHERMAL
  if(kernelUpdateSteps > 0) {
    IDEFIX_ERROR("SelfGravityPolar2D: [SelfGravity] kernelUpdate requires "
                 "the mean aspect ratio of the flow, computed from the gas "
                 "pressure; it is unavailable with the isothermal EOS. Use "
                 "a fixed aspectRatio (kernelUpdate = 0) or a thermal-energy "
                 "equation of state.");
  }
  #endif

  // Layout of the padded pipeline. The transposes write the compact data at
  // the head of the padded buffers, so the physical cells and the wrapped
  // half of the convolution are always local (see SolvePoisson).
  nR = grid->np_int[IDIR];      // global radial
  nPhi = grid->np_int[JDIR];    // global azimuthal (nproc(X2) = 1)
  nPhiH = nPhi/2 + 1;
  nrLoc = data->np_int[IDIR];
  const int nproc = grid->nproc[IDIR];
  const int rank = idfx::prank;
  kyLocal = nPhiH/nproc + ((rank < nPhiH % nproc) ? 1 : 0);
  kyOffset = (nPhiH/nproc)*rank + std::min(rank, nPhiH % nproc);
  const int xoff = data->gbeg[IDIR] - data->nghost[IDIR];
  const int nPadLoc = 2*nrLoc;
  const int nz = data->np_int[KDIR];

  // Work arrays
  rho = IdefixArray3D<real>("SGP2D_Rho", nz, nPhi, nrLoc);
  rhoY = IdefixArray3D<complex>("SGP2D_RhoY", nz, nPhiH, nrLoc);
  rhoPad = IdefixArray3D<real>("SGP2D_RhoPad", nz, nPhi, nPadLoc);
  if(nproc == 1) {
    rhoX = IdefixArray3D<complex>("SGP2D_RhoX", nz, nPhiH, 2*nR);
    rhoX2 = IdefixArray3D<complex>("SGP2D_RhoX2", nz, nPhiH, 2*nR);
    rhoYPad = rhoX;   // the padded spectral slab aliases the pencil
    rhoYWrap = IdefixArray3D<complex>("SGP2D_RhoYWrap", nz, nPhiH, nrLoc);
  } else {
    rhoX = IdefixArray3D<complex>("SGP2D_RhoX", nz, kyLocal, 2*nR);
    rhoX2 = IdefixArray3D<complex>("SGP2D_RhoX2", nz, kyLocal, 2*nR);
    rhoYPad = IdefixArray3D<complex>("SGP2D_RhoYPad", nz, nPhiH, nPadLoc);
    rhoYWrap = IdefixArray3D<complex>("SGP2D_RhoYWrap", nz, nPhiH, nrLoc);
    // The compact and wrapped pencils: whole-array boxes for the reshapes
    // (heFFTe treats the buffers as dense box data, so every transpose box
    // must be the full local array and the union of boxes must tile the
    // global box on both sides).
    rhoXC = IdefixArray3D<complex>("SGP2D_RhoXC", nz, kyLocal, nR);
    rhoXW = IdefixArray3D<complex>("SGP2D_RhoXW", nz, kyLocal, nR);
  }
  forcePadR = IdefixArray3D<real>("SGP2D_ForcePadR", nz, nPhi, nrLoc);
  forcePadPhi = IdefixArray3D<real>("SGP2D_ForcePadPhi", nz, nPhi, nrLoc);
  forceR = IdefixArray3D<real>("SGP2D_ForceR", data->np_tot[KDIR],
                               data->np_tot[JDIR], data->np_tot[IDIR]);
  forcePhi = IdefixArray3D<real>("SGP2D_ForcePhi", data->np_tot[KDIR],
                                 data->np_tot[JDIR], data->np_tot[IDIR]);
  if(indirectTerm) {
    rhoX3 = IdefixArray3D<complex>("SGP2D_RhoX3", nz, kyLocal, 2*nR);
    rhoX4 = IdefixArray3D<complex>("SGP2D_RhoX4", nz, kyLocal, 2*nR);
    kernelIndRhat = IdefixArray3D<complex>("SGP2D_KernelIndR", nz, kyLocal,
                                          2*nR);
    kernelIndPhihat = IdefixArray3D<complex>("SGP2D_KernelIndPhi", nz,
                                             kyLocal, 2*nR);
    forcePadIndR = IdefixArray3D<real>("SGP2D_ForcePadIndR", nz, nPhi, nrLoc);
    forcePadIndPhi = IdefixArray3D<real>("SGP2D_ForcePadIndPhi", nz, nPhi,
                                         nrLoc);
    forceIndR = IdefixArray3D<real>("SGP2D_ForceIndR", data->np_tot[KDIR],
                                   data->np_tot[JDIR], data->np_tot[IDIR]);
    forceIndPhi = IdefixArray3D<real>("SGP2D_ForceIndPhi", data->np_tot[KDIR],
                                      data->np_tot[JDIR], data->np_tot[IDIR]);
  }

  // Transforms: phi r2c on the compact slab, phi r2c/c2r on the padded slab,
  // padded log-r c2c on the pencil
  fftPhi = std::make_unique<LocalFft>(
      std::array<int,3>{nrLoc, nPhi, nz}, 1, LocalFftKind::R2C);
  fftPhiPad = std::make_unique<LocalFft>(
      std::array<int,3>{nPadLoc, nPhi, nz}, 1, LocalFftKind::R2C);
  // The backward phi inverse runs on the wrapped window: after the
  // backward transpose below, each rank owns exactly the wrapped half of
  // its own physical cells, [Nr + xoff, Nr + xoff + Nr_loc).
  fftPhiPadInv = std::make_unique<LocalFft>(
      std::array<int,3>{nrLoc, nPhi, nz}, 1, LocalFftKind::C2R);
  fftR = std::make_unique<LocalFft>(
      std::array<int,3>{2*nR, kyLocal, nz}, 0, LocalFftKind::C2C);
  if(nproc > 1) {
    // Compact spectral slab -> compact pencil (global = the compact extent;
    // both decompositions tile it fully). The pencil head of the padded
    // buffer is then filled by a local pad-copy (step 3 of SolvePoisson).
    transposeC = std::make_unique<SpectralTranspose>(
        std::array<int,3>{nR, nPhiH, nz},
        std::array<int,3>{nrLoc, nPhiH, nz},
        std::array<int,3>{xoff, 0, 0},
        std::array<int,3>{nR, kyLocal, nz},
        std::array<int,3>{0, kyOffset, 0});
    // Padded spectral slab -> padded pencil (used by the kernel build)
    transposePad = std::make_unique<SpectralTranspose>(
        std::array<int,3>{2*nR, nPhiH, nz},
        std::array<int,3>{nPadLoc, nPhiH, nz},
        std::array<int,3>{2*xoff, 0, 0},
        std::array<int,3>{2*nR, kyLocal, nz},
        std::array<int,3>{0, kyOffset, 0});
    // Wrapped pencil -> wrapped spectral window (global = the compact
    // extent): after the local wrap-copy of step 6, each rank holds the
    // spectral data of the wrapped half of its own physical cells, and the
    // reshape delivers it in the slab layout ready for the phi inverse.
    transposeWrap = std::make_unique<SpectralTranspose>(
        std::array<int,3>{nR, nPhiH, nz},
        std::array<int,3>{nR, kyLocal, nz},
        std::array<int,3>{0, kyOffset, 0},
        std::array<int,3>{nrLoc, nPhiH, nz},
        std::array<int,3>{xoff, 0, 0});
  }

  // The force kernels, replicated on every rank
  kernelRhat = IdefixArray3D<complex>("SGP2D_KernelR", nz, kyLocal, 2*nR);
  kernelPhihat = IdefixArray3D<complex>("SGP2D_KernelPhi", nz, kyLocal, 2*nR);
  aspectRatioKernel = aspectRatio;
  BuildForceKernels();

  idfx::popRegion();
}

void SelfGravityPolar2D::CheckCompatibility() {
  #if GEOMETRY != POLAR
  IDEFIX_ERROR("SelfGravityPolar2D supports POLAR geometry only.");
  #endif
  #if DIMENSIONS != 2
  IDEFIX_ERROR("SelfGravityPolar2D requires a two-dimensional setup "
               "(DIMENSIONS = 2).");
  #endif
  Grid *grid = data->mygrid;
  if(grid->lbound[JDIR] != periodic || grid->rbound[JDIR] != periodic) {
    IDEFIX_ERROR("SelfGravityPolar2D requires periodic boundary conditions "
                 "in the azimuthal direction.");
  }
  if(grid->nproc[JDIR] > 1) {
    IDEFIX_ERROR("SelfGravityPolar2D requires the domain decomposition along "
                 "X1 only: use -dec n 1.");
  }
  const int nyh = grid->np_int[JDIR]/2 + 1;
  if(grid->nproc[IDIR] > nyh) {
    std::stringstream msg;
    msg << "SelfGravityPolar2D: the pipeline splits the " << nyh
        << " azimuthal Fourier modes across ranks and requires "
        << "nproc(X1) <= " << nyh << " (use -dec n 1 with n <= " << nyh
        << ").";
    IDEFIX_ERROR(msg);
  }
  // The log-polar convolution assumes a logarithmically spaced radial grid:
  // r_{i+1}/r_i = ratio = (R_out/R_in)^(1/Nr), constant. Verify it.
  IdefixHostArray1D<real> rHost("SGP2D_rHost", grid->np_tot[IDIR]);
  auto rMirror = Kokkos::create_mirror_view(grid->x[IDIR]);
  Kokkos::deep_copy(rMirror, grid->x[IDIR]);
  Kokkos::deep_copy(rHost, rMirror);
  const int nGhost = grid->nghost[IDIR];
  const int n = grid->np_int[IDIR];
  const real lnRatio = log(grid->xend[IDIR]/grid->xbeg[IDIR])/n;
  real maxDev = 0.0;
  for(int i = nGhost; i < nGhost + n - 1; i++) {
    const real dev = fabs(log(rHost(i+1)/rHost(i)) - lnRatio);
    if(dev > maxDev) maxDev = dev;
  }
  if(maxDev > 1e-6*fabs(lnRatio)) {
    std::stringstream msg;
    msg << "SelfGravityPolar2D: the radial grid is not logarithmically "
         << "spaced (max deviation of ln(r_{i+1}/r_i) from its mean: "
         << maxDev << "). The log-polar kernels require a constant ratio "
         << "r_{i+1}/r_i.";
    IDEFIX_ERROR(msg);
  }
}

// Build the force kernels on the host and transform them through the same
// pipeline as the density, so that the discrete kernel transform is exactly
// consistent with the density transform. The kernel tables are global
// (Nphi x 2Nr) and replicated on every rank; each rank pushes its padded
// slab slice through the (padded) forward chain.
void SelfGravityPolar2D::BuildForceKernels() {
  idfx::pushRegion("SelfGravityPolar2D::BuildForceKernels");
  Grid *grid = data->mygrid;
  const int nz = data->np_int[KDIR];
  const int nPadLoc = 2*nrLoc;
  const int xoff = data->gbeg[IDIR] - data->nghost[IDIR];
  const int nPad = 2*nR;
  const int ii = nPad/2;   // log-radial origin of the kernel table

  // Kernel table coordinates (Rendon Restrepo et al 2026): the log-radial
  // separation x(i) = (i - ii) ln(ratio), the softened scale height
  // H^2/(r r') = aspectRatio^2 cosh(x), the quadrature measure
  // d ln r_half * dphi, and the azimuthal separations j*dphi.
  const real lnRatio = log(grid->xend[IDIR]/grid->xbeg[IDIR])/nR;
  const real dxFFT = 2.0*sinh(0.5*lnRatio);   // ratio^{1/2} - ratio^{-1/2}
  const real dphi = (grid->xend[JDIR]-grid->xbeg[JDIR])/nPhi;
  const real h2 = aspectRatioKernel*aspectRatioKernel;

  // Host build of the global tables
  Kokkos::View<real**, Kokkos::HostSpace> kR("kR", nPhi, nPad);
  Kokkos::View<real**, Kokkos::HostSpace> kPhi("kPhi", nPhi, nPad);
  for(int j = 0; j < nPhi; j++) {
    for(int i = 0; i < nPad; i++) {
      if(i == ii && j == 0) {
        // A fluid element does not feel its own gravity (the singular cell)
        kR(j,i) = 0.0;
        kPhi(j,i) = 0.0;
        continue;
      }
      const real x = (i - ii)*lnRatio;
      const real hsqrByRpp = h2*cosh(x);
      const real sSqr = 2.0*(cosh(x) - cos(j*dphi));
      const real dSqr = sSqr/hsqrByRpp;
      const real ds = dxFFT*dphi;
      const real xAux = dSqr/8.0;
      const real Lsg = ComputeLsg(xAux);
      const real pref = Lsg/M_PI/dSqr * pow(exp(-x)/hsqrByRpp, 1.5) * ds;
      kR(j,i) = pref*(exp(x) - cos(j*dphi));
      kPhi(j,i) = pref*sin(j*dphi);
    }
  }

  // The indirect-term kernels: under the uniform softening d = 1/h all the
  // radial structure of the force integrals collapses into the scalar
  // prefactor (sqrt(2) d/pi L(d^2/4), see the indirect-term derivation),
  // so the tables are pure cos/sin patterns times the quadrature measure -
  // transformed with the FFT (not their analytic delta-mode expression) so
  // they stay discretisation-consistent with the density transform.
  Kokkos::View<real**, Kokkos::HostSpace> kIndR, kIndPhi;
  if(indirectTerm) {
    kIndR = Kokkos::View<real**, Kokkos::HostSpace>("kIndR", nPhi, nPad);
    kIndPhi = Kokkos::View<real**, Kokkos::HostSpace>("kIndPhi", nPhi, nPad);
    const real dInd = 1.0/aspectRatioKernel;
    const real xAuxInd = dInd*dInd/4.0;
    const real LsgInd = ComputeLsg(xAuxInd);
    const real KsgInd = dInd/M_PI * LsgInd;
    for(int j = 0; j < nPhi; j++) {
      const real ds = dxFFT*dphi;
      for(int i = 0; i < nPad; i++) {
        kIndR(j,i) = -sqrt(2.0)*KsgInd*cos(j*dphi)*ds;
        kIndPhi(j,i) = sqrt(2.0)*KsgInd*sin(j*dphi)*ds;
      }
    }
  }

  // Push each table's local slice through the padded forward chain
  auto rhoPadMirror = Kokkos::create_mirror_view(rhoPad);
  const int nTables = indirectTerm ? 4 : 2;
  for(int which = 0; which < nTables; which++) {
    for(int k = 0; k < nz; k++) {
      for(int j = 0; j < nPhi; j++) {
        for(int i = 0; i < nPadLoc; i++) {
          const real val = (which == 0) ? kR(j, 2*xoff + i)
                         : (which == 1) ? kPhi(j, 2*xoff + i)
                         : (which == 2) ? kIndR(j, 2*xoff + i)
                                        : kIndPhi(j, 2*xoff + i);
          rhoPadMirror(k,j,i) = val;
        }
      }
    }
    Kokkos::deep_copy(rhoPad, rhoPadMirror);
    fftPhiPad->Forward(rhoPad, rhoYPad);
    if(transposePad) transposePad->Forward(rhoYPad, rhoX);
    fftR->Forward(rhoX, rhoX);
    IdefixArray3D<complex> khat = (which == 0) ? kernelRhat
                       : (which == 1) ? kernelPhihat
                       : (which == 2) ? kernelIndRhat
                                      : kernelIndPhihat;
    IdefixArray3D<complex> rX = rhoX;
    idefix_for("SGP2D_KernelCopy", 0, nz, 0, kyLocal, 0, nPad,
      KOKKOS_LAMBDA(int k, int j, int i) {
        khat(k,j,i) = rX(k,j,i);
      });
  }

  idfx::popRegion();
}

void SelfGravityPolar2D::SolvePoisson() {
  idfx::pushRegion("SelfGravityPolar2D::SolvePoisson");
  Kokkos::Timer timer;
  elapsedTime -= timer.seconds();

  const int nz = data->np_int[KDIR];
  const int nPad = 2*nR;
  const int xoff = data->gbeg[IDIR] - data->nghost[IDIR];

  // Kernel update: every kernelUpdateSteps solves, recompute the mean
  // aspect ratio of the flow and rebuild the kernels if it drifted by more
  // than the tolerance. The first build (in Init) used the input aspectRatio.
  solveCount++;
  if(kernelUpdateSteps > 0
     && solveCount % static_cast<int64_t>(kernelUpdateSteps) == 0) {
    const real hNew = ComputeMeanAspectRatio();
    if(fabs(hNew - aspectRatioKernel) > 1e-3*aspectRatioKernel) {
      aspectRatioKernel = hNew;
      BuildForceKernels();
    }
  }

  // --- 1. Pack the active density into the compact slab
  IdefixArray4D<real> Vc = data->hydro->Vc;
  IdefixArray3D<real> rhoLocal = rho;
  // locals (no implicit this capture inside the extended lambdas)
  const int bK = data->beg[KDIR];
  const int bJ = data->beg[JDIR];
  const int bI = data->beg[IDIR];
  idefix_for("SGP2D_PackRho", bK, data->end[KDIR], bJ, data->end[JDIR],
                              bI, data->end[IDIR],
    KOKKOS_LAMBDA(int k, int j, int i) {
      rhoLocal(k - bK, j - bJ, i - bI) = Vc(RHO, k, j, i);
    });

  // --- 2. Local phi transform on the compact slab
  fftPhi->Forward(rho, rhoY);

  // --- 3. To the padded pencils: the compact spectral data lands at the
  // head [0, Nr) of the pencil, the padding region stays zero.
  if(transposeC) {
    // Compact spectral slab -> compact pencil, then local pad-copy into
    // the padded pencil (head = the data, upper half = zeros)
    transposeC->Forward(rhoY, rhoXC);
    IdefixArray3D<complex> rXC = rhoXC;
    IdefixArray3D<complex> rX = rhoX;
    const int nRLoc = nR;
    idefix_for("SGP2D_PadCopy", 0, nz, 0, kyLocal, 0, nPad,
      KOKKOS_LAMBDA(int k, int j, int i) {
        rX(k,j,i) = (i < nRLoc) ? rXC(k,j,i) : complex(0.0, 0.0);
      });
  } else {
    // One rank: local pad-copy from the spectral slab into the pencil
    IdefixArray3D<complex> rY = rhoY;
    IdefixArray3D<complex> rX = rhoX;
    const int nRLoc = nR;
    idefix_for("SGP2D_PadCopy", 0, nz, 0, nPhiH, 0, nPad,
      KOKKOS_LAMBDA(int k, int j, int i) {
        rX(k,j,i) = (i < nRLoc) ? rY(k,j,i) : complex(0.0, 0.0);
      });
  }

  // --- 4. Local padded log-r transform
  fftR->Forward(rhoX, rhoX);
  // --- 5. Pointwise product with the force-kernel transforms:
  // f_hat = -G K_hat sigma_hat for both components. G is the runtime
  // gravitational constant.
  {
    IdefixArray3D<complex> rX = rhoX;
    IdefixArray3D<complex> rX2 = rhoX2;
    IdefixArray3D<complex> kR = kernelRhat;
    IdefixArray3D<complex> kPhi = kernelPhihat;
    const real gravCst = data->gravity->gravCst;
    if(indirectTerm) {
      // Sigma_hat is shared by all four products (the indirect term comes
      // at no extra forward cost); each component gets its own pencil.
      IdefixArray3D<complex> rX3 = rhoX3;
      IdefixArray3D<complex> rX4 = rhoX4;
      IdefixArray3D<complex> kIR = kernelIndRhat;
      IdefixArray3D<complex> kIPhi = kernelIndPhihat;
      idefix_for("SGP2D_KernelProductInd", 0, nz, 0, kyLocal, 0, nPad,
        KOKKOS_LAMBDA(int k, int j, int i) {
          const complex s = rX(k,j,i);
          rX(k,j,i) = -gravCst*kR(k,j,i)*s;
          rX2(k,j,i) = -gravCst*kPhi(k,j,i)*s;
          rX3(k,j,i) = -gravCst*kIR(k,j,i)*s;
          rX4(k,j,i) = -gravCst*kIPhi(k,j,i)*s;
        });
    } else {
      idefix_for("SGP2D_KernelProduct", 0, nz, 0, kyLocal, 0, nPad,
        KOKKOS_LAMBDA(int k, int j, int i) {
          const complex s = rX(k,j,i);
          rX(k,j,i) = -gravCst*kR(k,j,i)*s;
          rX2(k,j,i) = -gravCst*kPhi(k,j,i)*s;
        });
    }
  }

  // --- 6+7. Backward chain and extraction, one component at a time
  BackwardComponent(rhoX, forcePadR, forceR);
  BackwardComponent(rhoX2, forcePadPhi, forcePhi);
  if(indirectTerm) {
    BackwardComponent(rhoX3, forcePadIndR, forceIndR);
    BackwardComponent(rhoX4, forcePadIndPhi, forceIndPhi);
  }

  elapsedTime += timer.seconds();
  idfx::popRegion();
}

// The backward chain of one force component: log-r inverse (in place),
// to the wrapped spectral window (a local wrap-copy plus the reshape at
// nproc > 1; a single strided copy at one rank), phi inverse onto the
// wrapped real slab, then the extraction onto the physical cells (the
// wrapped window holds exactly this rank's own cells, so the extraction
// is the identity ordinal map).
void SelfGravityPolar2D::BackwardComponent(const IdefixArray3D<complex> &pencil,
                                           const IdefixArray3D<real> &forcePad,
                                           const IdefixArray3D<real> &force) {
  idfx::pushRegion("SelfGravityPolar2D::BackwardComponent");
  const int nz = data->np_int[KDIR];
  const int nPad = 2*nR;
  const int nRLoc = nR;
  const int kyLoc = kyLocal;

  fftR->Backward(pencil, pencil, 1.0/nPad);
  if(transposeWrap) {
    // Local wrap-copy into the wrapped pencil, then the reshape to the
    // wrapped spectral window (the slab layout, ready for the phi inverse)
    const IdefixArray3D<complex> rX = pencil;
    IdefixArray3D<complex> rXW = rhoXW;
    idefix_for("SGP2D_WrapCopy", 0, nz, 0, kyLoc, 0, nRLoc,
      KOKKOS_LAMBDA(int k, int j, int i) {
        rXW(k,j,i) = rX(k,j,i+nRLoc);
      });
    transposeWrap->Forward(rhoXW, rhoYWrap);
  } else {
    // One rank: the wrapped window is the pencil's upper half
    const IdefixArray3D<complex> rX = pencil;
    IdefixArray3D<complex> rW = rhoYWrap;
    const int nPhiHLoc = nPhiH;
    idefix_for("SGP2D_WrapCopy", 0, nz, 0, nPhiHLoc, 0, nRLoc,
      KOKKOS_LAMBDA(int k, int j, int i) {
        rW(k,j,i) = rX(k,j,i+nRLoc);
      });
  }
  fftPhiPadInv->Backward(rhoYWrap, forcePad, 1.0/nPhi);

  // Extraction: force(k,j,i) = forcePad(k-begK, j-begJ, i-begI)
  const IdefixArray3D<real> fp = forcePad;
  const IdefixArray3D<real> f = force;
  const int bK = data->beg[KDIR];
  const int bJ = data->beg[JDIR];
  const int bI = data->beg[IDIR];
  idefix_for("SGP2D_UnpackForce", bK, data->end[KDIR], bJ, data->end[JDIR],
                                  bI, data->end[IDIR],
    KOKKOS_LAMBDA(int k, int j, int i) {
      f(k, j, i) = fp(k - bK, j - bJ, i - bI);
    });
  idfx::popRegion();
}

// The mean aspect ratio of the flow: the count-harmonic mean of
// h = cs/(Omega_K r) over all active cells. Both the sum of 1/h and the
// cell count are reduced across all ranks: the mean must be a global
// quantity, identical for every decomposition (the reference
// implementation reduced locally, which is only correct on one rank).
real SelfGravityPolar2D::ComputeMeanAspectRatio() {
  #ifdef ISOTHERMAL
  IDEFIX_ERROR("SelfGravityPolar2D: the mean aspect ratio requires the gas "
               "pressure; unavailable with the isothermal EOS.");
  return aspectRatio;
  #else
  IdefixArray4D<real> Vc = data->hydro->Vc;
  IdefixArray1D<real> r = data->x[IDIR];
  const int nI = data->np_int[IDIR];
  const int nJ = data->np_int[JDIR];
  const int nK = data->np_int[KDIR];
  const int bI = data->beg[IDIR];
  const int bJ = data->beg[JDIR];
  const int bK = data->beg[KDIR];
  real invHSum = 0.0;
  Kokkos::parallel_reduce("SGP2D_MeanAspectRatio", nI*nJ*nK,
    KOKKOS_LAMBDA(const int& idx, real& lsum) {
      const int i = idx % nI;
      const int j = (idx / nI) % nJ;
      const int k = idx / (nI*nJ);
      const real R = r(i + bI);
      const real omegaK = pow(R, -1.5);
      const real cs = sqrt(Vc(PRS, k+bK, j+bJ, i+bI)/Vc(RHO, k+bK, j+bJ, i+bI));
      lsum += omegaK*R/cs;   // 1/h at this cell
    }, Kokkos::Sum<real>(invHSum));
  real cellCount = static_cast<real>(nI*nJ*nK);
  #ifdef WITH_MPI
  real reduceBuf[2] = {invHSum, cellCount};
  MPI_Allreduce(MPI_IN_PLACE, reduceBuf, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  invHSum = reduceBuf[0];
  cellCount = reduceBuf[1];
  #endif
  return cellCount/invHSum;
  #endif
}

void SelfGravityPolar2D::AddSelfGravityPotential(IdefixArray3D<real> &) {
  IDEFIX_ERROR("SelfGravityPolar2D: this solver computes a body force, not a "
               "potential (HasPotential() is false).");
}

void SelfGravityPolar2D::EnrollUserDefBoundary(Laplacian::UserDefBoundaryFunc) {
  IDEFIX_ERROR("SelfGravityPolar2D: this solver computes a body force and "
               "carries no boundary machinery.");
}

void SelfGravityPolar2D::AddSelfGravityForce(IdefixArray4D<real> &bodyForce) {
  idfx::pushRegion("SelfGravityPolar2D::AddSelfGravityForce");
  IdefixArray4D<real> bf = bodyForce;
  IdefixArray3D<real> fR = forceR;
  IdefixArray3D<real> fPhi = forcePhi;
  IdefixArray3D<real> fIR = forceIndR;
  IdefixArray3D<real> fIPhi = forceIndPhi;
  const bool useInd = indirectTerm;
  idefix_for("SGP2D_AddForce", data->beg[KDIR], data->end[KDIR],
                                data->beg[JDIR], data->end[JDIR],
                                data->beg[IDIR], data->end[IDIR],
    KOKKOS_LAMBDA(int k, int j, int i) {
      bf(IDIR, k, j, i) += fR(k, j, i);
      bf(JDIR, k, j, i) += fPhi(k, j, i);
      if(useInd) {
        bf(IDIR, k, j, i) += fIR(k, j, i);
        bf(JDIR, k, j, i) += fIPhi(k, j, i);
      }
    });
  idfx::popRegion();
}

void SelfGravityPolar2D::ShowConfig() {
  idfx::cout << "SelfGravityPolar2D: Using the log-polar spectral disc solver "
             << "(local transforms, single pencil transpose, padded radial "
             << "convolution, body force output)." << std::endl;
  idfx::cout << "SelfGravityPolar2D: Bessel force kernel with aspectRatio = "
             << aspectRatio << " (H/r)." << std::endl;
  if(indirectTerm) {
    idfx::cout << "SelfGravityPolar2D: indirect term enabled." << std::endl;
  }
  if(kernelUpdateSteps > 0) {
    idfx::cout << "SelfGravityPolar2D: kernels updated every "
               << kernelUpdateSteps << " solves (mean aspect ratio of the "
               << "flow, rebuild tolerance 1e-3)." << std::endl;
  }
  if(skipSelfGravity > 1) {
    idfx::cout << "SelfGravityPolar2D: self-gravity forces will be updated "
               << "every " << skipSelfGravity << " cycles." << std::endl;
  }
}

#endif // WITH_HEFFTE
