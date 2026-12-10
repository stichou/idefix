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
  const real h2 = aspectRatio*aspectRatio;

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

  // Push each table's local slice through the padded forward chain
  auto rhoPadMirror = Kokkos::create_mirror_view(rhoPad);
  for(int which = 0; which < 2; which++) {
    for(int k = 0; k < nz; k++) {
      for(int j = 0; j < nPhi; j++) {
        for(int i = 0; i < nPadLoc; i++) {
          rhoPadMirror(k,j,i) = (which == 0) ? kR(j, 2*xoff + i)
                                             : kPhi(j, 2*xoff + i);
        }
      }
    }
    Kokkos::deep_copy(rhoPad, rhoPadMirror);
    fftPhiPad->Forward(rhoPad, rhoYPad);
    if(transposePad) transposePad->Forward(rhoYPad, rhoX);
    fftR->Forward(rhoX, rhoX);
    IdefixArray3D<complex> khat = (which == 0) ? kernelRhat : kernelPhihat;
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

  // --- 1. Pack the active density into the compact slab
  IdefixArray4D<real> Vc = data->hydro->Vc;
  IdefixArray3D<real> rhoLocal = rho;
  idefix_for("SGP2D_PackRho", data->beg[KDIR], data->end[KDIR],
                              data->beg[JDIR], data->end[JDIR],
                              data->beg[IDIR], data->end[IDIR],
    KOKKOS_LAMBDA(int k, int j, int i) {
      rhoLocal(k - data->beg[KDIR], j - data->beg[JDIR],
               i - data->beg[IDIR]) = Vc(RHO, k, j, i);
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
    idefix_for("SGP2D_PadCopy", 0, nz, 0, kyLocal, 0, nPad,
      KOKKOS_LAMBDA(int k, int j, int i) {
        rX(k,j,i) = (i < nR) ? rXC(k,j,i) : complex(0.0, 0.0);
      });
  } else {
    // One rank: local pad-copy from the spectral slab into the pencil
    IdefixArray3D<complex> rY = rhoY;
    IdefixArray3D<complex> rX = rhoX;
    idefix_for("SGP2D_PadCopy", 0, nz, 0, nPhiH, 0, nPad,
      KOKKOS_LAMBDA(int k, int j, int i) {
        rX(k,j,i) = (i < nR) ? rY(k,j,i) : complex(0.0, 0.0);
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
    idefix_for("SGP2D_KernelProduct", 0, nz, 0, kyLocal, 0, nPad,
      KOKKOS_LAMBDA(int k, int j, int i) {
        const complex s = rX(k,j,i);
        rX(k,j,i) = -gravCst*kR(k,j,i)*s;
        rX2(k,j,i) = -gravCst*kPhi(k,j,i)*s;
      });
  }

  // --- 6. Backward chain: log-r inverse (in place), transpose back to the
  // padded spectral slab (an alias at one rank), phi inverse onto the
  // padded real slab.
  fftR->Backward(rhoX, rhoX, 1.0/nPad);
  if(transposeWrap) {
    // Local wrap-copy into the wrapped pencil, then the reshape to the
    // wrapped spectral window (the slab layout, ready for the phi inverse)
    IdefixArray3D<complex> rX = rhoX;
    IdefixArray3D<complex> rXW = rhoXW;
    idefix_for("SGP2D_WrapCopyR", 0, nz, 0, kyLocal, 0, nR,
      KOKKOS_LAMBDA(int k, int j, int i) {
        rXW(k,j,i) = rX(k,j,i+nR);
      });
    transposeWrap->Forward(rhoXW, rhoYWrap);
  } else {
    // One rank: the wrapped window is the pencil's upper half
    IdefixArray3D<complex> rX = rhoX;
    IdefixArray3D<complex> rW = rhoYWrap;
    idefix_for("SGP2D_WrapCopyR", 0, nz, 0, nPhiH, 0, nR,
      KOKKOS_LAMBDA(int k, int j, int i) {
        rW(k,j,i) = rX(k,j,i+nR);
      });
  }
  fftPhiPadInv->Backward(rhoYWrap, forcePadR, 1.0/nPhi);
  fftR->Backward(rhoX2, rhoX2, 1.0/nPad);
  if(transposeWrap) {
    IdefixArray3D<complex> rX2 = rhoX2;
    IdefixArray3D<complex> rXW = rhoXW;
    idefix_for("SGP2D_WrapCopyPhi", 0, nz, 0, kyLocal, 0, nR,
      KOKKOS_LAMBDA(int k, int j, int i) {
        rXW(k,j,i) = rX2(k,j,i+nR);
      });
    transposeWrap->Forward(rhoXW, rhoYWrap);
  } else {
    IdefixArray3D<complex> rX2 = rhoX2;
    IdefixArray3D<complex> rW = rhoYWrap;
    idefix_for("SGP2D_WrapCopyPhi", 0, nz, 0, nPhiH, 0, nR,
      KOKKOS_LAMBDA(int k, int j, int i) {
        rW(k,j,i) = rX2(k,j,i+nR);
      });
  }
  fftPhiPadInv->Backward(rhoYWrap, forcePadPhi, 1.0/nPhi);

  // --- 7. Extract the wrapped half [Nr, 2Nr) onto the physical cells. The
  // physical global cell xoff+m maps to the padded index nR+xoff+m, which
  // lies inside the local padded slab [2*xoff, 2*xoff+2*Nr_loc) since
  // xoff + Nr_loc <= nR: the local index is m + nR - xoff.
  IdefixArray3D<real> fR = forceR;
  IdefixArray3D<real> fPhi = forcePhi;
  IdefixArray3D<real> fpR = forcePadR;
  IdefixArray3D<real> fpPhi = forcePadPhi;
  idefix_for("SGP2D_UnpackForce", data->beg[KDIR], data->end[KDIR],
                                  data->beg[JDIR], data->end[JDIR],
                                  data->beg[IDIR], data->end[IDIR],
    KOKKOS_LAMBDA(int k, int j, int i) {
      const int m = i - data->beg[IDIR];
      const int jLoc = j - data->beg[JDIR];
      fR(k, j, i) = fpR(k - data->beg[KDIR], jLoc, m);
      fPhi(k, j, i) = fpPhi(k - data->beg[KDIR], jLoc, m);
    });

  elapsedTime += timer.seconds();
  idfx::popRegion();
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
  idefix_for("SGP2D_AddForce", data->beg[KDIR], data->end[KDIR],
                                data->beg[JDIR], data->end[JDIR],
                                data->beg[IDIR], data->end[IDIR],
    KOKKOS_LAMBDA(int k, int j, int i) {
      bf(IDIR, k, j, i) += fR(k, j, i);
      bf(JDIR, k, j, i) += fPhi(k, j, i);
    });
  idfx::popRegion();
}

void SelfGravityPolar2D::ShowConfig() {
  idfx::cout << "SelfGravityPolar2D: Using the log-polar spectral disc solver "
             << "(local transforms, single pencil transpose, padded radial "
             << "convolution, body force output)." << std::endl;
  idfx::cout << "SelfGravityPolar2D: Bessel force kernel with aspectRatio = "
             << aspectRatio << " (H/r)." << std::endl;
  if(skipSelfGravity > 1) {
    idfx::cout << "SelfGravityPolar2D: self-gravity forces will be updated "
               << "every " << skipSelfGravity << " cycles." << std::endl;
  }
}

#endif // WITH_HEFFTE
