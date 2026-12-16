// ***********************************************************************************
// Idefix MHD astrophysical code
//
// Source file src/gravity/selfGravityPolar2D.hpp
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

#ifndef GRAVITY_SELFGRAVITYPOLAR2D_HPP_
#define GRAVITY_SELFGRAVITYPOLAR2D_HPP_

#include <array>
#include <memory>

#include "selfGravity.hpp"
#include "localFft.hpp"
#include "spectralTranspose.hpp"

#ifdef WITH_MPI
#include "mpi.hpp"
#endif

// Log-polar spectral self-gravity for a two-dimensional disc, as a body force
// (no potential: the force kernels are convolved directly with the surface
// density). Follows the method of Rendon Restrepo et al (2026): in the
// variables (x = ln r, phi), both force integrals are convolutions with an
// axisymmetric kernel; the radial (log) direction is zero-padded to 2*Nr so
// the cyclic FFT convolution recovers the linear one, and the azimuthal
// direction is periodic. The pipeline operates on padded ky-pencils:
//
//   pack sigma into the padded slab (1, Nphi, 2*Nr_loc), zero above Nr
//   local phi-r2c                     -> (1, Nphi/2+1, 2*Nr_loc)
//   transpose to the ky pencils       -> (1, ky_loc, 2*Nr)  [the only
//      communication; at one rank the pencil aliases the spectral slab]
//   local padded-log-r c2c (in place)
//   multiply by the precomputed force-kernel transforms (K_r, K_phi)
//   mirrored backward chain (r-inverse 1/(2Nr), transpose, phi-c2r 1/Nphi)
//   extract the wrapped half [Nr, 2Nr) -> the physical force components
//
// The kernels are built once (and on aspect-ratio updates) on the host - they
// involve cyl_bessel_k, a host-only function - replicated on every rank, and
// transformed through the very same pipeline, so the discrete kernel
// transform is exactly consistent with the density transform.
class SelfGravityPolar2D final : public SelfGravity {
 public:
  // The force kernel prescription (the [SelfGravity] kernel option). The
  // Bessel kernel of Rendon Restrepo et al. (2026) is implemented; the
  // razor-thin and smoothing-length prescriptions are reserved slots
  // (see the kernel option parsing): adding one is a matter of extending
  // the enum and the kernel build in BuildForceKernels - the pipeline,
  // the indirect term and the update machinery are
  // prescription-independent.
  enum KernelType { BESSEL, RAZOR_THIN, SMOOTHING };

  void Init(Input &, DataBlock *) override;
  void ShowConfig() override;
  void SolvePoisson() override;
  void AddSelfGravityPotential(IdefixArray3D<real> &) override;
  void EnrollUserDefBoundary(Laplacian::UserDefBoundaryFunc myFunc) override;
  bool HasPotential() const override { return false; }
  void AddSelfGravityForce(IdefixArray4D<real> &bodyForce) override;

  // The force components on the active + ghost cells, for diagnostics
  // (e.g. parity tests against reference implementations)
  IdefixArray3D<real> GetForceR() { return forceR; }
  IdefixArray3D<real> GetForcePhi() { return forcePhi; }
  IdefixArray3D<real> GetForceIndR() { return forceIndR; }
  IdefixArray3D<real> GetForceIndPhi() { return forceIndPhi; }

  // Internal machinery. These are deliberately public, not private: their
  // bodies contain extended (__host__ __device__) lambdas referencing class
  // members, and nvcc rejects such lambdas when the enclosing member
  // function has private or protected access (CPU compilers accept them,
  // which is why this only surfaces on CUDA builds). Treat them as
  // implementation details; the only intended entries are Init and the
  // SelfGravity interface above.
  void CheckCompatibility();
  void BuildForceKernels();
  real ComputeMeanAspectRatio();
  void BackwardComponent(const IdefixArray3D<complex> &pencil,
                         const IdefixArray3D<real> &forcePad,
                         const IdefixArray3D<real> &force);

 private:
  std::unique_ptr<LocalFft> fftPhi;     ///< phi r2c on the compact slab
  std::unique_ptr<LocalFft> fftPhiPad;  ///< phi r2c on the padded slab
  std::unique_ptr<LocalFft> fftPhiPadInv;  ///< phi c2r on the padded slab
  std::unique_ptr<LocalFft> fftR;        ///< padded log-r c2c on the pencil
  // compact spectral slab -> head of the padded pencil
  std::unique_ptr<SpectralTranspose> transposeC;
  // padded spectral slab -> padded pencil (the kernel transforms)
  std::unique_ptr<SpectralTranspose> transposePad;
  // padded pencil -> wrapped spectral window (the backward chain: each rank
  // receives the wrapped half of its own physical cells)
  std::unique_ptr<SpectralTranspose> transposeWrap;

  // Compact local slab, input box layout: (1, Nphi, Nr_loc)
  IdefixArray3D<real> rho;
  // Compact local spectral slab: (1, Nphi/2+1, Nr_loc) complex
  IdefixArray3D<complex> rhoY;
  // Padded local slabs: (1, Nphi, 2*Nr_loc); the real one holds the padded
  // forces (and the kernel tables at build time), the complex one is the
  // transpose-back target and aliases the pencil at one rank
  IdefixArray3D<real> rhoPad;
  IdefixArray3D<complex> rhoYPad;
  // Wrapped spectral window: (1, Nphi/2+1, Nr_loc) complex - the transpose
  // target of the backward chain at nproc > 1 (aliases the pencil at 1)
  IdefixArray3D<complex> rhoYWrap;
  // Padded ky pencils: (1, ky_loc, 2*Nr) complex, full log-r per rank
  IdefixArray3D<complex> rhoX;    ///< radial force component
  IdefixArray3D<complex> rhoX2;   ///< azimuthal force component
  // Indirect-term pencils (allocated only when the indirect term is on)
  IdefixArray3D<complex> rhoX3;
  IdefixArray3D<complex> rhoX4;
  // Compact pencil (1, ky_loc, Nr) - the transpose target on the way in;
  // wrapped pencil (1, ky_loc, Nr) - the transpose source on the way out.
  // Only allocated at nproc > 1 (the one-rank path uses local copies).
  IdefixArray3D<complex> rhoXC;
  IdefixArray3D<complex> rhoXW;
  // Padded real output slabs of the backward chain
  IdefixArray3D<real> forcePadR;
  IdefixArray3D<real> forcePadPhi;
  // The force components on the ghost-padded grid
  IdefixArray3D<real> forceR;
  IdefixArray3D<real> forcePhi;
  // Indirect-term force components (allocated only when enabled)
  IdefixArray3D<real> forceIndR;
  IdefixArray3D<real> forceIndPhi;
  IdefixArray3D<real> forcePadIndR;
  IdefixArray3D<real> forcePadIndPhi;

  // Force-kernel transforms on the pencil layout, one per component;
  // the indirect-term kernels (allocated only when enabled) are uniform
  // softening kernels: all the physics reduces to the scalar prefactor
  // Lambda = sqrt(2) d/pi L(d^2/4) with d = 1/h (constant)
  IdefixArray3D<complex> kernelRhat;
  IdefixArray3D<complex> kernelPhihat;
  IdefixArray3D<complex> kernelIndRhat;
  IdefixArray3D<complex> kernelIndPhihat;

  KernelType kernelType{BESSEL};
  real aspectRatio{0.0};        ///< disc aspect ratio H/r used by the kernels
  real aspectRatioKernel{0.0};  ///< the aspect ratio the kernels were built with
  bool indirectTerm{false};     ///< include the indirect force
  int kernelUpdateSteps{0};    ///< rebuild the kernels every n solves (0: never)
  int64_t solveCount{0};       ///< number of SolvePoisson calls
  real sbS{0.0};           ///< shear rate (unused; from [Hydro] shearingBox)

  int nrLoc{0};    ///< local radial cell count
  int nR{0};       ///< global radial cell count
  int nPhi{0};     ///< global azimuthal cell count
  int nPhiH{0};    ///< Nphi/2+1
  int kyOffset{0}; ///< global index of the first ky mode of the local pencil
  int kyLocal{0};  ///< number of ky modes of the local pencil

  #ifdef WITH_MPI
  Mpi mpi;
  #endif
};

#endif // GRAVITY_SELFGRAVITYPOLAR2D_HPP_
