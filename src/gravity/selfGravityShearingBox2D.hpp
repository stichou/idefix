// ***********************************************************************************
// Idefix MHD astrophysical code
//
// Source file src/gravity/selfGravityShearingBox2D.hpp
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

#ifndef GRAVITY_SELFGRAVITYSHEARINGBOX2D_HPP_
#define GRAVITY_SELFGRAVITYSHEARINGBOX2D_HPP_

#include <array>
#include <memory>

#include "selfGravity.hpp"
#include "localFft.hpp"
#include "shearRemap.hpp"
#include "spectralTranspose.hpp"

#ifdef WITH_MPI
#include "mpi.hpp"
#endif

class SelfGravityShearingBox2D final : public SelfGravity {
 public:
  enum KernelType { RAZOR, BESSEL };

  void Init(Input &, DataBlock *) override;
  void ShowConfig() override;
  void SolvePoisson() override;
  void AddSelfGravityPotential(IdefixArray3D<real> &) override;
  void EnrollUserDefBoundary(Laplacian::UserDefBoundaryFunc myFunc) override;

  void EnforceShearingBoxPhi(real t, int dir, BoundarySide side, IdefixArray3D<real> &);
  void EnforcePeriodic(int dir, BoundarySide side, IdefixArray3D<real> &);

  // Self-gravity potential with ghost cells (for diagnostics, e.g. the
  // eigenmode exactness test of test/SelfGravity/ShearingWave)
  IdefixArray3D<real> GetPhi() { return phi; }

 private:
  void CheckCompatibility();
  void SetBoundaries(IdefixArray3D<real> &);

  // Compact (SAFI) pipeline: local batched transforms + a single pencil
  // transpose (the only communicating stage). The shear is handled exactly
  // by spectral phases (SAFI): the unshear multiplies the y-spectrum of
  // each x-column by exp(+i ky delta(x)) while x is still real, and the
  // re-shear applies the conjugate phase on the way back. This replaces
  // the interpolated remap of the original solver: no interpolation
  // anywhere in the solve.
  std::unique_ptr<LocalFft> fftY;      ///< y r2c on the local slab
  std::unique_ptr<LocalFft> fftYinv;   ///< y c2r on the local slab
  std::unique_ptr<LocalFft> fftX;      ///< x c2c on the pencil
  std::unique_ptr<SpectralTranspose> transpose;  ///< slab <-> pencil

  // Packed local active arrays (no ghost cells), following the input box layout
  IdefixArray3D<real> rho;            ///< packed density, then the packed potential
  IdefixArray3D<real> ghostScratch;  ///< work array for the shear-periodic ghost fill
  // Potential with ghost cells
  IdefixArray3D<real> phi;
  // y-spectral slab: (1, Ny/2+1, nx_loc) complex; the x transform runs on
  // it directly when nproc(X1) = 1 (it aliases the pencil)
  IdefixArray3D<complex> rhoY;
  // x/y-spectral pencil: (1, ky_loc, Nx) complex, x full per rank
  IdefixArray3D<complex> rhoX;

  int kyOffset{0};  ///< global index of the first ky mode of the local pencil
  int kyLocal{0};   ///< number of ky modes of the local pencil

  KernelType kernelType{RAZOR};
  real lambda{0.0};       ///< softening length of the razor-thin disc kernel
  real eta{1.0};          ///< vertical smoothing parameter of the Bessel kernel
  real scaleHeight{0.0};  ///< disc scale height H
  real sbS{0.0};          ///< shear rate (from [Hydro] shearingBox)

  #ifdef WITH_MPI
  Mpi mpi;
  #endif
};

#endif // GRAVITY_SELFGRAVITYSHEARINGBOX2D_HPP_
