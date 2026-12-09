#!/usr/bin/env python3
######################################################################################
# Idefix MHD astrophysical code
#
# Source file test/SelfGravity/validateVerticalSolver.py
#
# Last modified : 11/2026
#
# Licensed under CeCILL 2.1 License, see COPYING for more information
######################################################################################

"""
Standalone numerical validation of the per-mode vertical self-gravity solve on
the 2Nz analytic (doubled) grid, with the kink and Euler-Maclaurin (EM)
boundary corrections.

The raw doubled-grid convolution of the mirror-filled analytic kernel with the
zero-padded density is the composite midpoint rule for the box-restricted
integral
    Phi(z_i) = 4 pi G * int_a^b g_k(z_i - z') rho(z') dz',
which is only 2nd order accurate, for two reasons:
  - the kernel has a slope kink at d = 0, giving a LOCAL O(h^2) error
    independent of k, corrected by  Phi += h^2/12 * 4 pi G * rho
    (mode-independent: applicable once in 3D real space);
  - the midpoint rule misses the Euler-Maclaurin endpoint term
    h^2/24 [f'(b) - f'(a)], corrected per mode from inside-the-box
    3-cell quadratic edge stencils.
With both corrections the method is clean 4th order for any profile,
truncated or vacuum. This script is the port of the reference implementation
of the method specification; it also cross-checks the closed-form kernel
used by the C++ solver (the exact z-DFT of the packed kernel table) and the
padding-offset independence of the raw convolution.

Note on 4 pi G: every term of the solve (raw convolution, kink and EM
corrections) carries the same 4 pi G factor, as in the C++ solver where it
enters at the kernel multiply. The specification's reference implementation
hard-codes 4 pi G = 1 into the raw convolution; this port generalises it.

Run with:  python3 validateVerticalSolver.py   (no dependencies)

DEPRECATION NOTE: this is a development-validation script (pure Python,
no Idefix dependency, no comparison with Idefix outputs). It is not part
of the final test suite and is scheduled for removal once the
verification phase is over; kept for now as a debugging reference.
"""

import math
import sys

LZ = 6.0  # box height
LW = 1.1 * LZ  # VGF window half-width (only for the D2/D4 variants)
FOUR_PI_G = 1.0

ERRORS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}: {name}" + (f" ({detail})" if detail else ""))
    if not ok:
        ERRORS.append(name)


# ---------------------------------------------------------------
# FFT: iterative radix-2, forward exp(-i theta), inverse normalized
# ---------------------------------------------------------------
def fft(a, inv):
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    ln = 1
    while ln < n:
        ang = math.pi / ln * (1.0 if inv else -1.0)  # twiddle e^{-i pi/ln}
        wr, wi = math.cos(ang), math.sin(ang)
        i = 0
        while i < n:
            cr, ci = 1.0, 0.0
            for k2 in range(i, i + ln):
                ar, ai = a[k2]
                br, bi = a[k2 + ln]
                yr = br * cr - bi * ci
                yi = br * ci + bi * cr
                a[k2] = (ar + yr, ai + yi)
                a[k2 + ln] = (ar - yr, ai - yi)
                cr, ci = cr * wr - ci * wi, cr * wi + ci * wr
            i += 2 * ln
        ln *= 2
    if inv:
        for i in range(n):
            a[i] = (a[i][0] / n, a[i][1] / n)


def km(m, M, h):
    # signed angular frequency of DFT bin m
    return 2.0 * math.pi * (m if m <= M // 2 else m - M) / (M * h)


# ---------------------------------------------------------------
# kernels
# ---------------------------------------------------------------
def gk(d, k):
    if k == 0.0:
        return abs(d) / 2.0
    return -math.exp(-k * abs(d)) / (2.0 * k)


def ghat(om, k):
    # RRG Eq. 14 (only needed for the D2/D4 variants)
    if k == 0.0:
        if om == 0.0:
            return LW * LW / 2.0
        return (om * LW * math.sin(om * LW) + math.cos(om * LW) - 1.0) / (om * om)
    if om == 0.0:
        return -(1.0 - math.exp(-k * LW)) / (k * k)
    return -(
        math.exp(-k * LW) * ((om / k) * math.sin(om * LW) - math.cos(om * LW)) + 1.0
    ) / (k * k + om * om)


def kern_a2(Nz, k):
    # analytic table, mirror fill (even about j=0 and j=Nz)
    M = 2 * Nz
    h = LZ / Nz
    return [gk(min(j, M - j) * h, k) for j in range(M)]


def kern_d2(Nz, k):
    # folded exact-weights variant
    M4 = 4 * Nz
    h = LZ / Nz
    w = [(ghat(km(m, M4, h), k), 0.0) for m in range(M4)]
    fft(w, True)
    K4 = [c[0] for c in w]
    return [K4[min(j, 2 * Nz - j)] / h for j in range(2 * Nz)]


def conv2(Nz, kern, rho, offset=None):
    # doubled-grid convolution; offset defaults to Nz/2 (any offset that keeps
    # the box inside the doubled grid gives the same in-box values)
    M = 2 * Nz
    h = LZ / Nz
    if offset is None:
        offset = Nz // 2
    rp = [0.0] * M
    for j in range(Nz):
        rp[offset + j] = rho[j]
    fr = [(x, 0.0) for x in rp]
    fft(fr, False)
    fk = [(x, 0.0) for x in kern]
    fft(fk, False)
    pr = [
        (
            fr[i][0] * fk[i][0] - fr[i][1] * fk[i][1],
            fr[i][0] * fk[i][1] + fr[i][1] * fk[i][0],
        )
        for i in range(M)
    ]
    fft(pr, True)
    return [pr[offset + j][0] * h * FOUR_PI_G for j in range(Nz)]


def conv4(Nz, k, rho):
    # full 4Nz exact-weights solve (the historical padded spectral method)
    M4 = 4 * Nz
    h = LZ / Nz
    off = 3 * Nz // 2
    r4 = [0.0] * M4
    for j in range(Nz):
        r4[off + j] = rho[j]
    fr = [(x, 0.0) for x in r4]
    fft(fr, False)
    pr = [
        (fr[m][0] * ghat(km(m, M4, h), k), fr[m][1] * ghat(km(m, M4, h), k))
        for m in range(M4)
    ]
    fft(pr, True)
    return [pr[off + j][0] * FOUR_PI_G for j in range(Nz)]


# ---------------------------------------------------------------
# closed-form kernel of the C++ solver (exact z-DFT of the packed table)
# ---------------------------------------------------------------
def closed_form_G2(m, Nz, k):
    M = 2 * Nz
    dz = LZ / Nz
    theta = 2.0 * math.pi * (m if m < M - m else m - M) / M  # signed, even kernel
    if k == 0.0:
        s = 0.0
        for q in range(1, Nz):
            s += q * math.cos(theta * q)
        return dz * dz * s
    kmod = k
    w = math.exp(-kmod * dz)
    cq = w * math.cos(theta)
    sq = w * math.sin(theta)
    wN = math.exp(-kmod * LZ) * (1.0 if m % 2 == 0 else -1.0)
    numRe = cq - wN
    denRe = 1.0 - cq
    den = denRe * denRe + sq * sq
    Sre = (numRe * denRe - sq * sq) / den
    return -dz / (2.0 * kmod) * (1.0 + 2.0 * Sre)


def solve_mode_closed_form(Nz, k, rho):
    # the raw convolution computed the way the C++ solver does it:
    # multiply the z-DFT of the (offset-0) padded density by the closed-form
    # kernel, inverse transform, truncate
    M = 2 * Nz
    rp = [0.0] * M
    for j in range(Nz):
        rp[j] = rho[j]
    fr = [(x, 0.0) for x in rp]
    fft(fr, False)
    pr = [
        (fr[m][0] * closed_form_G2(m, Nz, k), fr[m][1] * closed_form_G2(m, Nz, k))
        for m in range(M)
    ]
    fft(pr, True)
    return [pr[j][0] * FOUR_PI_G for j in range(Nz)]


# ---------------------------------------------------------------
# corrections
# ---------------------------------------------------------------
def edge_fit(rho, h):
    rb = (15 * rho[-1] - 10 * rho[-2] + 3 * rho[-3]) / 8.0
    db = (2 * rho[-1] - 3 * rho[-2] + rho[-3]) / h
    ra = (15 * rho[0] - 10 * rho[1] + 3 * rho[2]) / 8.0
    da = -(2 * rho[0] - 3 * rho[1] + rho[2]) / h
    return ra, da, rb, db


def edge_fit_bad(rho, h):
    # zero-padded straddling differences (the known failure mode)
    rb = rho[-1]
    db = (0.0 - rho[-1]) / h
    ra = rho[0]
    da = (rho[0] - 0.0) / h
    return ra, da, rb, db


def em_corr(rho, h, k, bad_stencil=False):
    ra, da, rb, db = (edge_fit_bad if bad_stencil else edge_fit)(rho, h)
    a, b = -LZ / 2.0, LZ / 2.0
    out = []
    for j in range(len(rho)):
        z = a + (j + 0.5) * h
        if k == 0.0:
            fb = 0.5 * rb + 0.5 * (b - z) * db
            fa = -0.5 * ra + 0.5 * (z - a) * da
        else:
            fb = 0.5 * math.exp(-k * (b - z)) * rb + gk(z - b, k) * db
            fa = -0.5 * math.exp(-k * (z - a)) * ra + gk(z - a, k) * da
        out.append((h * h / 24.0) * FOUR_PI_G * (fb - fa))
    return out


def solve_mode(
    Nz, k, rho, variant="a2", corrections=True, bad_stencil=False, kink_sign=+1.0
):
    """Full vertical solve for one horizontal mode. Returns phi[0..Nz-1]."""
    h = LZ / Nz
    if variant == "d2":
        return conv2(Nz, kern_d2(Nz, k), rho)
    if variant == "d4":
        return conv4(Nz, k, rho)
    phi = conv2(Nz, kern_a2(Nz, k), rho)
    if not corrections:
        return phi
    kc = kink_sign * (h * h / 12.0) * FOUR_PI_G
    em = em_corr(rho, h, k, bad_stencil)
    return [phi[j] + kc * rho[j] + em[j] for j in range(Nz)]


# ---------------------------------------------------------------
# references: kink-split composite Simpson of the box-restricted integral
# ---------------------------------------------------------------
def phi_ref(rho_func, k, z_cells, box=(-LZ / 2.0, LZ / 2.0), npan=2**15):
    a, b = box
    out = []
    for z in z_cells:
        # Simpson on [a, z] and [z, b] (the integrand has a kink at z' = z)
        tot = 0.0
        for x0, x1 in [(a, z), (z, b)]:
            n = npan
            hh = (x1 - x0) / n
            s = 0.0
            for i in range(n + 1):
                xx = x0 + i * hh
                f = gk(z - xx, k) * rho_func(xx)
                wgt = 1.0 if i in (0, n) else (4.0 if i % 2 == 1 else 2.0)
                s += wgt * f
            tot += s * hh / 3.0
        out.append(FOUR_PI_G * tot)
    return out


def l2(phi_num, phi_ref):
    # Phi tilde = Phi / min(Phi), each field by its own minimum
    pn = [p / min(phi_num) for p in phi_num]
    pr = [p / min(phi_ref) for p in phi_ref]
    eps = [abs(x - y) / y for x, y in zip(pn, pr, strict=True)]
    return math.sqrt(sum(e * e for e in eps) / len(eps))


def fitted_order(errs, nzs):
    import math as mt

    xs = [mt.log(n) for n in nzs]
    ys = [mt.log(e) for e in errs]
    n = len(xs)
    sx, sy = sum(xs), sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys, strict=True))
    return -(sxy - sx * sy / n) / (sxx - sx * sx / n)


def zcells(Nz):
    h = LZ / Nz
    return [-LZ / 2.0 + (j + 0.5) * h for j in range(Nz)]


# ===============================================================
# Acceptance tests
# ===============================================================
def test_fft_sanity():
    n = 16
    a = [((i * 7 + 3) % 11 / 11.0, (i * 5) % 13 / 13.0) for i in range(n)]
    b = list(a)
    fft(b, False)
    ref = []
    for m in range(n):
        sr, si = 0.0, 0.0
        for j in range(n):
            th = -2.0 * math.pi * m * j / n
            sr += a[j][0] * math.cos(th) - a[j][1] * math.sin(th)
            si += a[j][0] * math.sin(th) + a[j][1] * math.cos(th)
        ref.append((sr, si))
    err = max(abs(x[0] - y[0]) + abs(x[1] - y[1]) for x, y in zip(b, ref, strict=True))
    c = list(a)
    fft(c, False)
    fft(c, True)
    rt = max(abs(x[0] - y[0]) + abs(x[1] - y[1]) for x, y in zip(c, a, strict=True))
    check(
        "FFT sanity (direct DFT + roundtrip)",
        err < 1e-12 and rt < 1e-14,
        f"dft err {err:.1e}, roundtrip {rt:.1e}",
    )


def test_closed_form_kernel():
    # our C++ closed form == dz * DFT(mirror kernel) minus the j = Nz sample
    # (which the closed form omits; that sample is never probed by in-box
    # pairs, so it contributes exactly zero on the physical cells)
    worst = 0.0
    for Nz in [16, 32]:
        dz = LZ / Nz
        for k in [0.0, 0.7, 1.0, 2.9]:
            K = kern_a2(Nz, k)
            fk = [(x, 0.0) for x in K]
            fft(fk, False)
            for m in range(2 * Nz):
                expect = dz * fk[m][0] - dz * gk(Nz * dz, k) * (
                    1.0 if m % 2 == 0 else -1.0
                )
                worst = max(worst, abs(closed_form_G2(m, Nz, k) - expect))
    check(
        "closed-form kernel == DFT(mirror kernel) modulo the j=Nz sample",
        worst < 1e-10,
        f"max |diff| = {worst:.1e}",
    )


def test_offset_independence():
    # the raw convolution does not depend on the padding offset
    worst = 0.0
    for Nz in [32]:
        for k in [0.0, 1.3]:
            rho = [math.exp(-z * z / 2.0) for z in zcells(Nz)]
            base = conv2(Nz, kern_a2(Nz, k), rho, offset=Nz // 2)
            for off in [0, Nz // 4, Nz // 2]:
                alt = conv2(Nz, kern_a2(Nz, k), rho, offset=off)
                worst = max(
                    worst, max(abs(x - y) for x, y in zip(base, alt, strict=True))
                )
    check(
        "raw convolution is offset-independent",
        worst < 1e-13,
        f"max |diff| = {worst:.1e}",
    )


def test_closed_form_raw():
    # the C++ route (offset-0, closed-form kernel multiply) reproduces the
    # reference raw convolution
    worst = 0.0
    for Nz in [32]:
        for k in [0.0, 1.3]:
            rho = [math.exp(-z * z / 2.0) for z in zcells(Nz)]
            base = conv2(Nz, kern_a2(Nz, k), rho)
            cf = solve_mode_closed_form(Nz, k, rho)
            worst = max(worst, max(abs(x - y) for x, y in zip(base, cf, strict=True)))
    check(
        "closed-form route == reference raw convolution",
        worst < 1e-12,
        f"max |diff| = {worst:.1e}",
    )


def run_benchmarks():
    nzs = [16, 32, 64, 128, 256, 512]

    # B1: k = 0, truncated Gaussian, z0 = 2, sigma = 1
    print("\nB1 (k=0, truncated, z0=2, sigma=1):")
    errs = {"raw": [], "kink": [], "kinkem": [], "bad": [], "d2": []}
    for Nz in nzs:
        zc = zcells(Nz)
        rho = [math.exp(-((z - 2.0) ** 2) / 2.0) for z in zc]
        ref = phi_ref(lambda z: math.exp(-((z - 2.0) ** 2) / 2.0), 0.0, zc)
        raw = conv2(Nz, kern_a2(Nz, 0.0), rho)
        errs["raw"].append(l2(raw, ref))
        errs["kink"].append(
            l2(
                [p + (LZ / Nz) ** 2 / 12.0 * r for p, r in zip(raw, rho, strict=True)],
                ref,
            )
        )
        errs["kinkem"].append(l2(solve_mode(Nz, 0.0, rho), ref))
        em_bad = em_corr(rho, LZ / Nz, 0.0, bad_stencil=True)
        errs["bad"].append(
            l2(
                [
                    p + (LZ / Nz) ** 2 / 12.0 * r + e
                    for p, r, e in zip(raw, rho, em_bad, strict=True)
                ],
                ref,
            )
        )
        errs["d2"].append(l2(solve_mode(Nz, 0.0, rho, variant="d2"), ref))
        if Nz in (16, 256, 512):
            print(
                f"  Nz={Nz:4d}: raw {errs['raw'][-1]:.2e}  kink {errs['kink'][-1]:.2e}"
                f"  +EM {errs['kinkem'][-1]:.2e}  bad {errs['bad'][-1]:.2e}"
                f"  D2 {errs['d2'][-1]:.2e}"
            )
    o = fitted_order(errs["kinkem"], nzs)
    check("B1 order 4 (k=0 truncated)", abs(o - 4.0) < 0.1, f"order {o:.2f}")
    check(
        "B1 targets",
        abs(errs["kinkem"][0] - 4.43e-4) < 2e-5
        and abs(errs["kinkem"][4] - 5.49e-9) < 3e-10
        and abs(errs["kinkem"][5] - 3.36e-10) < 2e-11,
        f"16: {errs['kinkem'][0]:.2e}, 256: {errs['kinkem'][4]:.2e}, "
        f"512: {errs['kinkem'][5]:.2e}",
    )
    o_bad = fitted_order(errs["bad"], nzs)
    check("B1 bad stencil degrades to order ~1", o_bad < 1.3, f"order {o_bad:.2f}")
    check(
        "B1 bad stencil worse than no EM beyond Nz=32",
        errs["bad"][-1] > errs["kink"][-1],
        f"bad@512 {errs['bad'][-1]:.1e} vs kink@512 {errs['kink'][-1]:.1e}",
    )
    od2 = fitted_order(errs["d2"], nzs)
    check("B1 D2 stagnates at noisy order ~2", 1.5 < od2 < 2.5, f"order {od2:.2f}")

    # B2: k = 1, mildly truncated Gaussian, z0 = 0, sigma = 1
    print("\nB2 (k=1, mildly truncated):")
    errs = {"raw": [], "kinkem": []}
    nz2 = [16, 32, 64, 128, 256]
    for Nz in nz2:
        zc = zcells(Nz)
        rho = [math.exp(-z * z / 2.0) for z in zc]
        ref = phi_ref(lambda z: math.exp(-z * z / 2.0), 1.0, zc)
        errs["raw"].append(l2(conv2(Nz, kern_a2(Nz, 1.0), rho), ref))
        errs["kinkem"].append(l2(solve_mode(Nz, 1.0, rho), ref))
        if Nz in (16, 256):
            print(
                f"  Nz={Nz:4d}: raw {errs['raw'][-1]:.2e}  +kink+EM "
                f"{errs['kinkem'][-1]:.2e}"
            )
    o = fitted_order(errs["kinkem"], nz2)
    check("B2 order 4 (k=1 mildly truncated)", abs(o - 4.0) < 0.1, f"order {o:.2f}")
    check(
        "B2 targets",
        abs(errs["kinkem"][0] - 2.08e-4) < 1e-5
        and abs(errs["kinkem"][-1] - 2.44e-9) < 2e-10,
        f"16: {errs['kinkem'][0]:.2e}, 256: {errs['kinkem'][-1]:.2e}",
    )

    # B3/B4: vacuum Gaussians, sigma = 0.3
    print("\nB3/B4 (vacuum, sigma=0.3):")
    for k in [1.0, 0.0]:
        errs = {"raw": [], "kink": []}
        emmax = 0.0
        emNz = 256
        for Nz in nz2:
            zc = zcells(Nz)
            rho = [math.exp(-z * z / (2 * 0.3**2)) for z in zc]
            ref = phi_ref(
                lambda z: math.exp(-z * z / (2 * 0.3**2)), k, zc, box=(-12.0, 12.0)
            )
            raw = conv2(Nz, kern_a2(Nz, k), rho)
            errs["raw"].append(l2(raw, ref))
            if Nz == emNz:
                em = em_corr(rho, LZ / Nz, k)
                emmax = max(emmax, max(abs(e) for e in em))
            errs["kink"].append(
                l2(
                    [
                        p + (LZ / Nz) ** 2 / 12.0 * r
                        for p, r in zip(raw, rho, strict=True)
                    ],
                    ref,
                )
            )
            if Nz in (16, 256):
                print(
                    f"  k={k}: Nz={Nz:4d}: raw {errs['raw'][-1]:.2e}  "
                    f"+kink {errs['kink'][-1]:.2e}"
                )
        o = fitted_order(errs["kink"][-3:], nz2[-3:])
        check(
            f"B{'3' if k else '4'} order 4 (vacuum, k={k})",
            abs(o - 4.0) < 0.1,
            f"asymptotic order {o:.2f}",
        )
    check(
        "vacuum EM contribution below 1e-20", emmax < 1e-20, f"max |EM| = {emmax:.1e}"
    )

    # kink sign flip: order 2 with about twice the kink-only error
    errs_flip = []
    for Nz in nz2:
        zc = zcells(Nz)
        rho = [math.exp(-z * z / 2.0) for z in zc]
        ref = phi_ref(lambda z: math.exp(-z * z / 2.0), 1.0, zc)
        errs_flip.append(l2(solve_mode(Nz, 1.0, rho, kink_sign=-1.0), ref))
    o = fitted_order(errs_flip, nz2)
    # the raw errors of B2 at the same sizes (the flip roughly doubles them)
    raws = []
    for Nz in nz2:
        zc = zcells(Nz)
        rho = [math.exp(-z * z / 2.0) for z in zc]
        ref = phi_ref(lambda z: math.exp(-z * z / 2.0), 1.0, zc)
        raws.append(l2(conv2(Nz, kern_a2(Nz, 1.0), rho), ref))
    ratio = errs_flip[3] / raws[3]
    check(
        "kink sign flip gives order 2 with doubled error",
        abs(o - 2.0) < 0.2 and 1.5 < ratio < 2.8,
        f"order {o:.2f}, flip/raw ratio {ratio:.2f}",
    )

    # D2: machine-exact on vacuum from Nz=64; fold losslessness vs D4
    worst_vac = 0.0
    worst_fold = 0.0
    for Nz in [32, 64, 128]:
        zc = zcells(Nz)
        rho = [math.exp(-z * z / (2 * 0.3**2)) for z in zc]
        ref = phi_ref(
            lambda z: math.exp(-z * z / (2 * 0.3**2)), 1.0, zc, box=(-12.0, 12.0)
        )
        d2 = solve_mode(Nz, 1.0, rho, variant="d2")
        d4 = solve_mode(Nz, 1.0, rho, variant="d4")
        worst_fold = max(
            worst_fold, max(abs(x - y) for x, y in zip(d2, d4, strict=True))
        )
        if Nz >= 64:
            worst_vac = max(worst_vac, l2(d2, ref))
    check(
        "D2 machine-exact on vacuum from Nz=64",
        worst_vac < 1e-13,
        f"L2 {worst_vac:.1e}",
    )
    check(
        "D2 fold lossless vs full 4Nz",
        worst_fold < 1e-14,
        f"max |D2-D4| = {worst_fold:.1e}",
    )


def main():
    print("Vertical self-gravity solver on the 2Nz analytic grid:")
    print("acceptance tests of the kink + EM corrected method\n")
    test_fft_sanity()
    test_closed_form_kernel()
    test_offset_independence()
    test_closed_form_raw()
    run_benchmarks()
    print()
    if ERRORS:
        print(f"FAILED: {len(ERRORS)} check(s): {ERRORS}")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
