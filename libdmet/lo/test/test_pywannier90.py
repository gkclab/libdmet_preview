#!/usr/bin/env python

"""
Test pywannier90 matrices that do not need libwannier90.
"""

import numpy as np

def test_get_M_mat():
    r"""
    W90.get_M_mat against a uniform-grid quadrature over one cell of
        M_mn^{k,b} = \int_cell psi_mk(r)^* exp(-i b.r) psi_n,k+b(r) dr.
    pyscf 2.1 - 2.14 ft_aopair reads a Gv of shape (3,) as 3 G vectors.
    """
    from pyscf.pbc import gto, scf
    from libdmet.lo import pywannier90

    cell = gto.Cell()
    # non-orthogonal cell: b_1 has x, y and z components
    cell.a = np.array([[3.2, 0.0, 0.0],
                       [0.7, 3.6, 0.0],
                       [0.4, 0.5, 4.1]])
    cell.atom = "H 0.0 0.0 0.0; H 0.75 0.2 0.3"
    cell.basis = "sto3g"
    cell.unit = "B"
    cell.verbose = 0
    cell.build()
    kmesh = [3, 1, 1]
    kpts = cell.make_kpts(kmesh)
    kmf = scf.KRHF(cell, kpts).run()
    nkpts = len(kpts)
    nmo = kmf.mo_coeff[0].shape[-1]

    w90 = pywannier90.W90(kmf, kmesh, num_wann=nmo)
    # neighbours as setup() gives them: k + b = kpt_latt[nnlist - 1] + nncell
    # with b = +-b_1 / 3 (scaled k points 0, 1/3, 2/3). The complex Bloch
    # phases at 1/3 also fix the sign of exp(i k.T) in ft_aopair.
    b_scaled = [1.0 / 3, -1.0 / 3]
    w90.nntot = 2
    w90.nnlist = np.zeros((nkpts, pywannier90.NUM_NNMAX), dtype=np.int32, order='F')
    w90.nncell = np.zeros((3, nkpts, pywannier90.NUM_NNMAX), dtype=np.int32, order='F')
    w90.nnlist[:, :2] = [[2, 3], [3, 1], [1, 2]]
    w90.nncell[0, :, :2] = [[0, -1], [0, 0], [1, 0]]
    w90.num_bands = nmo
    w90.band_included_list = list(range(nmo))
    M = w90.get_M_mat()

    # the integrand is lattice periodic and smooth: the uniform grid converges
    # exponentially. phi_{k+b} = phi_k at the folded k point.
    coords = cell.get_uniform_grids([21, 23, 25])
    weight = cell.vol / len(coords)
    ao = cell.pbc_eval_gto("GTOval", coords, kpts=kpts)
    for k_idx in range(nkpts):
        for b_idx in range(w90.nntot):
            k2_idx = w90.nnlist[k_idx, b_idx] - 1
            b = cell.get_abs_kpts([b_scaled[b_idx], 0.0, 0.0])
            ovlp = (ao[k_idx].conj().T * (np.exp(-1j * coords.dot(b)) * weight)) \
                    @ ao[k2_idx]
            M_ref = kmf.mo_coeff[k_idx].conj().T @ ovlp @ kmf.mo_coeff[k2_idx]
            assert abs(M[:, :, b_idx, k_idx] - M_ref).max() < 1e-8

if __name__ == "__main__":
    test_get_M_mat()
