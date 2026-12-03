#!/usr/bin/env python

def test_gcasci():
    """
    GCASCI and GCASSCF.casci (eris=None) on the GHF form of a closed-shell RHF.
    The 2 * ncas active spin orbitals span the RHF CAS(4, 4) space, and every
    spin multiplet of 4 electrons has an Ms = 0 component, so the lowest
    GCASCI energy equals the CASCI(4, 4) energy.
    pyscf >= 2.4 no longer routes CASCI.get_h1eff / get_h2eff through
    h1e_for_cas / ao2mo, which GCASCI overrides.
    """
    from pyscf import gto, scf, mcscf
    from libdmet.solver.gcasci import GCASCI
    from libdmet.solver.gmc1step import GCASSCF

    mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
                basis='sto3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    e_ref = mcscf.CASCI(mf, 4, 4).kernel()[0]

    mf_g = scf.addons.convert_to_ghf(mf)
    e = GCASCI(mf_g, 4, (4, 0)).kernel()[0]
    assert abs(e - e_ref) < 1e-8

    e = GCASSCF(mf_g, 4, (4, 0)).casci(mf_g.mo_coeff)[0]
    assert abs(e - e_ref) < 1e-8

if __name__ == "__main__":
    test_gcasci()
