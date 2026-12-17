"""OpenMM's NonbondedForce (PME method, no switch, no dispersion correction) with ESP electrostatics, in numpy.

Conventions, as OpenMM's:
- every exception pair is excluded from the ordinary pair sum; an exception carries its own chargeProd, sigma and
  epsilon and is computed with full 1/r and no cutoff (a pure exclusion has all three zero);
- the mesh sees every pair, excluded ones too, so the long-range part g(r/rc)/r of each excluded pair is removed;
- a net charge gets the neutralising background, as OpenMM's PME does;
- Lorentz-Berthelot: sigma = (si + sj)/2, epsilon = sqrt(ei ej); LJ truncated at the cutoff, unshifted.
"""
import numpy as np, struct
from scipy.spatial import cKDTree
from esp import ESP

ONE_4PI_EPS0 = 138.93545764438198   # kJ mol^-1 nm e^-2, OpenMM's

def load(path):
    b = open(path, 'rb').read(); o = 0
    magic, N, E = struct.unpack_from('<3i', b, o); o += 12
    assert magic == 0x4f4d4d31
    box0, box1, box2, rc, tol = struct.unpack_from('<5d', b, o); o += 40
    def arr(n, dt, shape=None):
        nonlocal o
        x = np.frombuffer(b, dt, n, o); o += x.nbytes
        return x.reshape(shape) if shape else x
    d = dict(N=N, box=np.array([box0, box1, box2]), rc=rc)
    d['pos'] = arr(3*N, '<f8', (N, 3)); d['q'] = arr(N, '<f8'); d['sig'] = arr(N, '<f8'); d['eps'] = arr(N, '<f8')
    d['ei'] = arr(E, '<i4'); d['ej'] = arr(E, '<i4'); d['eqq'] = arr(E, '<f8'); d['esig'] = arr(E, '<f8'); d['eeps'] = arr(E, '<f8')
    d['F'] = arr(3*N, '<f8', (N, 3)); d['E'] = struct.unpack_from('<d', b, o)[0]
    return d

def lj(r, sig, eps):
    sr6 = (sig/r)**6
    return 4*eps*(sr6*sr6 - sr6), 24*eps*(2*sr6*sr6 - sr6)/r   # energy, -dE/dr

def short_range(d, esp, x):
    """the ordinary pairs: ESP short range + LJ inside the cutoff, exceptions left out"""
    N, L, rc = d['N'], d['box'][0], d['rc']
    t = cKDTree(np.mod(x, L), boxsize=L)
    P = t.query_pairs(rc, output_type='ndarray'); i, j = P[:, 0], P[:, 1]
    lo = np.minimum(d['ei'], d['ej']).astype(np.int64); hi = np.maximum(d['ei'], d['ej']).astype(np.int64)
    keep = ~np.isin(np.minimum(i, j).astype(np.int64)*N + np.maximum(i, j), lo*N + hi)
    i, j = i[keep], j[keep]
    dv = x[i] - x[j]; dv -= L*np.round(dv/L); r = np.sqrt((dv**2).sum(1)); s = r/rc
    g = esp.split.g(s); chi = esp.split.chi(s); qq = ONE_4PI_EPS0*d['q'][i]*d['q'][j]
    Ec = (qq*(1 - g)/r).sum(); fc = qq*((1 - g)/r**2 + 2*chi/(rc*r))
    El, fl = lj(r, 0.5*(d['sig'][i] + d['sig'][j]), np.sqrt(d['eps'][i]*d['eps'][j]))
    fr = (fc + fl)/r
    F = np.zeros((N, 3)); np.add.at(F, i, fr[:, None]*dv); np.add.at(F, j, -fr[:, None]*dv)
    return Ec + El.sum(), F, len(i)

def exceptions(d, esp, x):
    """each exception: its own Coulomb and LJ at full range, minus the mesh's g(r/rc)/r for the pair"""
    N, L, rc = d['N'], d['box'][0], d['rc']
    i, j = d['ei'], d['ej']
    dv = x[i] - x[j]; dv -= L*np.round(dv/L); r = np.sqrt((dv**2).sum(1)); s = r/rc
    assert (s < 1).all(), 'an exception pair past the cutoff: g(s) = 1 there, the formula below still holds but check'
    qmesh = ONE_4PI_EPS0*d['q'][i]*d['q'][j]
    g = esp.split.g(s); chi = esp.split.chi(s)
    E = (ONE_4PI_EPS0*d['eqq']/r).sum() - (qmesh*g/r).sum()
    # -d/dr [g/r] = g/r^2 - 2 chi/(rc r)
    fr = ONE_4PI_EPS0*d['eqq']/r**2 - qmesh*(g/r**2 - 2*chi/(rc*r))
    El, fl = lj(r, d['esig'], d['eeps']); m = d['eeps'] != 0
    E += El[m].sum(); fr = fr + np.where(m, fl, 0)
    fr /= r
    F = np.zeros((N, 3)); np.add.at(F, i, fr[:, None]*dv); np.add.at(F, j, -fr[:, None]*dv)
    return E, F

def nonbonded(d, esp):
    x = d['pos']
    Es, Fs, npairs = short_range(d, esp, x)
    Ex, Fx = exceptions(d, esp, x)
    El, Fl = esp.long_range(np.mod(x, d['box'][0]), d['q'])
    Eself = -esp.split.chi(0.0)/d['rc']*(d['q']**2).sum()
    # a net charge Q: the uniform neutralising background, (Q^2/2V) lim_{k->0} (K_lr(k) - 4 pi/k^2)
    # = -(Q^2/2V) 2 pi rc^2 <x^2>_chi   (Ewald's -pi Q^2/(2 V alpha^2) is this with chi a Gaussian)
    sp = esp.split; x2 = (sp.w*sp.pt*sp.t**2).sum()
    Ebg = -(d['q'].sum())**2/(2*np.prod(d['box']))*2*np.pi*d['rc']**2*x2
    parts = dict(short=Es, exceptions=Ex, mesh=ONE_4PI_EPS0*El, self=ONE_4PI_EPS0*Eself, background=ONE_4PI_EPS0*Ebg)
    return sum(parts.values()), Fs + Fx + ONE_4PI_EPS0*Fl, parts, npairs
