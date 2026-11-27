"""Audited G4 numerical kernels migrated from fieldline_comparison_20261017.

No dependency on the old experiment directory. Only the new fieldlines entry
uses this module; historical publication behavior remains unchanged.
PFSS kernel is version-locked and restored after each sequential solve.
"""
from __future__ import annotations
import importlib
import time
import numpy as np
import pfsspy
import pyvista as pv
from astropy.coordinates import SkyCoord
import astropy.units as u
from pfsspy.tracing import FortranTracer, PythonTracer
from scipy.optimize import least_squares
from scipy.special import lpmv, gammaln

SHAPE = (360, 720)
NRHO, RSS = 40, 2.5
NSEEDS, SEED_RADIUS, STEP, MAX_STEPS = 1200, 1.001, 0.25, 12000
LON = (np.arange(SHAPE[1]) + .5) * 360 / SHAPE[1]
SINE = -1 + (np.arange(SHAPE[0]) + .5) * 2 / SHAPE[0]
LAT = np.degrees(np.arcsin(SINE))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def affine(x, y):
    # Positive donor gain; Huber fit is not an ODR calibration.
    initial = max(float(np.cov(x, y)[0, 1] / np.var(x)), 1e-4)
    scale = max(1., float(1.4826*np.median(np.abs(y-np.median(y)))))
    result = least_squares(lambda v: v[0]*x+v[1]-y, [initial, np.median(y)-initial*np.median(x)],
                           bounds=([1e-8, -np.inf], [np.inf, np.inf]), loss='huber', f_scale=scale)
    return result.x


def low_basis():
    # Cell-averaged real spherical harmonics, evaluated by Gauss quadrature.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    s = SINE[:, None] + nodes[None, :]/SHAPE[0]
    phi = np.deg2rad(LON)
    columns, labels = [], []
    for ell in range(1, 4):
        for m in range(ell+1):
            norm = np.sqrt((2*ell+1)/(4*np.pi)*np.exp(gammaln(ell-m+1)-gammaln(ell+m+1)))
            latpart = (lpmv(m, ell, s) @ weights)/2*norm
            trig = [('cos', np.cos(m*phi))]
            if m:
                latpart *= np.sqrt(2)*np.sinc(m/SHAPE[1])
                trig.append(('sin', np.sin(m*phi)))
            for kind, angular in trig:
                col = (latpart[:, None]*angular).ravel()
                columns.append(col-col.mean())
                labels.append(f'l{ell}_m{m}_{kind}')
    return np.stack(columns, axis=1), labels


def stable_radial_term(m, k, ns, Q, brt, lam, ffm, nr, ffp, psi, psir):
    """Algebraically identical pfsspy 1.2.0 radial kernel without ffp**nr.

    Original: R = g**(nr-1)*(1-g) / (f**(nr-1)*(f-1));
              psi(k) = cdlm/(1+R) * (g**k + R*f**k).
    Evaluate R*f**k as exp((nr-1)*log(g) + log(1-g) - log(f-1)
                            + (k-nr+1)*log(f)).
    Its exponent is bounded above on the modeled domain. Underflow of strongly
    attenuated high-order modes is harmless; no overflowing growing mode is
    ever formed. The installed library on disk is never changed.
    """
    first = 1 if m == 0 else 0  # omit the monopole, exactly as pfsspy does
    g, f = ffm[first:], ffp[first:]
    require(np.all((g>0)&(g<1)&(f>1)), "Unexpected PFSS radial eigenvalues")
    lg, lf = np.log(g), np.log(f)
    base = (nr-1)*lg + np.log1p(-g) - np.log(f-1)
    ratio = np.exp(base - (nr-1)*lf)
    amplitude = (Q[:,first:].T @ brt[:,m]) / lam[first:] / (1+ratio)
    psir.fill(0)
    psir[:,first:] = amplitude[None,:] * (
        np.exp(k[:,None]*lg[None,:]) + np.exp(base[None,:]+(k[:,None]-nr+1)*lf[None,:]))
    psi[:,:,m] = psir @ Q.T
    return psi, psir


def stable_pfss(input_map, nr, rss):
    require(pfsspy.__version__ == "1.2.0", "Stable kernel audited for pfsspy 1.2.0; revalidate before changing library version")
    module = importlib.import_module("pfsspy.pfss")
    original = module._compute_r_term
    module._compute_r_term = stable_radial_term
    try:
        return pfsspy.pfss(pfsspy.Input(input_map, nr, rss))
    finally:
        module._compute_r_term = original


def seeds(output, count=NSEEDS, radius=SEED_RADIUS):
    idx = np.arange(count)
    sinlat = (2*(idx+.5)/count-1)*np.sin(np.deg2rad(85))
    lon = (idx*137.50776405003785+11.25) % 360
    lat = np.rad2deg(np.arcsin(sinlat))
    return SkyCoord(lon*u.deg, lat*u.deg, radius*u.R_sun, frame=output.coordinate_frame), lon, lat


def solve_qc(output, boundary):
    fr, fs, fp, ar, ast, ap = output._common_b()
    polar_flux = fs[1:-1,:,1:-1].copy()
    polar_flux[:,0,:] = polar_flux[:,-1,:] = 0
    div = np.diff(fr[1:-1,1:-1,:],axis=2)+np.diff(polar_flux,axis=1)+np.diff(fp[:,1:-1,1:-1],axis=0)
    scale = max(np.abs(fr).max(),np.abs(fs).max(),np.abs(fp).max())
    q = dict(boundary_max_error_g=float(np.max(np.abs((fr[1:-1,1:-1,0]/ar[1:-1,0]).T-boundary))),
             divergence_relative=float(np.max(np.abs(div))/scale), finite=bool(all(np.isfinite(v).all() for v in (fr,fs,fp))),
             signed_flux_max=float(np.max(np.abs(fr[1:-1,1:-1,:].sum(axis=(0,1))))))
    assert q['boundary_max_error_g']<1e-6 and q['divergence_relative']<1e-10 and q['finite'] and q['signed_flux_max']<1e-6
    return q


def trace(output, count=NSEEDS, step=STEP, radius=SEED_RADIUS, enable_adaptive=True):
    coords, lon, lat = seeds(output, count, radius)
    tracer = FortranTracer(max_steps=MAX_STEPS, step_size=step)
    lines = tracer.trace(coords, output)
    # Strict endpoint classification, independent of pfsspy's loose 0.1-Rsun heuristic.
    endpoint_tolerance = max(.004, 2*RSS*np.log(RSS)/output.grid.nr*step)
    rows, points, cells = [], [], []
    cursor = 0
    adaptive = PythonTracer(atol=1e-6, rtol=1e-6)
    class RetryBudgetExceeded(RuntimeError):
        pass
    retry_count=0
    for i, fl in enumerate(lines):
        xyz = fl.coords.cartesian.xyz.to_value(u.R_sun).T
        r = np.linalg.norm(xyz, axis=1)
        capped = bool(np.any(np.asarray(tracer.tracer.ROT[i]) == 1))
        invalid = bool(np.any(np.asarray(tracer.tracer.ROT[i]) == -1))
        def classify(rad, tol):
            if len(rad)<3 or not np.isfinite(rad).all():
                return 2
            bottom = np.abs(rad[[0,-1]]-1) <= tol
            top = np.abs(rad[[0,-1]]-RSS) <= tol
            if bottom.all(): return 0
            if bottom[0] and top[1]: return 1
            if top[0] and bottom[1]: return -1
            return 2
        cls = classify(r, endpoint_tolerance)
        needs_retry = capped or invalid or cls==2
        retried = needs_retry and enable_adaptive
        if needs_retry and not enable_adaptive:
            cls=2
        retry_failed=False
        if retried:
            # Same PFSS solution and seed; adaptive RK23 repairs termination
            # failures without changing boundaries or extending trajectories.
            calls=0
            began=time.perf_counter()
            original=output._bTrace
            def bounded_field(*args):
                nonlocal calls
                calls+=1
                if calls>6000 or time.perf_counter()-began>10:
                    raise RetryBudgetExceeded()
                return original(*args)
            output._bTrace=bounded_field
            try:
                fl = adaptive.trace(coords[[i]],output)[0]
                xyz = fl.coords.cartesian.xyz.to_value(u.R_sun).T
                r = np.linalg.norm(xyz,axis=1)
                cls = classify(r,1e-5)
            except RetryBudgetExceeded:
                cls=2
                retry_failed=True
            finally:
                output._bTrace=original
            retry_count+=1
            if retry_count%50==0:
                print('RETRIED',retry_count,'seed',i,'of',count,flush=True)
        exported = len(r)>1 and np.isfinite(xyz).all()
        rows.append(dict(seed_id=i, longitude_deg=float(lon[i]), latitude_deg=float(lat[i]), radius_rsun=radius,
                         line_class=cls, points=len(r), max_radius_rsun=float(r.max()) if len(r) else None,
                         start_radius_rsun=float(r[0]) if len(r) else None, end_radius_rsun=float(r[-1]) if len(r) else None,
                         max_steps_reached=capped, adaptive_retry=bool(retried),
                         retry_budget_exceeded=retry_failed,
                         final_integrator='FortranTracer_unresolved' if retry_failed else 'PythonTracer_RK23' if retried else 'FortranTracer_streamtracer',
                         exported=bool(exported)))
        if exported:
            cells.extend([len(r),*range(cursor,cursor+len(r))]); points.append(xyz); cursor+=len(r)
    if not points:
        raise RuntimeError('No finite, exportable field lines; check boundary and tracing QC.')
    poly = pv.PolyData(np.concatenate(points), lines=np.asarray(cells))
    kept = [r for r in rows if r['exported']]
    for k in ('seed_id','line_class','latitude_deg','max_radius_rsun','max_steps_reached','adaptive_retry','retry_budget_exceeded'):
        poly.cell_data[k] = np.asarray([r[k] for r in kept])
    assert np.isfinite(poly.points).all() and poly.n_cells == len(kept)
    return poly, rows, endpoint_tolerance


def surface(a):
    phi, lat = np.meshgrid(np.linspace(0,2*np.pi,a.shape[1]+1), np.arcsin(np.linspace(-1,1,a.shape[0]+1)))
    xyz = np.stack((np.cos(lat)*np.cos(phi), np.cos(lat)*np.sin(phi), np.sin(lat)),axis=-1).reshape(-1,3)
    i,j=np.meshgrid(np.arange(a.shape[0]),np.arange(a.shape[1]),indexing='ij')
    p=(i*(a.shape[1]+1)+j).ravel()
    faces=np.column_stack((np.full(a.size,4),p,p+1,p+a.shape[1]+2,p+a.shape[1]+1)).ravel()
    mesh=pv.PolyData(xyz, faces)
    mesh.cell_data['B_r_G']=a.ravel()
    return mesh


def render(poly, sphere, path, low=False):
    plot=pv.Plotter(off_screen=True,window_size=(900,900))
    plot.set_background('#aaa39d')
    plot.add_mesh(sphere, scalars='B_r_G', cmap='RdBu_r', clim=(-150,150), show_scalar_bar=False,
                  ambient=.45, diffuse=.55, specular=.08, smooth_shading=False)
    classes=poly.cell_data['line_class']
    region=np.abs(poly.cell_data['latitude_deg'])<=45 if low else np.ones(poly.n_cells,dtype=bool)
    for cls,color in ((0,'white'),(1,'#ed2424'),(-1,'#2443ff')):
        mask=(classes==cls)&region
        if mask.any():
            plot.add_mesh(poly.extract_cells(mask),color=color,line_width=1.35,lighting=False)
    plot.camera_position=[(5.8,-7.8,3.6),(0,0,0),(0,0,1)]
    plot.enable_parallel_projection()
    plot.camera.parallel_scale=2.65
    plot.camera.clipping_range=(.1,30)
    plot.enable_anti_aliasing('ssaa')
    plot.screenshot(str(path))
    plot.close()
