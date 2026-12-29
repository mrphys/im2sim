"""
Simulations of the synthetic vessels, for the im2sim tutorials.

Two simulations are run on every vessel from ``synthetic_vessels.py``:

- **FEM**: the inlet is fixed and the outlet is pulled along the vessel. Linear elasticity.
- **CFD**: steady laminar flow of a blood-like fluid. The inlet velocity is prescribed.

The results are stored on the nodes of the mesh. Needs ``pip install scikit-fem``.
"""

import logging
from pathlib import Path

import numpy as np
import pyvista as pv
import skfem as fem
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import bmat
from skfem.helpers import ddot, div, dot, grad, mul, sym_grad, trace
from synthetic_vessels import LENGTH, STRUCTURES, make_vessel, template_mesh, unit_cylinder

from im2sim.mesh_ops import get_structure_cells, get_structure_ids

logging.getLogger("skfem").setLevel(logging.ERROR)

MM_PER_UNIT = 10.0  # the template has a radius of 10 mm and a length of 100 mm
MM_PER_VOXEL = 1.25

# FEM
PULL = 1.0  # mm, 1% of the length
YOUNGS_MODULUS = 1000.0  # kPa
POISSON_RATIO = 0.3

# CFD
FLOW_RATES = (6.0, 18.0)  # ml/s, every vessel gets a random one between these
DENSITY = 1060.0  # kg/m^3
VISCOSITY = 0.004  # Pa s


# ----------------------------------------------------------------------------------------
# FEM
# ----------------------------------------------------------------------------------------


def run_fem(points: np.ndarray, tets: np.ndarray, inlet=None, outlet=None):
    """
    Pull the outlet of a vessel while the inlet is fixed.

    Args:
        points: Node coordinates in mm, shape (N, 3).
        tets: Node ids of the tetrahedra, shape (M, 4).
        inlet, outlet: Node ids of the two ends. The vessel is pulled along the line between their centres.
            By default the vessel is along the z axis, and the ends are its lowest and highest nodes.

    Returns:
        Displacement in mm, shape (N, 3), and von Mises stress in kPa, shape (N,).
    """
    lam = YOUNGS_MODULUS * POISSON_RATIO / ((1 + POISSON_RATIO) * (1 - 2 * POISSON_RATIO))
    mu = YOUNGS_MODULUS / (2 * (1 + POISSON_RATIO))

    basis = fem.Basis(fem.MeshTet(points.T, tets.T), fem.ElementVector(fem.ElementTetP1()))

    @fem.BilinearForm
    def elasticity(u, v, _):
        strain_u, strain_v = sym_grad(u), sym_grad(v)
        return lam * trace(strain_u) * trace(strain_v) + 2 * mu * ddot(strain_u, strain_v)

    # Both ends are prescribed: no movement at the inlet, PULL along the vessel at the outlet
    if inlet is None or outlet is None:
        z = points[:, 2]
        inlet, outlet = np.where(z < z.min() + 1e-6)[0], np.where(z > z.max() - 1e-6)[0]
        direction = np.array([0.0, 0.0, 1.0])
    else:
        direction = points[outlet].mean(axis=0) - points[inlet].mean(axis=0)
        direction /= np.linalg.norm(direction)
    dofs = basis.nodal_dofs  # (3, N)
    solution = basis.zeros()
    solution[dofs[:, outlet]] = PULL * direction[:, None]
    fixed = dofs[:, np.union1d(inlet, outlet)].ravel()
    solution = fem.solve(*fem.condense(elasticity.assemble(basis), x=solution, D=fixed))

    # Stress is constant in each element. Average it to the nodes, weighted by element volume.
    strain = np.asarray(sym_grad(basis.interpolate(solution)))[..., 0]
    stress = 2 * mu * strain + lam * np.einsum("iie->e", strain) * np.eye(3)[..., None]
    volume = basis.dx.sum(axis=1)
    nodal_volume = np.bincount(tets.ravel(), np.repeat(volume, 4), len(points))
    nodal_stress = np.stack(
        [
            np.bincount(tets.ravel(), np.repeat(component * volume, 4), len(points))
            for component in stress.reshape(9, -1)
        ]
    ).reshape(3, 3, -1)
    nodal_stress /= nodal_volume
    deviator = nodal_stress - np.einsum("iin->n", nodal_stress) / 3 * np.eye(3)[..., None]
    von_mises = np.sqrt(1.5 * (deviator**2).sum(axis=(0, 1)))
    return solution[dofs].T, von_mises


# ----------------------------------------------------------------------------------------
# CFD
# ----------------------------------------------------------------------------------------


def run_cfd(points: np.ndarray, radius, flow_rate: float, n_radial: int = 10, n_axial: int = 120):
    """
    Steady flow through a vessel, with a parabolic velocity profile at the inlet, no slip at the
    wall and zero stress at the outlet.

    The vessels are axisymmetric, so the Navier-Stokes equations are solved on a 2D slice (r, z)
    and the solution is then copied to the nodes of the 3D mesh. This takes seconds instead of
    minutes, but only works for straight vessels with round cross-sections.

    Args:
        points: Node coordinates in vessel units, shape (N, 3). The vessel is along the z axis.
        radius: Function that returns the radius at z, in vessel units.
        flow_rate: Flow through the vessel in ml/s.

    Returns:
        Velocity in cm/s, shape (N, 3), and pressure in Pa, shape (N,), relative to the outlet.
    """
    # Work in dimensionless form: lengths in vessel units, velocities relative to `speed`
    unit = MM_PER_UNIT / 1000
    speed = flow_rate * 1e-6 / (np.pi * unit**2)  # mean velocity in the template, m/s
    viscosity = VISCOSITY / (DENSITY * speed * unit)

    # A rectangle in (r / radius, z), stretched to the shape of the vessel
    r_grid, z_grid = np.linspace(0, 1, n_radial + 1), np.linspace(0, LENGTH, n_axial + 1)
    rectangle = fem.MeshTri.init_tensor(r_grid, z_grid)
    stretched = rectangle.p.copy()
    stretched[0] *= radius(stretched[1])
    mesh = fem.MeshTri(stretched, rectangle.t)

    velocity = fem.Basis(mesh, fem.ElementVector(fem.ElementTriP2()), intorder=5)
    pressure = velocity.with_element(fem.ElementTriP1())
    n_velocity = velocity.N

    @fem.BilinearForm
    def diffusion(u, v, w):
        r = w.x[0]
        return viscosity * (r * ddot(grad(u), grad(v)) + u[0] * v[0] / r)

    @fem.BilinearForm
    def continuity(u, q, w):
        return -q * (w.x[0] * div(u) + u[0])

    @fem.BilinearForm
    def convection(u, v, w):
        return w.x[0] * dot(mul(grad(u), w["velocity"]), v)

    # Boundary conditions, found on the rectangle where the wall is simply r = 1
    boundary = mesh.boundary_facets()
    corners = rectangle.p[:, mesh.facets[:, boundary]]  # (r or z, facet corner, facet)

    def side(coordinate, value):
        return velocity.get_dofs(boundary[np.isclose(corners[coordinate], value).all(axis=0)])

    solution = np.zeros(n_velocity + pressure.N)
    inlet = side(1, 0).all("u^2")
    r_inlet = velocity.doflocs[0, inlet] / radius(0.0)
    solution[inlet] = 2 / radius(0.0) ** 2 * (1 - r_inlet**2)
    fixed = np.unique(np.r_[side(0, 1).all(), side(1, 0).all(), side(0, 0).all("u^1")])

    # The convection term depends on the velocity itself, so iterate until it stops changing
    linear, gradient = diffusion.assemble(velocity), continuity.assemble(velocity, pressure)
    for _ in range(100):
        current = velocity.interpolate(solution[:n_velocity])
        matrix = linear + convection.assemble(velocity, velocity=current)
        system = bmat([[matrix, gradient.T], [gradient, None]], "csc")
        previous = solution
        solution = fem.solve(*fem.condense(system, x=solution, D=fixed))
        if np.abs(solution - previous).max() < 1e-6:
            break
    else:
        raise RuntimeError("The flow simulation did not converge.")

    # Copy to the nodes of the 3D mesh
    order = np.lexsort((np.round(rectangle.p[1], 9), np.round(rectangle.p[0], 9)))
    shape = (len(r_grid), len(z_grid))
    distance = np.hypot(points[:, 0], points[:, 1])
    where = np.c_[np.clip(distance / radius(points[:, 2]), 0, 1), np.clip(points[:, 2], 0, LENGTH)]

    def to_nodes(dofs):
        return RegularGridInterpolator((r_grid, z_grid), solution[dofs][order].reshape(shape))(
            where
        )

    radial, axial = map(to_nodes, velocity.nodal_dofs)
    p = to_nodes(n_velocity + pressure.nodal_dofs[0])
    p -= p[points[:, 2] > LENGTH - 1e-6].mean()
    direction = points[:, :2] / np.maximum(distance, 1e-12)[:, None]
    velocity_3d = np.c_[radial[:, None] * direction, axial]
    return velocity_3d * speed * 100, p * DENSITY * speed**2


# ----------------------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------------------


def inlet_velocity(points: np.ndarray, flow_rate: float) -> np.ndarray:
    """
    Velocity (cm/s) at the inlet nodes of a vessel mesh, and zero at all other nodes, shape (N, 3).

    The profile is a parabola, as in the simulation. *Mesh to CFD* explains this function.

    Args:
        points: Node coordinates in voxels, shape (N, 3), with the nodes of ``template_mesh()``.
        flow_rate: Flow through the vessel in ml/s.
    """
    template = template_mesh()
    ids = get_structure_ids(template, STRUCTURES)
    nodes = ids["inlet_index"].numpy()
    inlet = points[nodes] * MM_PER_VOXEL / 10  # cm

    is_rim = np.isin(nodes, ids["wall_index"].numpy())
    centre = inlet[is_rim].mean(axis=0)
    distance = np.linalg.norm(inlet - centre, axis=1)
    radius = distance[is_rim].mean()

    a, b, c = points[get_structure_cells(template, STRUCTURES)["inlet_cell_index"].numpy()]
    outwards = np.cross(b - a, c - a).sum(axis=0)
    speed = 2 * flow_rate / (np.pi * radius**2) * np.clip(1 - (distance / radius) ** 2, 0, None)
    speed[is_rim] = 0

    velocity = np.zeros((len(points), 3))
    velocity[nodes] = -speed[:, None] * outwards / np.linalg.norm(outwards)
    return velocity


def simulate_vessel(seed: int, flow_rate: float | None = None) -> pv.UnstructuredGrid:
    """
    Run both simulations on vessel number ``seed``. By default, the vessel gets its own random flow rate.

    Returns:
        The mesh from ``make_vessel(seed)`` (in voxel coordinates) with the results as point data:
        ``displacement`` (mm), ``von_mises`` (kPa), ``velocity`` (cm/s) and ``pressure`` (Pa).
        ``field_data["flow_rate"]`` is the flow rate (ml/s).
    """
    vessel = make_vessel(seed)

    # Simulate the vessel before it was tilted, then tilt the vectors in the same way
    points, tets, *_ = unit_cylinder()
    points[:, :2] *= vessel.radius(points[:, 2])[:, None]
    displacement, von_mises = run_fem(points * MM_PER_UNIT, tets)
    if flow_rate is None:
        flow_rate = np.random.default_rng([seed, 1]).uniform(*FLOW_RATES)
    velocity, pressure = run_cfd(points, vessel.radius, flow_rate)

    mesh = vessel.mesh
    mesh.point_data["displacement"] = displacement @ vessel.rotation.T
    mesh.point_data["von_mises"] = von_mises
    mesh.point_data["velocity"] = velocity @ vessel.rotation.T
    mesh.point_data["pressure"] = pressure
    mesh.field_data["flow_rate"] = [flow_rate]
    return mesh


def make_simulations(folder, n_cases: int) -> list[str]:
    """
    Write ``simulations/<case>.vtu`` for ``n_cases`` vessels and return their names. Existing cases
    are kept. Case ``vessel_012`` is the same vessel here as in ``make_dataset``.
    """
    folder = Path(folder) / "simulations"
    folder.mkdir(parents=True, exist_ok=True)
    cases = [f"vessel_{i:03d}" for i in range(n_cases)]
    for seed, case in enumerate(cases):
        file = folder / f"{case}.vtu"
        if file.exists():
            continue
        simulate_vessel(seed).save(file)
        if (seed + 1) % 20 == 0:
            print(f"Simulated {seed + 1}/{n_cases} vessels")
    return cases
