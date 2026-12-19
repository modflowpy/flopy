import os
import re
import warnings
from contextlib import nullcontext
from platform import system
from warnings import warn

import matplotlib
import numpy as np
import pytest
from flaky import flaky
from matplotlib import pyplot as plt
from modflow_devtools.markers import requires_exe, requires_pkg
from modflow_devtools.misc import has_pkg

from autotest.test_dis_cases import case_dis, case_disv
from autotest.test_grid_cases import GridCases
from flopy.discretization import StructuredGrid, UnstructuredGrid, VertexGrid
from flopy.mf6 import (
    MFSimulation,
    ModflowGwf,
    ModflowGwfchd,
    ModflowGwfdis,
    ModflowGwfdisu,
    ModflowGwfdisv,
    ModflowGwfic,
    ModflowGwfnpf,
    ModflowGwfoc,
    ModflowGwfwel,
    ModflowIms,
    ModflowTdis,
)
from flopy.modflow import Modflow, ModflowDis
from flopy.utils import import_optional_dependency
from flopy.utils.crs import get_authority_crs
from flopy.utils.cvfdutil import (
    area_of_polygon,
    centroid_of_polygon,
    shared_face,
    to_cvfd,
)
from flopy.utils.gridutil import get_disu_kwargs, get_disv_kwargs
from flopy.utils.lgrutil import Lgr
from flopy.utils.triangle import Triangle
from flopy.utils.voronoi import VoronoiGrid

HAS_PYPROJ = has_pkg("pyproj", strict=True)
if HAS_PYPROJ:
    import pyproj


epsg_3070_proj4_str = (
    "+proj=tmerc +lat_0=0 +lon_0=-90 +k=0.9996 +x_0=520000 "
    "+y_0=-4480000 +datum=NAD83 +units=m +no_defs "
)


@pytest.fixture
def minimal_unstructured_grid_info():
    d = {
        # pass in simple 2 cell minimal grid to make grid valid
        "vertices": [
            [0, 0.0, 1.0],
            [1, 1.0, 1.0],
            [2, 2.0, 1.0],
            [3, 0.0, 0.0],
            [4, 1.0, 0.0],
            [5, 2.0, 0.0],
        ],
        "iverts": [[0, 1, 4, 3], [1, 2, 5, 4]],
        "xcenters": [0.5, 1.5],
        "ycenters": [0.5, 0.5],
    }
    return d


@pytest.fixture
def minimal_vertex_grid_info(minimal_unstructured_grid_info):
    usg_info = minimal_unstructured_grid_info
    d = {}
    d["vertices"] = minimal_unstructured_grid_info["vertices"]
    cell2d = []
    for n in range(len(usg_info["iverts"])):
        cell2d_n = [
            n,
            usg_info["xcenters"][n],
            usg_info["ycenters"][n],
        ] + usg_info["iverts"][n]
        cell2d.append(cell2d_n)
    d["cell2d"] = cell2d
    d["ncpl"] = len(cell2d)
    d["nlay"] = 1
    return d


@pytest.fixture
def simple_structured_grid():
    """Create a simple 10x10 structured grid for testing."""
    nrow, ncol = 10, 10
    delr = np.ones(ncol) * 10.0
    delc = np.ones(nrow) * 10.0
    top = np.ones((nrow, ncol)) * 10.0
    botm = np.zeros((1, nrow, ncol))
    return StructuredGrid(delr=delr, delc=delc, top=top, botm=botm)


def test_rotation():
    m = Modflow(rotation=20.0)
    dis = ModflowDis(
        m, nlay=1, nrow=40, ncol=20, delr=250.0, delc=250.0, top=10, botm=0
    )
    xul, yul = 500000, 2934000
    mg = StructuredGrid(delc=m.dis.delc.array, delr=m.dis.delr.array)
    mg._angrot = 45.0
    mg.set_coord_info(mg._xul_to_xll(xul), mg._yul_to_yll(yul), angrot=45.0)

    xll, yll = mg.xoffset, mg.yoffset
    assert np.abs(mg.xvertices[0, 0] - xul) < 1e-4
    assert np.abs(mg.yvertices[0, 0] - yul) < 1e-4

    mg2 = StructuredGrid(delc=m.dis.delc.array, delr=m.dis.delr.array)
    mg2._angrot = -45.0
    mg2.set_coord_info(mg2._xul_to_xll(xul), mg2._yul_to_yll(yul), angrot=-45.0)

    xll2, yll2 = mg2.xoffset, mg2.yoffset
    assert np.abs(mg2.xvertices[0, 0] - xul) < 1e-4
    assert np.abs(mg2.yvertices[0, 0] - yul) < 1e-4

    mg3 = StructuredGrid(
        delc=m.dis.delc.array,
        delr=m.dis.delr.array,
        xoff=xll2,
        yoff=yll2,
        angrot=-45.0,
    )

    assert np.abs(mg3.xvertices[0, 0] - xul) < 1e-4
    assert np.abs(mg3.yvertices[0, 0] - yul) < 1e-4

    mg4 = StructuredGrid(
        delc=m.dis.delc.array,
        delr=m.dis.delr.array,
        xoff=xll,
        yoff=yll,
        angrot=45.0,
    )

    assert np.abs(mg4.xvertices[0, 0] - xul) < 1e-4
    assert np.abs(mg4.yvertices[0, 0] - yul) < 1e-4


def test_get_vertices():
    m = Modflow(rotation=20.0)
    nrow, ncol = 40, 20
    dis = ModflowDis(
        m, nlay=1, nrow=nrow, ncol=ncol, delr=250.0, delc=250.0, top=10, botm=0
    )
    mmg = m.modelgrid
    xul, yul = 500000, 2934000
    mg = StructuredGrid(
        delc=m.dis.delc.array,
        delr=m.dis.delr.array,
        xoff=mmg._xul_to_xll(xul, 45.0),
        yoff=mmg._yul_to_yll(xul, 45.0),
        angrot=45.0,
    )

    xgrid = mg.xvertices
    ygrid = mg.yvertices
    a1 = np.array(
        [
            [xgrid[0, 0], ygrid[0, 0]],
            [xgrid[0, 1], ygrid[0, 1]],
            [xgrid[1, 1], ygrid[1, 1]],
            [xgrid[1, 0], ygrid[1, 0]],
        ]
    )

    a2 = np.array(mg.get_cell_vertices(0, 0))
    assert np.array_equal(a1, a2)


def test_get_cell_vertices():
    m = Modflow()
    _ = ModflowDis(m, nrow=40, ncol=20, delr=25.0, delc=25.0)
    mg = m.modelgrid
    ul = [(0.0, 1000.0), (25.0, 1000.0), (25.0, 975.0), (0.0, 975.0)]
    assert mg.get_cell_vertices(0) == ul
    assert mg.get_cell_vertices(0, 0) == ul
    ll = [(0.0, 25.0), (25.0, 25.0), (25.0, 0.0), (0.0, 0.0)]
    assert mg.get_cell_vertices(780) == ll
    assert mg.get_cell_vertices(node=780) == ll
    assert mg.get_cell_vertices(39, 0) == ll
    assert mg.get_cell_vertices(j=0, i=39) == ll
    # test exceptions
    with pytest.raises(TypeError):
        mg.get_cell_vertices()
    with pytest.raises(TypeError):
        mg.get_cell_vertices(0, 0, 0)
    with pytest.raises(TypeError):
        mg.get_cell_vertices(0, 0, node=0)
    with pytest.raises(TypeError):
        mg.get_cell_vertices(0, i=0)
    with pytest.raises(TypeError):
        mg.get_cell_vertices(nn=0)


def test_structured_grid_get_cell_vertices():
    """Test StructuredGrid.get_cell_vertices() with various input forms"""
    delr, delc = np.array([10.0] * 3), np.array([10.0] * 4)
    sg = StructuredGrid(delr=delr, delc=delc)

    # Test node kwarg
    v1 = sg.get_cell_vertices(node=0)
    expected = [
        (np.float64(0.0), np.float64(40.0)),
        (np.float64(10.0), np.float64(40.0)),
        (np.float64(10.0), np.float64(30.0)),
        (np.float64(0.0), np.float64(30.0)),
    ]
    assert v1 == expected

    # Test positional args (i, j)
    v2 = sg.get_cell_vertices(3, 0)

    # Test cellid as tuple (i, j)
    v3 = sg.get_cell_vertices((3, 0))
    assert v2 == v3, "Positional and tuple forms should match"

    # Test cellid as 3-element tuple (layer, i, j) - layer ignored
    v4 = sg.get_cell_vertices(cellid=(0, 3, 0))
    assert v2 == v4, "2-element and 3-element forms should match"

    # Test named i, j kwargs (backward compatibility)
    v5 = sg.get_cell_vertices(i=3, j=0)
    assert v2 == v5, "Named i,j should match"


@requires_pkg("shapely")
def test_vertex_grid_get_cell_vertices():
    """Test VertexGrid.get_cell_vertices() with various input forms"""
    disv_props = get_disv_kwargs(2, 10, 10, 10.0, 10.0, 100.0, [50.0, 0.0])
    # Remove nvert which is not needed for VertexGrid constructor
    disv_props.pop("nvert", None)
    vg = VertexGrid(**disv_props)

    # Test cell2d index as positional arg
    v1 = vg.get_cell_vertices(5)

    # Test (layer, cell2d) tuple - layer ignored for 2D vertices
    v2 = vg.get_cell_vertices((0, 5))
    assert v1 == v2, "cell2d and (layer, cell2d) should match"

    # Test named cellid kwarg
    v3 = vg.get_cell_vertices(cellid=5)
    assert v1 == v3, "Positional and kwarg should match"

    # Test node number (>= ncpl, should be converted to cell2d)
    # Node 105 = layer 1, cell2d 5 (ncpl=100)
    v4 = vg.get_cell_vertices(node=105)

    # Verify it's the same as (1, 5)
    v5 = vg.get_cell_vertices((1, 5))
    assert v4 == v5, "Node and (layer, cell2d) should match"


@requires_pkg("shapely")
def test_unstructured_grid_get_cell_vertices():
    """Test UnstructuredGrid.get_cell_vertices() with various input forms"""
    disu_props = get_disu_kwargs(
        1, 10, 10, 10.0, 10.0, 100.0, [0.0], return_vertices=True
    )
    # Extract only the parameters needed for UnstructuredGrid
    ug = UnstructuredGrid(
        vertices=disu_props["vertices"],
        cell2d=disu_props["cell2d"],
        top=disu_props["top"],
    )

    # Test node as positional arg
    v1 = ug.get_cell_vertices(5)

    # Test (node,) single-element tuple
    v2 = ug.get_cell_vertices((5,))
    assert v1 == v2, "Int and tuple forms should match"

    # Test node kwarg
    v3 = ug.get_cell_vertices(node=5)
    assert v1 == v3, "cellid and node should match"

    # Test cellid kwarg
    v4 = ug.get_cell_vertices(cellid=5)
    assert v1 == v4, "Positional and kwarg should match"


def test_get_lrc_get_node():
    nlay, nrow, ncol = 3, 4, 5
    nnodes = nlay * nrow * ncol
    ml = Modflow()
    dis = ModflowDis(ml, nlay=nlay, nrow=nrow, ncol=ncol, top=50, botm=[0, -1, -2])
    nodes = list(range(nnodes))
    indices = np.indices((nlay, nrow, ncol))
    layers = indices[0].flatten()
    rows = indices[1].flatten()
    cols = indices[2].flatten()
    for node, (l, r, c) in enumerate(zip(layers, rows, cols)):
        # ensure get_lrc returns zero-based layer row col
        assert dis.get_lrc(node)[0] == (l, r, c)
        # ensure get_node returns zero-based node number
        assert dis.get_node((l, r, c))[0] == node

    # check full list
    lrc_list = list(zip(layers, rows, cols))
    assert dis.get_lrc(nodes) == lrc_list
    assert dis.get_node(lrc_list) == nodes

    # check array-like input
    assert dis.get_lrc(np.arange(nnodes)) == lrc_list
    # dis.get_node does not accept array-like inputs, just tuple or list

    # check out of bounds errors
    with pytest.raises(ValueError, match="index 60 is out of bounds for"):
        dis.get_lrc(nnodes)
    with pytest.raises(ValueError, match="invalid entry in coordinates array"):
        dis.get_node((4, 4, 4))


def test_get_rc_from_node_coordinates():
    m = Modflow(rotation=20.0)
    nrow, ncol = 10, 10
    dis = ModflowDis(
        m, nlay=1, nrow=nrow, ncol=ncol, delr=100.0, delc=100.0, top=10, botm=0
    )
    r, c = m.dis.get_rc_from_node_coordinates([50.0, 110.0], [50.0, 220.0])
    assert np.array_equal(r, np.array([9, 7]))
    assert np.array_equal(c, np.array([0, 1]))

    # test variable delr and delc spacing
    mf = Modflow()
    delc = [0.5] * 5 + [2.0] * 5
    delr = [0.5] * 5 + [2.0] * 5
    nrow = 10
    ncol = 10
    mfdis = ModflowDis(mf, nrow=nrow, ncol=ncol, delr=delr, delc=delc)
    ygrid, xgrid, zgrid = mfdis.get_node_coordinates()
    for i in range(nrow):
        for j in range(ncol):
            x = xgrid[j]
            y = ygrid[i]
            r, c = mfdis.get_rc_from_node_coordinates(x, y)
            assert r == i, f"row {r} not equal {i} for xy ({x}, {y})"
            assert c == j, f"col {c} not equal {j} for xy ({x}, {y})"


def load_verts(fname):
    verts = np.genfromtxt(fname, dtype=[int, float, float], names=["iv", "x", "y"])
    verts["iv"] -= 1  # zero based
    return verts


def load_iverts(fname):
    f = open(fname, "r")
    iverts = []
    xc = []
    yc = []
    for line in f:
        ll = line.strip().split()
        iverts.append([int(i) - 1 for i in ll[4:]])
        xc.append(float(ll[1]))
        yc.append(float(ll[2]))
    return iverts, np.array(xc), np.array(yc)


@pytest.fixture
def dis_model():
    return case_dis()


@pytest.fixture
def disv_model():
    return case_disv()


def test_intersection(dis_model, disv_model):
    for i in range(5):
        if i == 0:
            # inside a cell, in real-world coordinates
            x = 4000
            y = 4000
            local = False
            forgive = False
        elif i == 1:
            # on the cell-edge, in local coordinates
            x = 4000
            y = 4000
            local = True
            forgive = False
        elif i == 2:
            # inside a cell, in local coordinates
            x = 4001
            y = 4001
            local = True
            forgive = False
        elif i == 3:
            # inside a cell, in local coordinates
            x = 4001
            y = 4001
            local = False
            forgive = False
        elif i == 4:
            # inside a cell, in local coordinates
            x = 999
            y = 4001
            local = False
            forgive = True
        if local:
            print("In local coordinates:")
        else:
            print("In real_world coordinates:")
        try:
            row, col = dis_model.modelgrid.intersect(x, y, local=local, forgive=forgive)
            cell2d_disv = disv_model.modelgrid.intersect(
                x, y, local=local, forgive=forgive
            )
        except Exception as e:
            if not forgive and any("outside of the model area" in k for k in e.args):
                pass
            else:  # should be forgiving x,y out of grid
                raise e
        print(f"x={x},y={y} in dis  is in row {row} and col {col}, so...")
        cell2d_dis = row * dis_model.modelgrid.ncol + col
        print(f"x={x},y={y} in dis  is in cell2d-number {cell2d_dis}")
        print(f"x={x},y={y} in disv is in cell2d-number {cell2d_disv}")

        if not forgive:
            assert cell2d_dis == cell2d_disv
        else:
            assert all(np.isnan([row, col, cell2d_disv]))


def test_structured_xyz_intersect(example_data_path):
    ml = Modflow.load(
        "freyberg.nam",
        model_ws=example_data_path / "freyberg_multilayer_transient",
    )
    mg = ml.modelgrid

    assert mg.size == np.prod((mg.nlay, mg.nrow, mg.ncol))

    top_botm = ml.modelgrid.top_botm
    xc, yc, zc = mg.xyzcellcenters

    for _ in range(10):
        k = np.random.randint(0, mg.nlay, 1)[0]
        i = np.random.randint(0, mg.nrow, 1)[0]
        j = np.random.randint(0, mg.ncol, 1)[0]
        x = xc[i, j]
        y = yc[i, j]
        z = zc[k, i, j]
        k2, i2, j2 = ml.modelgrid.intersect(x, y, z)
        if (k, i, j) != (k2, i2, j2):
            raise AssertionError("Structured grid intersection failed")


def test_vertex_xyz_intersect(example_data_path):
    sim = MFSimulation.load(sim_ws=example_data_path / "mf6" / "test003_gwfs_disv")
    ml = sim.get_model(next(iter(sim.model_names)))
    mg = ml.modelgrid

    assert mg.size == np.prod((mg.nlay, mg.ncpl))

    xc, yc, zc = mg.xyzcellcenters
    for _ in range(10):
        icell = np.random.randint(0, mg.ncpl, 1)[0]
        lay = np.random.randint(0, mg.nlay, 1)[0]
        x = xc[icell]
        y = yc[icell]
        z = zc[lay, icell]
        lay1, icell1 = mg.intersect(x, y, z)

        if (lay, icell) != (lay1, icell1):
            raise AssertionError("Vertex grid intersection failed")


def test_unstructured_xyz_intersect(example_data_path):
    ws = example_data_path / "unstructured"
    name = ws / "ugrid_verts.dat"
    verts = load_verts(name)

    name = ws / "ugrid_iverts.dat"
    iverts, xc, yc = load_iverts(name)

    # create a 3 layer model grid
    ncpl = np.array(3 * [len(iverts)])
    nnodes = np.sum(ncpl)

    top = np.ones((nnodes))
    botm = np.ones((nnodes))

    # set top and botm elevations
    i0 = 0
    i1 = ncpl[0]
    elevs = [100, 0, -100, -200]
    for ix, cpl in enumerate(ncpl):
        top[i0:i1] *= elevs[ix]
        botm[i0:i1] *= elevs[ix + 1]
        i0 += cpl
        i1 += cpl

    # create the modelgrid
    mg = UnstructuredGrid(
        vertices=verts,
        iverts=iverts,
        xcenters=xc,
        ycenters=yc,
        top=top,
        botm=botm,
        ncpl=ncpl,
    )

    assert mg.size == mg.nnodes

    xc, yc, zc = mg.xyzcellcenters
    zc = zc[0].reshape(mg.nlay, mg.ncpl[0])
    for _ in range(10):
        icell = np.random.randint(0, mg.ncpl[0], 1)[0]
        lay = np.random.randint(0, mg.nlay, 1)[0]
        x = xc[icell]
        y = yc[icell]
        z = zc[lay, icell]
        icell1 = mg.intersect(x, y, z)
        icell = icell + (mg.ncpl[0] * lay)
        if icell != icell1:
            raise AssertionError("Unstructured grid intersection failed")


def test_structured_grid_intersect_array(simple_structured_grid):
    """Test StructuredGrid.intersect() with array inputs."""
    grid = simple_structured_grid

    # Test array input
    x = np.array([25.0, 50.0, 75.0])
    y = np.array([25.0, 50.0, 75.0])
    rows, cols = grid.intersect(x, y, forgive=True)

    # Verify array output
    assert isinstance(rows, np.ndarray)
    assert isinstance(cols, np.ndarray)
    assert len(rows) == 3
    assert len(cols) == 3

    # Verify equivalence with scalar calls
    for i in range(len(x)):
        row_scalar, col_scalar = grid.intersect(x[i], y[i], forgive=True)
        assert rows[i] == row_scalar
        assert cols[i] == col_scalar

    # Test out-of-bounds with forgive
    x_mixed = np.array([50.0, 150.0])
    y_mixed = np.array([50.0, 50.0])
    rows_mixed, cols_mixed = grid.intersect(x_mixed, y_mixed, forgive=True)
    assert not np.isnan(rows_mixed[0])  # First point valid
    assert np.isnan(rows_mixed[1])  # Second point out of bounds


@requires_pkg("scipy")
def test_vertex_grid_intersect_array():
    """Test VertexGrid.intersect() with array inputs."""
    from scipy.spatial import Delaunay

    # Create a simple vertex grid using Delaunay triangulation
    np.random.seed(42)
    n_points = 50
    x_verts = np.random.uniform(0, 100, n_points)
    y_verts = np.random.uniform(0, 100, n_points)
    points = np.column_stack([x_verts, y_verts])

    tri = Delaunay(points)
    vertices = [[i, x_verts[i], y_verts[i]] for i in range(len(x_verts))]
    cell2d = [[i] + list(tri.simplices[i]) for i in range(len(tri.simplices))]

    ncells = len(cell2d)
    top = np.ones(ncells) * 10.0
    botm = np.zeros(ncells)
    grid = VertexGrid(vertices=vertices, cell2d=cell2d, top=top, botm=botm)

    # Test array input
    x = np.array([25.0, 50.0, 75.0])
    y = np.array([25.0, 50.0, 75.0])
    results = grid.intersect(x, y, forgive=True)

    # Verify array output
    assert isinstance(results, np.ndarray)
    assert len(results) == 3

    # Verify equivalence with scalar calls
    for i in range(len(x)):
        result_scalar = grid.intersect(x[i], y[i], forgive=True)
        if np.isnan(results[i]) and np.isnan(result_scalar):
            continue
        assert results[i] == result_scalar

    # Test out-of-bounds with forgive
    x_mixed = np.array([50.0, 200.0])
    y_mixed = np.array([50.0, 50.0])
    results_mixed = grid.intersect(x_mixed, y_mixed, forgive=True)
    assert np.isnan(results_mixed[1])  # Second point out of bounds


@requires_pkg("scipy")
def test_unstructured_grid_intersect_array():
    """Test UnstructuredGrid.intersect() with array inputs."""
    from scipy.spatial import Delaunay

    # Create a simple unstructured grid using Delaunay triangulation
    np.random.seed(42)
    n_points = 50
    x_verts = np.random.uniform(0, 100, n_points)
    y_verts = np.random.uniform(0, 100, n_points)
    points = np.column_stack([x_verts, y_verts])

    tri = Delaunay(points)
    vertices = [[i, x_verts[i], y_verts[i]] for i in range(len(x_verts))]
    iverts = tri.simplices.tolist()

    xcenters = np.mean(points[tri.simplices], axis=1)[:, 0]
    ycenters = np.mean(points[tri.simplices], axis=1)[:, 1]

    ncells = len(iverts)
    top = np.ones(ncells) * 10.0
    botm = np.zeros(ncells)
    grid = UnstructuredGrid(
        vertices=vertices,
        iverts=iverts,
        xcenters=xcenters,
        ycenters=ycenters,
        top=top,
        botm=botm,
    )

    # Test array input
    x = np.array([25.0, 50.0, 75.0])
    y = np.array([25.0, 50.0, 75.0])
    results = grid.intersect(x, y, forgive=True)

    # Verify array output
    assert isinstance(results, np.ndarray)
    assert len(results) == 3

    # Verify equivalence with scalar calls
    for i in range(len(x)):
        result_scalar = grid.intersect(x[i], y[i], forgive=True)
        if np.isnan(results[i]) and np.isnan(result_scalar):
            continue
        assert results[i] == result_scalar

    # Test out-of-bounds with forgive
    x_mixed = np.array([50.0, 200.0])
    y_mixed = np.array([50.0, 50.0])
    results_mixed = grid.intersect(x_mixed, y_mixed, forgive=True)
    assert np.isnan(results_mixed[1])  # Second point out of bounds


@pytest.mark.parametrize("spc_file", ["grd.spc", "grdrot.spc"])
def test_structured_from_gridspec(example_data_path, spc_file):
    fn = example_data_path / "specfile" / spc_file
    modelgrid = StructuredGrid.from_gridspec(fn)
    assert isinstance(modelgrid, StructuredGrid)

    lc = modelgrid.plot()
    assert isinstance(lc, matplotlib.collections.LineCollection), (
        f"could not plot grid object created from {fn}"
    )
    plt.close()

    extents = modelgrid.extent
    theta = modelgrid.angrot_radians
    if fn.name == "grdrot.spc":
        assert theta != 0, "rotation missing"
    rotated_extents = (
        0,  # xmin
        8000 * np.sin(theta) + 8000 * np.cos(theta),  # xmax
        8000 * np.sin(theta) * np.tan(theta / 2),  # ymin
        8000 + 8000 * np.sin(theta),  # ymax
    )
    errmsg = f"extents {extents} of {fn} does not equal {rotated_extents}"
    assert all(np.isclose(x, x0) for x, x0 in zip(modelgrid.extent, rotated_extents)), (
        errmsg
    )

    ncpl = modelgrid.ncol * modelgrid.nrow
    assert modelgrid.ncpl == ncpl, f"ncpl ({modelgrid.ncpl}) does not equal {ncpl}"

    nvert = modelgrid.nvert
    iverts = modelgrid.iverts
    maxvertex = max(max(sublist[1:]) for sublist in iverts)
    assert maxvertex + 1 == nvert, f"nvert ({maxvertex + 1}) does not equal {nvert}"
    verts = modelgrid.verts
    assert nvert == verts.shape[0], (
        f"number of vertex (x, y) pairs ({verts.shape[0]}) does not equal {nvert}"
    )


def test_unstructured_from_gridspec_plan_vertices(example_data_path):
    # freyberg.usg.gsf lists eight vertices per cell, top and bottom, and
    # neighboring cells share vertex numbers (shared-vertex form)
    spec_path = example_data_path / "freyberg_usg" / "freyberg.usg.gsf"
    grid = UnstructuredGrid.from_gridspec(spec_path)
    for node in range(grid.nnodes):
        cell_vertices = grid.get_cell_vertices(node)
        assert len(cell_vertices) == len(set(cell_vertices)) == 4


def test_unstructured_from_gridspec_intersect(example_data_path):
    # freyberg.usg.gsf is in the shared-vertex form
    spec_path = example_data_path / "freyberg_usg" / "freyberg.usg.gsf"
    grid = UnstructuredGrid.from_gridspec(spec_path)
    for node in (0, 500, 1000):
        x, y = grid.xcellcenters[node], grid.ycellcenters[node]
        assert grid.intersect(x, y) == node


def test_unstructured_from_gridspec_neighbors(example_data_path):
    # freyberg.usg.gsf is in the shared-vertex form; node 1999 is in the
    # second of three layers, above node 3498
    spec_path = example_data_path / "freyberg_usg" / "freyberg.usg.gsf"
    grid = UnstructuredGrid.from_gridspec(spec_path)
    assert {1997, 2000, 2002} <= set(grid.neighbors(1999, method="rook"))
    assert len(grid.get_shared_edge(1999, 2000)) == 2


def test_unstructured_from_gridspec_vertex_rings(function_tmpdir):
    # shared-vertex form; cell 1 lists a five-vertex ring at the top and
    # again at the bottom, cell 2 lists a single ring, cell 3 lists a top
    # ring and a bottom ring at different (x, y) positions, and cell 4
    # lists a ring that repeats its first vertex at the end
    spec_path = function_tmpdir / "rings.gsf"
    spec_path.write_text(
        "UNSTRUCTURED\n4 1 1 1\n20\n"
        "0.0 0.0 10.0\n1.0 0.0 10.0\n1.0 0.5 10.0\n1.0 1.0 10.0\n0.0 1.0 10.0\n"
        "0.0 0.0 0.0\n1.0 0.0 0.0\n1.0 0.5 0.0\n1.0 1.0 0.0\n0.0 1.0 0.0\n"
        "2.0 0.0 5.0\n2.0 0.5 5.0\n"
        "3.0 0.0 10.0\n4.0 0.0 10.0\n4.0 1.0 10.0\n3.0 1.0 10.0\n"
        "3.5 0.0 0.0\n4.5 0.0 0.0\n4.5 1.0 0.0\n3.5 1.0 0.0\n"
        "1 0.5 0.5 5.0 1 10 1 2 3 4 5 6 7 8 9 10\n"
        "2 1.5 0.25 7.5 1 4 2 11 12 3\n"
        "3 3.75 0.5 5.0 1 8 13 14 15 16 17 18 19 20\n"
        "4 3.5 0.5 10.0 1 5 13 14 15 16 13\n"
    )
    grid = UnstructuredGrid.from_gridspec(spec_path)
    assert grid.get_cell_vertices(0) == [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 0.5),
        (1.0, 1.0),
        (0.0, 1.0),
    ]
    assert grid.get_cell_vertices(1) == [(1.0, 0.0), (2.0, 0.0), (2.0, 0.5), (1.0, 0.5)]
    assert grid.iverts[2] == list(range(12, 20))
    assert grid.iverts[3] == [12, 13, 14, 15]
    np.testing.assert_allclose(grid.top, [10.0, 10.0, 10.0, 10.0])
    np.testing.assert_allclose(grid.botm, [0.0, 5.0, 0.0, 10.0])


def test_unstructured_from_gridspec_rotated_ring(function_tmpdir):
    # shared-vertex form; the bottom ring starts at another vertex than the
    # top ring
    spec_path = function_tmpdir / "rotated.gsf"
    spec_path.write_text(
        "UNSTRUCTURED\n1 1 1 1\n8\n"
        "0.0 0.0 10.0\n1.0 0.0 10.0\n1.0 1.0 10.0\n0.0 1.0 10.0\n"
        "0.0 0.0 0.0\n1.0 0.0 0.0\n1.0 1.0 0.0\n0.0 1.0 0.0\n"
        "1 0.5 0.5 5.0 1 8 1 2 3 4 6 7 8 5\n"
    )
    grid = UnstructuredGrid.from_gridspec(spec_path)
    assert grid.get_cell_vertices(0) == [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


@requires_pkg("shapely")
def test_unstructured_from_gridspec_own_vertices(function_tmpdir):
    # own-vertex form: each cell lists its own eight vertices, with a flat
    # top and bottom, and no cell shares vertex numbers with another; two
    # neighboring cells in each of two layers
    from shapely.geometry import Polygon

    corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    cells = [(0.0, 10.0, 5.0), (1.0, 10.0, 5.0), (0.0, 5.0, 0.0), (1.0, 5.0, 0.0)]
    vertex_lines = []
    node_lines = []
    for node, (xoff, ztop, zbot) in enumerate(cells):
        for z in (ztop, zbot):
            vertex_lines += [f"{x + xoff} {y} {z}" for x, y in corners]
        ivert = " ".join(str(8 * node + i + 1) for i in range(8))
        layer = node // 2 + 1
        zc = (ztop + zbot) / 2
        node_lines.append(f"{node + 1} {xoff + 0.5} 0.5 {zc} {layer} 8 {ivert}")
    spec_path = function_tmpdir / "own.gsf"
    spec_path.write_text(
        f"UNSTRUCTURED\n4 2 1 1\n{len(vertex_lines)}\n"
        + "\n".join(vertex_lines + node_lines)
        + "\n"
    )
    grid = UnstructuredGrid.from_gridspec(spec_path)
    for node, (xoff, _, _) in enumerate(cells):
        cell_vertices = grid.get_cell_vertices(node)
        assert cell_vertices == [(x + xoff, y) for x, y in corners]
        assert Polygon(cell_vertices).is_valid
    assert grid.intersect(0.5, 0.5) == 0
    assert grid.intersect(1.5, 0.5) == 1
    assert grid.intersect(0.5, 0.5, z=2.5) == 2
    assert grid.intersect(1.5, 0.5, z=2.5) == 3


def test_unstructured_from_gridspec_near_duplicate_positions(function_tmpdir):
    # the bottom ring of cell 1, and one bottom vertex of cell 2, are 1e-12
    # away from the top ring; positions are rounded to 9 decimals
    spec_path = function_tmpdir / "near.gsf"
    spec_path.write_text(
        "UNSTRUCTURED\n2 1 1 1\n12\n"
        "0.0 0.0 10.0\n1.0 0.0 10.0\n1.0 1.0 10.0\n0.0 1.0 10.0\n"
        "1e-12 0.0 0.0\n1.000000000001 0.0 0.0\n"
        "1.000000000001 1.0 0.0\n1e-12 1.0 0.0\n"
        "0.0 0.0 0.0\n1.000000000001 0.0 0.0\n1.0 1.0 0.0\n0.0 1.0 0.0\n"
        "1 0.5 0.5 5.0 1 8 1 2 3 4 5 6 7 8\n"
        "2 0.5 0.5 5.0 1 8 1 2 3 4 9 10 11 12\n"
    )
    grid = UnstructuredGrid.from_gridspec(spec_path)
    assert grid.iverts == [[0, 1, 2, 3], [0, 1, 2, 3]]


def test_unstructured_from_gridspec_duplicate_decimals(function_tmpdir):
    # the bottom ring is 1e-12 away from the top ring
    spec_path = function_tmpdir / "shifted.gsf"
    spec_path.write_text(
        "UNSTRUCTURED\n1 1 1 1\n8\n"
        "0.0 0.0 10.0\n1.0 0.0 10.0\n1.0 1.0 10.0\n0.0 1.0 10.0\n"
        "1e-12 0.0 0.0\n1.000000000001 0.0 0.0\n"
        "1.000000000001 1.0 0.0\n1e-12 1.0 0.0\n"
        "1 0.5 0.5 5.0 1 8 1 2 3 4 5 6 7 8\n"
    )
    grid = UnstructuredGrid.from_gridspec(spec_path)
    assert grid.iverts == [[0, 1, 2, 3]]
    grid = UnstructuredGrid.from_gridspec(spec_path, duplicate_decimals=15)
    assert grid.iverts == [list(range(8))]


@pytest.mark.parametrize(
    "cell",
    [
        # top square, bottom triangle: (1, 1) has no bottom vertex
        "7 1 2 3 4 5 6 8",
        # a bottom vertex listed twice
        "9 1 2 3 4 5 6 7 8 6",
        # the position of the first vertex repeated, but not at the end
        "5 1 5 2 3 4",
    ],
    ids=["square_over_triangle", "extra_bottom_vertex", "first_position_twice"],
)
def test_unstructured_from_gridspec_not_prism(function_tmpdir, cell):
    # cells that are not vertical prisms are read without a check or a warning
    spec_path = function_tmpdir / "not_prism.gsf"
    spec_path.write_text(
        "UNSTRUCTURED\n2 1 1 1\n8\n"
        "0.0 0.0 10.0\n1.0 0.0 10.0\n1.0 1.0 10.0\n0.0 1.0 10.0\n"
        "0.0 0.0 0.0\n1.0 0.0 0.0\n1.0 1.0 0.0\n0.0 1.0 0.0\n"
        "1 0.5 0.5 5.0 1 8 1 2 3 4 5 6 7 8\n"
        f"2 0.5 0.5 5.0 1 {cell}\n"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        grid = UnstructuredGrid.from_gridspec(spec_path)
    assert grid.iverts == [[0, 1, 2, 3], [0, 1, 2, 3]]


@pytest.mark.parametrize(
    "vertices, cell",
    [
        # pinched-out corner (1, 1), listed at the top and at the bottom with
        # the same vertex number
        (
            "0.0 0.0 10.0\n1.0 0.0 10.0\n1.0 1.0 0.0\n0.0 1.0 10.0\n"
            "0.0 0.0 0.0\n1.0 0.0 0.0\n0.0 1.0 0.0\n",
            "8 1 2 3 4 5 6 3 7",
        ),
        # pinched-out corner (0, 0) is the first vertex and starts the bottom
        # ring too
        (
            "0.0 0.0 5.0\n1.0 0.0 10.0\n1.0 1.0 10.0\n0.0 1.0 10.0\n"
            "1.0 0.0 0.0\n1.0 1.0 0.0\n0.0 1.0 0.0\n",
            "8 1 2 3 4 1 5 6 7",
        ),
        # three rings at the same positions
        (
            "0.0 0.0 10.0\n1.0 0.0 10.0\n1.0 1.0 10.0\n0.0 1.0 10.0\n"
            "0.0 0.0 5.0\n1.0 0.0 5.0\n1.0 1.0 5.0\n0.0 1.0 5.0\n"
            "0.0 0.0 0.0\n1.0 0.0 0.0\n1.0 1.0 0.0\n0.0 1.0 0.0\n",
            "12 1 2 3 4 5 6 7 8 9 10 11 12",
        ),
        # both rings closed
        (
            "0.0 0.0 10.0\n1.0 0.0 10.0\n1.0 1.0 10.0\n0.0 1.0 10.0\n"
            "0.0 0.0 0.0\n1.0 0.0 0.0\n1.0 1.0 0.0\n0.0 1.0 0.0\n",
            "10 1 2 3 4 1 5 6 7 8 5",
        ),
        # two copies of corner (0, 0), 2e-11 apart across a rounding boundary
        (
            "4.9e-10 0.0 10.0\n1.0 0.0 10.0\n1.0 1.0 10.0\n0.0 1.0 10.0\n"
            "5.1e-10 0.0 0.0\n1.0 0.0 0.0\n1.0 1.0 0.0\n0.0 1.0 0.0\n",
            "8 1 2 3 4 5 6 7 8",
        ),
    ],
    ids=[
        "pinched_corner",
        "pinched_first_vertex",
        "three_rings",
        "both_rings_closed",
        "rounding_boundary",
    ],
)
def test_unstructured_from_gridspec_prism_listings(function_tmpdir, vertices, cell):
    nvert = vertices.count("\n")
    spec_path = function_tmpdir / "prism.gsf"
    spec_path.write_text(
        f"UNSTRUCTURED\n1 1 1 1\n{nvert}\n{vertices}1 0.5 0.5 5.0 1 {cell}\n"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        grid = UnstructuredGrid.from_gridspec(spec_path)
    np.testing.assert_allclose(
        grid.get_cell_vertices(0), [(0, 0), (1, 0), (1, 1), (0, 1)], atol=1e-9
    )
    np.testing.assert_allclose(grid.top, [10.0])
    np.testing.assert_allclose(grid.botm, [0.0])


@requires_pkg("shapely")
def test_unstructured_from_argus_mesh(example_data_path):
    datapth = example_data_path / "unstructured"
    fnames = [fname for fname in os.listdir(datapth) if fname.endswith(".exp")]
    for fname in fnames:
        fname = datapth / fname
        print(f"Loading Argus mesh ({fname}) into UnstructuredGrid")
        g = UnstructuredGrid.from_argus_export(fname)
        print(f"  Number of nodes: {g.nnodes}")


def test_unstructured_from_verts_and_iverts(function_tmpdir, example_data_path):
    datapth = example_data_path / "unstructured"

    # simple functions to load vertices and incidence lists
    def load_verts(fname):
        print(f"Loading vertices from: {fname}")
        verts = np.genfromtxt(fname, dtype=[int, float, float], names=["iv", "x", "y"])
        verts["iv"] -= 1  # zero based
        return verts

    def load_iverts(fname):
        print(f"Loading iverts from: {fname}")
        f = open(fname, "r")
        iverts = []
        xc = []
        yc = []
        for line in f:
            ll = line.strip().split()
            iverts.append([int(i) - 1 for i in ll[4:]])
            xc.append(float(ll[1]))
            yc.append(float(ll[2]))
        return iverts, np.array(xc), np.array(yc)

    # load vertices
    fname = datapth / "ugrid_verts.dat"
    verts = load_verts(fname)

    # load the incidence list into iverts
    fname = datapth / "ugrid_iverts.dat"
    iverts, xc, yc = load_iverts(fname)

    ncpl = np.array(5 * [len(iverts)])
    g = UnstructuredGrid(verts, iverts, xc, yc, ncpl=ncpl)
    assert isinstance(g.grid_lines, list)
    assert np.allclose(g.ncpl, ncpl)
    assert g.extent == (0.0, 700.0, 0.0, 700.0)
    assert g._vertices.shape == (156,)
    assert g.nnodes == g.ncpl.sum() == 1090


def test_unstructured_grid_without_vertices():
    grid = UnstructuredGrid(
        ncpl=np.array([4]),
        top=np.array([10.0, 10.0, 10.0, 10.0]),
        botm=np.array([0.0, 0.0, 0.0, 0.0]),
    )
    match = "UnstructuredGrid has no cell vertices"
    with pytest.raises(TypeError, match=match):
        grid.xcellcenters
    with pytest.raises(TypeError, match=match):
        grid.xyzvertices
    with pytest.raises(TypeError, match=match):
        grid.plot()
    plt.close("all")


def unstructured_from_gridspec_driver(example_data_path, gsf_file):
    model_path = example_data_path / "freyberg_usg"
    spec_path = model_path / gsf_file
    grid = UnstructuredGrid.from_gridspec(spec_path)

    with open(spec_path) as file:
        lines = file.readlines()
        split = [line.strip().split() for line in lines]

        # remove comments
        split = [item for item in split if item[0] != "#"]

        # check number of nodes
        nnodes = int(split[1][0])
        assert len(grid.iverts) == nnodes
        assert len(split[1]) == 4

        # check number of vertices
        nverts = int(split[2][0])
        assert len(grid.verts) == nverts
        assert len(split[2]) == 1

        # check vertices
        expected_verts = [
            (float(s[0]), float(s[1]), float(s[2])) for s in split[3 : (3 + nverts)]
        ]
        for i, ev in enumerate(expected_verts[:10]):
            assert grid.verts[i][0] == ev[0]
            assert grid.verts[i][1] == ev[1]
        for i, ev in enumerate(expected_verts[-10:-1]):
            ii = nverts - 10 + i
            assert grid.verts[ii][0] == ev[0]
            assert grid.verts[ii][1] == ev[1]

        # check nodes
        expected_nodes = [
            (int(s[0]), float(s[1]), float(s[2]), float(s[3]), int(s[4]), int(s[5]))
            for s in split[(3 + nverts) : -1]
        ]
        for i, en in enumerate(expected_nodes):
            assert any(xcc == en[1] for xcc in grid.xcellcenters)
            assert any(ycc == en[2] for ycc in grid.ycellcenters)

        # check elevation
        assert max(grid.top) == max(xyz[2] for xyz in expected_verts)
        assert min(grid.botm) == min(xyz[2] for xyz in expected_verts)


def test_unstructured_from_gridspec(example_data_path):
    unstructured_from_gridspec_driver(example_data_path, "freyberg.usg.gsf")


def test_unstructured_from_gridspec_comments(example_data_path):
    unstructured_from_gridspec_driver(
        example_data_path, "freyberg.usg.gsf.with_comment"
    )


@pytest.mark.parametrize("header", ["UNSTRUCTURED", "UNSTRUCTURED GWF"])
def test_unstructured_from_gridspec_header(function_tmpdir, example_data_path, header):
    spec_path = example_data_path / "freyberg_usg" / "freyberg.usg.gsf"
    expected = UnstructuredGrid.from_gridspec(spec_path)

    lines = spec_path.read_text().splitlines(keepends=True)
    assert lines[0].split() == ["UNSTRUCTURED"]
    lines[0] = f"{header}\n"
    header_path = function_tmpdir / "header.gsf"
    header_path.write_text("".join(lines))

    grid = UnstructuredGrid.from_gridspec(header_path)
    assert grid.nnodes == expected.nnodes == 4497
    assert grid.iverts == expected.iverts


@pytest.mark.parametrize(
    "crs,expected_srs",
    (
        (None, None),
        (26916, "EPSG:26916"),
        ("epsg:5070", "EPSG:5070"),
        (epsg_3070_proj4_str, "EPSG:3070"),
        pytest.param(4269, None, marks=pytest.mark.xfail),
    ),
)
def test_grid_crs(minimal_unstructured_grid_info, crs, expected_srs, function_tmpdir):
    expected_epsg = None
    if match := re.findall(r"epsg:([\d]+)", expected_srs or "", re.IGNORECASE):
        expected_epsg = int(match[0])
    if not HAS_PYPROJ and isinstance(crs, str) and "epsg" not in crs.lower():
        # pyproj needed to derive 'epsg' from PROJ string
        expected_epsg = None

    d = minimal_unstructured_grid_info
    delr = np.ones(10)
    delc = np.ones(10)

    def do_checks(g):
        if HAS_PYPROJ and crs is not None:
            assert isinstance(g.crs, pyproj.CRS)
            assert g.crs.srs == expected_srs
        else:
            assert g.crs is None
        assert g.epsg == expected_epsg

    # test each grid type (class)
    do_checks(StructuredGrid(delr=delr, delc=delc, crs=crs))
    do_checks(UnstructuredGrid(**d, crs=crs))
    do_checks(VertexGrid(vertices=d["vertices"], crs=crs))

    # only check deprecations if pyproj is available
    pyproj_avail_context = pytest.deprecated_call() if HAS_PYPROJ else nullcontext()

    # test deprecated 'epsg' parameter
    if isinstance(crs, int):
        with pyproj_avail_context:
            do_checks(StructuredGrid(delr=delr, delc=delc, epsg=crs))

    if HAS_PYPROJ and crs == 26916:
        crs_obj = get_authority_crs(crs)

        # test input of pyproj.CRS object
        do_checks(StructuredGrid(delr=delr, delc=delc, crs=crs_obj))

        # test input of projection file
        prjfile = function_tmpdir / "grid_crs.prj"
        prjfile.write_text(crs_obj.to_wkt(), encoding="utf-8")

        do_checks(StructuredGrid(delr=delr, delc=delc, prjfile=prjfile))

        # test deprecated 'prj' parameter
        with pyproj_avail_context:
            do_checks(StructuredGrid(delr=delr, delc=delc, prj=prjfile))

        # test deprecated 'proj4' parameter
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pyproj warning about conversion
            proj4 = crs_obj.to_proj4()
        with pyproj_avail_context:
            do_checks(StructuredGrid(delr=delr, delc=delc, proj4=proj4))


@pytest.mark.parametrize(
    "crs,expected_srs",
    (
        (None, None),
        (26916, "EPSG:26916"),
        ("epsg:5070", "EPSG:5070"),
        (epsg_3070_proj4_str, "EPSG:3070"),
        ("ESRI:102733", "ESRI:102733"),
        pytest.param(4269, None, marks=pytest.mark.xfail),
    ),
)
def test_grid_set_crs(crs, expected_srs, function_tmpdir):
    expected_epsg = None
    if match := re.findall(r"epsg:([\d]+)", expected_srs or "", re.IGNORECASE):
        expected_epsg = int(match[0])
    if not HAS_PYPROJ and isinstance(crs, str) and "epsg" not in crs.lower():
        # pyproj needed to derive 'epsg' from PROJ string
        expected_epsg = None
    elif HAS_PYPROJ and crs is not None and expected_epsg is None:
        expected_epsg = pyproj.CRS.from_user_input(crs).to_epsg()

    delr = np.ones(10)
    delc = np.ones(10)

    def do_checks(g, *, exp_srs=expected_srs, exp_epsg=expected_epsg):
        if HAS_PYPROJ:
            if crs is not None:
                assert isinstance(g.crs, pyproj.CRS)
            assert getattr(g.crs, "srs", None) == exp_srs
        else:
            assert g.crs is None
        assert g.epsg == exp_epsg

    # test set_coord_info with a grid object
    sg = StructuredGrid(delr=delr, delc=delc, crs=crs)
    do_checks(sg)

    # no change
    sg.set_coord_info()
    do_checks(sg)

    # use 'crs' arg
    sg.set_coord_info(crs=crs)
    do_checks(sg)

    # use different 'crs'
    sg.set_coord_info(crs=26915, merge_coord_info=False)
    do_checks(sg, exp_srs="EPSG:26915", exp_epsg=26915)

    # only check deprecations if pyproj is available
    pyproj_avail_context = pytest.deprecated_call() if HAS_PYPROJ else nullcontext()

    # test deprecated 'epsg' parameter
    if isinstance(crs, int):
        with pyproj_avail_context:
            sg.set_coord_info(epsg=crs)
        do_checks(sg)

    # use 'crs' setter
    sg = StructuredGrid(delr=delr, delc=delc)
    if HAS_PYPROJ:
        sg.crs = crs
        do_checks(sg)
    else:
        if crs is None:
            sg.crs = crs
        else:
            with pytest.warns():
                # cannot set 'crs' property without pyproj
                sg.crs = crs
        do_checks(sg, exp_epsg=None)

    # unset 'crs', and check that 'epsg' is also none (sometimes)
    sg = StructuredGrid(delr=delr, delc=delc, crs=crs)
    sg.crs = None
    assert sg.crs is None
    if HAS_PYPROJ:
        # with pyproj, '_epsg' was never populated by getter
        assert sg.epsg is None
    else:
        # without pyproj, '_epsg' is populated from specific 'crs' inputs
        assert sg.epsg == expected_epsg

    # unset 'crs', but check that 'epsg' is retained
    sg = StructuredGrid(delr=delr, delc=delc, crs=crs)
    assert sg.epsg == expected_epsg  # populate '_epsg' via getter
    sg.crs = None
    assert sg.crs is None
    assert sg.epsg == expected_epsg

    # unset 'epsg'
    sg.epsg = None
    assert sg.epsg is None

    # unset 'proj4'
    sg.proj4 = None
    assert sg.proj4 is None

    # set and unset 'prjfile' with a non-existing file
    prjfile = "test"
    assert sg.prjfile is None
    sg.prjfile = prjfile
    assert sg.prjfile == prjfile
    sg.prjfile = None
    assert sg.prjfile is None

    if HAS_PYPROJ and crs is not None:
        crs_obj = get_authority_crs(crs)

        # test input of projection file
        prjfile = function_tmpdir / "grid_crs.prj"
        prjfile.write_text(crs_obj.to_wkt(), encoding="utf-8")

        def do_prjfile_checks(g):
            assert isinstance(g.crs, pyproj.CRS)
            assert g.crs.srs == expected_srs
            assert g.epsg == expected_epsg
            assert g.prjfile == prjfile

        # test with 'prjfile' setter and parameter
        sg = StructuredGrid(delr=delr, delc=delc)
        sg.prjfile = prjfile
        do_prjfile_checks(sg)
        sg.set_coord_info(prjfile=prjfile)
        do_prjfile_checks(sg)

        # test with deprecated 'prj' getter/setter
        with pytest.deprecated_call():
            assert sg.prj == prjfile
        with pytest.deprecated_call():
            sg.prj = prjfile
        do_prjfile_checks(sg)

        # test deprecated 'proj4' parameter
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pyproj warning about conversion
            proj4 = crs_obj.to_proj4()
        with pytest.deprecated_call():
            sg.set_coord_info(proj4=proj4)
        do_checks(sg)

    if HAS_PYPROJ:
        # copy previous non-None epsg
        prev_epsg = sg.epsg
        # test setting another crs
        sg.crs = 26915
        assert sg.crs == get_authority_crs(26915)
        # note that 'epsg' is not updated by setting 'crs', unless it was None
        assert sg.epsg == prev_epsg or 26915

    if HAS_PYPROJ and crs is not None:
        if epsg := crs_obj.to_epsg():
            sg = StructuredGrid(delr=delr, delc=delc, crs=crs)
            sg.epsg = epsg
            do_checks(sg, exp_epsg=epsg)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pyproj warning about conversion
            proj4 = crs_obj.to_proj4()
        sg = StructuredGrid(delr=delr, delc=delc)
        sg.proj4 = proj4
        do_checks(sg)
        assert sg.proj4 == proj4

        sg = StructuredGrid(delr=delr, delc=delc)
        with pytest.deprecated_call():
            sg.prj = prjfile
        do_checks(sg)
        with pytest.deprecated_call():
            assert sg.prj == prjfile


def test_grid_crs_exceptions():
    delr = np.ones(10)
    delc = np.ones(10)
    sg = StructuredGrid(delr=delr, delc=delc, crs="EPSG:26915")

    # test bad 'epsg' parameter
    bad_epsg = "EPSG:26915"
    with pytest.raises(ValueError):
        StructuredGrid(delr=delr, delc=delc, epsg=bad_epsg)
    with pytest.raises(ValueError):
        sg.epsg = bad_epsg
    with pytest.raises(ValueError):
        sg.set_coord_info(epsg=bad_epsg)

    # test bad 'proj4' parameter
    bad_proj4 = 26915
    with pytest.raises(ValueError):
        StructuredGrid(delr=delr, delc=delc, proj4=bad_proj4)
    with pytest.raises(ValueError):
        sg.proj4 = bad_proj4
    with pytest.raises(ValueError):
        sg.set_coord_info(proj4=bad_proj4)

    # test bad 'prjfile' parameter
    bad_prjfile = 0
    with pytest.raises(ValueError):
        StructuredGrid(delr=delr, delc=delc, prjfile=bad_prjfile)
    with pytest.raises(ValueError):
        sg.prjfile = bad_prjfile

    # test non-existing file
    not_a_file = "not-a-file"
    if HAS_PYPROJ:
        with pytest.raises(FileNotFoundError):
            StructuredGrid(delr=delr, delc=delc, prjfile=not_a_file)
    # note "sg.prjfile = not_a_file" intentionally does not raise anything

    # test unhandled keyword
    with pytest.raises(TypeError):
        StructuredGrid(delr=delr, delc=delc, unused_param=None)

    # set_coord_info never had a 'prj' parameter; test it as unhandled keyword
    with pytest.raises(TypeError):
        sg.set_coord_info(prj=not_a_file)


@pytest.mark.parametrize(
    "ivlist1, ivlist2, expected",
    [
        ([0, 1, 2, 0], [1, 0, 3, 1], True),
        ([0, 1, 2, 0], [0, 2, 3, 0], True),
        ([0, 1, 2, 0], [0, 3, 4, 0], False),
        ([0, 1, 2, 0], [3, 4, 5, 3], False),
    ],
    ids=["shared_edge", "closing_edge", "shared_vertex", "disjoint"],
)
def test_shared_face(ivlist1, ivlist2, expected):
    assert shared_face(ivlist1, ivlist2) is expected
    assert shared_face(ivlist2, ivlist1) is expected


@requires_pkg("shapely")
def test_tocvfd_conforming_voronoi():
    # Four conforming Voronoi cells with a legitimate 0.205 m edge h1-h2.
    # A nearby vertex must not be inserted into an already shared long face.
    h1 = (761.6588, 226.6929)
    h2 = (761.8516, 226.7616)
    vertdict = {
        0: [
            (1377.0698, 53.9094),
            (1531.84, -218.4504),
            (983.2838, -719.9512),
            (653.5306, -403.9829),
            h1,
            h2,
            (1377.0698, 53.9094),
        ],
        1: [
            h1,
            (653.5306, -403.9829),
            (29.5072, -478.2542),
            (-263.5475, 28.6513),
            (-84.6841, 419.1418),
            (181.5654, 493.3532),
            h1,
        ],
        2: [
            (1518.7649, 417.5726),
            (1377.0698, 53.9094),
            h2,
            (1010.2436, 646.2797),
            (1379.6291, 658.2399),
            (1518.7649, 417.5726),
        ],
        3: [
            h2,
            h1,
            (181.5654, 493.3532),
            (486.2154, 1094.5056),
            (899.4437, 988.0309),
            (1010.2436, 646.2797),
            h2,
        ],
    }

    verts, iverts = to_cvfd(vertdict)
    for icell, points in vertdict.items():
        np.testing.assert_array_equal(verts[iverts[icell]], points)


@requires_pkg("shapely")
def test_tocvfd1():
    vertdict = {}
    vertdict[0] = [(0, 0), (100, 0), (100, 100), (0, 100), (0, 0)]
    vertdict[1] = [(100, 0), (120, 0), (120, 20), (100, 20), (100, 0)]
    verts, iverts = to_cvfd(vertdict)
    assert 6 in iverts[0]


@requires_pkg("shapely")
def test_tocvfd2():
    vertdict = {}
    vertdict[0] = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
    vertdict[1] = [(1, 0), (3, 0), (3, 2), (1, 2), (1, 0)]
    verts, iverts = to_cvfd(vertdict)
    assert [1, 4, 5, 6, 2, 1] in iverts


@requires_pkg("shapely")
def test_tocvfd3():
    # create the nested grid described in the modflow-usg documentation

    # outer grid
    nlay = 1
    nrow = ncol = 7
    delr = 100.0 * np.ones(ncol)
    delc = 100.0 * np.ones(nrow)
    tp = np.zeros((nrow, ncol))
    bt = -100.0 * np.ones((nlay, nrow, ncol))
    # Create refine_mask: cells with value 0 will be refined
    refine_mask = np.ones((nlay, nrow, ncol))
    refine_mask[:, 2:5, 2:5] = 0
    sg1 = StructuredGrid(delr=delr, delc=delc, top=tp, botm=bt)
    # inner grid
    nlay = 1
    nrow = ncol = 9
    delr = 100.0 / 3.0 * np.ones(ncol)
    delc = 100.0 / 3.0 * np.ones(nrow)
    tp = np.zeros((nrow, ncol))
    bt = -100 * np.ones((nlay, nrow, ncol))
    idomain = np.ones((nlay, nrow, ncol))
    sg2 = StructuredGrid(
        delr=delr,
        delc=delc,
        top=tp,
        botm=bt,
        xoff=200.0,
        yoff=200,
        idomain=idomain,
    )

    # Use Lgr class to create DISV grid from nested grids
    lgr = Lgr.from_parent_grid(sg1, refine_mask, ncpp=3, ncppl=1)
    gridprops = lgr.to_disv_gridprops()
    assert "ncpl" in gridprops
    assert "nvert" in gridprops
    assert "vertices" in gridprops
    assert "cell2d" in gridprops

    ncpl = gridprops["ncpl"]
    nvert = gridprops["nvert"]
    vertices = gridprops["vertices"]
    cell2d = gridprops["cell2d"]
    assert ncpl == 121
    assert nvert == 148  # Lgr includes hanging vertices and deduplicates vertices
    assert len(vertices) == nvert
    assert len(cell2d) == 121

    # spot check information for cell 28 (zero based)
    answer = [28, 250.0, 150.0, 6, 42, 142, 143, 43, 51, 50]
    for i, j in zip(cell2d[28], answer):
        assert i == j, f"{i} not equal {j}"


@requires_pkg("shapely")
def test_tocvfd4():
    vertdict = {
        0: [
            (5950816.752319336, 18880170.417907715),
            (5954210.671081543, 18884215.132507324),
            (5958255.385681152, 18880821.213684082),
            (5954861.467102051, 18876776.499084473),
            (5950816.752319336, 18880170.417907715),
        ],
        1: [
            (5954210.671081543, 18884215.132507324),
            (5957604.58972168, 18888259.846923828),
            (5961649.304077148, 18884865.928527832),
            (5958255.385681152, 18880821.213684082),
            (5954210.671081543, 18884215.132507324),
        ],
        2: [
            (5957604.58972168, 18888259.846923828),
            (5960998.508300781, 18892304.561523438),
            (5965043.222900391, 18888910.64312744),
            (5961649.304077148, 18884865.928527832),
            (5957604.58972168, 18888259.846923828),
        ],
        3: [
            (5954861.467102051, 18876776.499084473),
            (5958255.385681152, 18880821.213684082),
            (5962300.100280762, 18877427.29510498),
            (5958906.18170166, 18873382.580322266),
            (5954861.467102051, 18876776.499084473),
        ],
        4: [
            (5958255.385681152, 18880821.213684082),
            (5961649.304077148, 18884865.928527832),
            (5965694.018920898, 18881472.00970459),
            (5962300.100280762, 18877427.29510498),
            (5958255.385681152, 18880821.213684082),
        ],
        5: [
            (5961649.304077148, 18884865.928527832),
            (5963346.263671875, 18886888.285705566),
            (5965368.6209106445, 18885191.32647705),
            (5963671.661682129, 18883168.96887207),
            (5961649.304077148, 18884865.928527832),
        ],
        6: [
            (5963671.661682129, 18883168.96887207),
            (5965368.6209106445, 18885191.32647705),
            (5967390.978271484, 18883494.366882324),
            (5965694.018920898, 18881472.00970459),
            (5963671.661682129, 18883168.96887207),
        ],
        7: [
            (5958906.18170166, 18873382.580322266),
            (5962300.100280762, 18877427.29510498),
            (5966344.814697266, 18874033.376708984),
            (5962950.8963012695, 18869988.66192627),
            (5958906.18170166, 18873382.580322266),
        ],
        8: [
            (5962300.100280762, 18877427.29510498),
            (5963997.059692383, 18879449.652526855),
            (5966019.416687012, 18877752.692871094),
            (5964322.457519531, 18875730.335876465),
            (5962300.100280762, 18877427.29510498),
        ],
        9: [
            (5963997.059692383, 18879449.652526855),
            (5965694.018920898, 18881472.00970459),
            (5967716.376281738, 18879775.050476074),
            (5966019.416687012, 18877752.692871094),
            (5963997.059692383, 18879449.652526855),
        ],
        10: [
            (5965694.018920898, 18881472.00970459),
            (5967390.978271484, 18883494.366882324),
            (5969413.335510254, 18881797.407714844),
            (5967716.376281738, 18879775.050476074),
            (5965694.018920898, 18881472.00970459),
        ],
    }
    verts, iverts = to_cvfd(vertdict)
    assert iverts[4] == [2, 5, 13, 10, 17, 8, 2]


@requires_pkg("shapely", "scipy")
@requires_exe("triangle")
@pytest.mark.parametrize(
    "max_area,domain_size",
    [
        (0.1, 2),  # Simple: small domain, large max_area -> few cells
        (0.02, 5),  # More complex: larger domain, smaller max_area -> more cells
    ],
    ids=["simple_voronoi", "complex_voronoi"],
)
def test_voronoi_hanging_node_check(function_tmpdir, max_area, domain_size):
    """
    Addresses github.com/modflowpy/flopy/issues/2427

    Tests hanging node check works on programmatically generated Voronoi
    grids. Grids with clean geometry should successfully converge, while
    the presence of floating-point artifacts like duplicate vertices may
    prevent convergence.
    """
    import warnings

    tri = Triangle(maximum_area=max_area, angle=30, model_ws=function_tmpdir)
    poly = np.array(
        ((0, 0), (domain_size, 0), (domain_size, domain_size), (0, domain_size))
    )
    tri.add_polygon(poly)
    tri.build(verbose=False)
    vor = VoronoiGrid(tri)

    vertdict = {}
    for icell, iverts_cell in enumerate(vor.iverts):
        points = []
        for iv in iverts_cell:
            points.append(tuple(vor.verts[iv]))
        points.append(points[0])  # close the polygon
        vertdict[icell] = points

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        verts_skip, iverts_skip = to_cvfd(vertdict, skip_hanging_node_check=True)
        assert len(w) == 0

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        verts_check, iverts_check = to_cvfd(vertdict, skip_hanging_node_check=False)
        assert len(w) == 0

    assert len(iverts_skip) == len(iverts_check)
    assert len(iverts_skip) == len(vertdict)


@requires_pkg("shapely")
def test_area_centroid_polygon():
    pts = [
        (685053.450097303, 6295544.549730939),
        (685055.8377391606, 6295545.167682521),
        (685057.3028430222, 6295542.712221102),
        (685055.3500302795, 6295540.907246565),
        (685053.2040466429, 6295542.313082705),
        (685053.450097303, 6295544.549730939),
    ]
    xc, yc = centroid_of_polygon(pts)
    result = np.array([xc, yc])
    answer = np.array((685055.1035824707, 6295543.12059913))
    assert np.allclose(result, answer), "cvfdutil centroid of polygon incorrect"
    x, y = list(zip(*pts))
    result = area_of_polygon(x, y)
    answer = 11.228131838368032
    assert np.allclose(result, answer), "cvfdutil area of polygon incorrect"


def test_unstructured_grid_shell():
    # constructor with no arguments.  incomplete shell should exist
    g = UnstructuredGrid()
    assert g.nlay is None
    assert g.nnodes is None
    assert g.ncpl is None
    assert not g.grid_varies_by_layer
    assert not g.is_valid
    assert not g.is_complete


def test_unstructured_grid_dimensions():
    # constructor with just dimensions
    ncpl = [1, 10, 1]
    g = UnstructuredGrid(ncpl=ncpl)
    assert np.allclose(g.ncpl, ncpl)
    assert g.nlay == 3
    assert g.nnodes == 12
    assert not g.is_valid
    assert not g.is_complete
    assert not g.grid_varies_by_layer


@pytest.mark.parametrize("method", ["rook", "queen"])
def test_unstructured_grid_without_vertices(method):
    g = UnstructuredGrid(ncpl=[4])
    assert g.nvert is None
    with pytest.raises(TypeError, match="UnstructuredGrid has no cell vertices"):
        g.neighbors(method=method)


@pytest.mark.parametrize("method", ["rook", "queen"])
def test_vertex_grid_without_vertices(method):
    g = VertexGrid(nlay=1, ncpl=4)
    assert g.nvert is None
    with pytest.raises(TypeError, match="VertexGrid has no cell vertices"):
        g.neighbors(method=method)


def test_unstructured_minimal_grid_ctor(minimal_unstructured_grid_info):
    # pass in simple 2 cell minimal grid to make grid valid
    d = minimal_unstructured_grid_info
    g = UnstructuredGrid(**d)
    assert np.allclose(g.ncpl, np.array([2], dtype=int))
    assert g.nlay == 1
    assert g.nnodes == 2
    assert g.is_valid
    assert not g.is_complete
    assert not g.grid_varies_by_layer
    assert g._vertices == d["vertices"]
    assert g._iverts == d["iverts"]
    assert g._xc == d["xcenters"]
    assert g._yc == d["ycenters"]
    grid_lines = [
        [(0.0, 0), (0.0, 1.0)],
        [(0.0, 1), (1.0, 1.0)],
        [(1.0, 1), (1.0, 0.0)],
        [(1.0, 0), (0.0, 0.0)],
        [(1.0, 0), (1.0, 1.0)],
        [(1.0, 1), (2.0, 1.0)],
        [(2.0, 1), (2.0, 0.0)],
        [(2.0, 0), (1.0, 0.0)],
    ]
    assert g.grid_lines == grid_lines, f"\n{g.grid_lines} \n /=   \n{grid_lines}"
    assert g.extent == (0, 2, 0, 1)
    xv, yv, zv = g.xyzvertices
    assert xv == [[0, 1, 1, 0], [1, 2, 2, 1]]
    assert yv == [[1, 1, 0, 0], [1, 1, 0, 0]]
    assert zv is None


def test_unstructured_complete_grid_ctor(minimal_unstructured_grid_info):
    # pass in simple 2 cell complete grid to make grid valid, and put each
    # cell in a different layer
    d = minimal_unstructured_grid_info
    ncpl = [1, 1]
    top = [1, 0]
    top = np.array(top)
    botm = [0, -1]
    botm = np.array(botm)
    g = UnstructuredGrid(
        ncpl=ncpl, top=top, botm=botm, **minimal_unstructured_grid_info
    )
    assert np.allclose(g.ncpl, np.array([1, 1], dtype=int))
    assert g.nlay == 2
    assert g.nnodes == 2
    assert g.is_valid
    assert not g.is_complete
    assert g.grid_varies_by_layer
    assert g._vertices == d["vertices"]
    assert g._iverts == d["iverts"]
    assert g._xc == d["xcenters"]
    assert g._yc == d["ycenters"]
    grid_lines = {
        0: [
            [(0.0, 0.0), (0.0, 1.0)],
            [(0.0, 1.0), (1.0, 1.0)],
            [(1.0, 1.0), (1.0, 0.0)],
            [(1.0, 0.0), (0.0, 0.0)],
        ],
        1: [
            [(1.0, 0.0), (1.0, 1.0)],
            [(1.0, 1.0), (2.0, 1.0)],
            [(2.0, 1.0), (2.0, 0.0)],
            [(2.0, 0.0), (1.0, 0.0)],
        ],
    }
    assert isinstance(g.grid_lines, dict)
    assert g.grid_lines == grid_lines, f"\n{g.grid_lines} \n /=   \n{grid_lines}"
    assert g.extent == (0, 2, 0, 1)
    xv, yv, zv = g.xyzvertices
    assert xv == [[0, 1, 1, 0], [1, 2, 2, 1]]
    assert yv == [[1, 1, 0, 0], [1, 1, 0, 0]]
    assert np.allclose(zv, np.array([[1, 0], [0, -1]]))


@requires_pkg("shapely")
@requires_exe("triangle")
def test_triangle_unstructured_grid(function_tmpdir):
    maximum_area = 30000.0
    extent = (214270.0, 221720.0, 4366610.0, 4373510.0)
    domainpoly = [
        (extent[0], extent[2]),
        (extent[1], extent[2]),
        (extent[1], extent[3]),
        (extent[0], extent[3]),
    ]
    tri = Triangle(
        maximum_area=maximum_area,
        angle=30,
        model_ws=function_tmpdir,
    )
    tri.add_polygon(domainpoly)
    tri.build(verbose=False)
    verts = [[iv, x, y] for iv, (x, y) in enumerate(tri.verts)]
    iverts = tri.iverts
    xc, yc = tri.get_xcyc().T
    ncpl = np.array([len(iverts)])
    g = UnstructuredGrid(
        vertices=verts,
        iverts=iverts,
        ncpl=ncpl,
        xcenters=xc,
        ycenters=yc,
    )
    assert len(g.grid_lines) == 8190
    assert g.nnodes == g.ncpl == 2730


@requires_pkg("shapely", "scipy")
@requires_exe("triangle")
def test_voronoi_vertex_grid(function_tmpdir):
    xmin = 0.0
    xmax = 2.0
    ymin = 0.0
    ymax = 1.0
    area_max = 0.05
    tri = Triangle(maximum_area=area_max, angle=30, model_ws=function_tmpdir)
    poly = np.array(((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)))
    tri.add_polygon(poly)
    tri.build(verbose=False)

    # create vor object and VertexGrid
    vor = VoronoiGrid(tri)
    gridprops = vor.get_gridprops_vertexgrid()
    vgrid = VertexGrid(**gridprops, nlay=1)
    assert vgrid.is_valid

    # arguments for creating a mf6 disv package
    gridprops = vor.get_disv_gridprops()
    print(gridprops)
    assert gridprops["ncpl"] == 43
    assert gridprops["nvert"] == 127
    assert len(gridprops["vertices"]) == 127
    assert len(gridprops["cell2d"]) == 43


def voronoi_rectangle(ws):
    tri = Triangle(maximum_area=60.0, angle=30, model_ws=ws)
    tri.add_polygon([(0, 0), (100, 0), (100, 50), (0, 50)])
    tri.build(verbose=False)
    return VoronoiGrid(tri)


@requires_pkg("shapely", "scipy")
@requires_exe("triangle")
def test_voronoi_disu_ja_sorted(function_tmpdir):
    props = voronoi_rectangle(function_tmpdir).get_disu6_gridprops()
    ja = np.asarray(props["ja"])
    i0 = 0
    for node, n in enumerate(props["iac"]):
        row = ja[i0 : i0 + n]
        assert row[0] == node
        assert np.all(np.diff(row[1:]) > 0)
        i0 += n


@requires_pkg("shapely", "scipy")
@requires_exe("triangle", "mf6")
def test_voronoi_disu_matches_disv(function_tmpdir):
    """A DISU from a Voronoi grid gives the same heads and specific discharge
    as a DISV of the same grid, whose geometry MF6 computes itself."""
    vor = voronoi_rectangle(function_tmpdir)
    disv_props = vor.get_disv_gridprops()
    disu_props = vor.get_disu6_gridprops()
    nodes = disu_props["nodes"]
    xc = np.array([c[1] for c in disv_props["cell2d"]])
    yc = np.array([c[2] for c in disv_props["cell2d"]])
    left = np.nonzero(xc < 5)[0]
    right = np.nonzero(xc > 95)[0]
    well = int(np.argmin((xc - 50) ** 2 + (yc - 25) ** 2))

    results = []
    for name in ("disv", "disu"):
        sim = MFSimulation(sim_ws=function_tmpdir / name)
        ModflowTdis(sim)
        ModflowIms(sim, inner_dvclose=1e-10, outer_dvclose=1e-10)
        gwf = ModflowGwf(sim, modelname=name, save_flows=True)
        if name == "disv":
            ModflowGwfdisv(gwf, nlay=1, top=1.0, botm=0.0, **disv_props)
            cellids = [(0, i) for i in range(nodes)]
        else:
            ModflowGwfdisu(gwf, top=np.ones(nodes), bot=np.zeros(nodes), **disu_props)
            cellids = [(i,) for i in range(nodes)]
        ModflowGwfnpf(gwf, k=1.0, save_specific_discharge=True)
        ModflowGwfic(gwf, strt=1.0)
        ModflowGwfchd(
            gwf,
            stress_period_data=[[cellids[i], 1.0] for i in left]
            + [[cellids[i], 0.5] for i in right],
        )
        ModflowGwfwel(gwf, stress_period_data=[[cellids[well], -0.5]])
        ModflowGwfoc(
            gwf,
            head_filerecord=f"{name}.hds",
            budget_filerecord=f"{name}.cbc",
            saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
        )
        sim.write_simulation(silent=True)
        success, _ = sim.run_simulation(silent=True)
        assert success, f"{name} run failed"
        head = gwf.output.head().get_data().ravel()
        spdis = gwf.output.budget().get_data(text="DATA-SPDIS")[0]
        results.append((head, spdis["qx"], spdis["qy"]))

    for disv, disu in zip(*results):
        np.testing.assert_allclose(disu, disv, atol=1e-6)


@flaky
@requires_exe("triangle")
@requires_pkg("shapely", "scipy")
@pytest.mark.parametrize(
    "grid_case",
    [
        GridCases.voronoi_polygon,
        GridCases.voronoi_rectangle,
        GridCases.voronoi_circle,
        GridCases.voronoi_nested_circles,
        GridCases.voronoi_polygons,
        GridCases.voronoi_many_polygons,
    ],
    ids=[
        "voronoi_polygon",
        "voronoi_rectangle",
        "voronoi_circle",
        "voronoi_nested_circles",
        "voronoi_polygons",
        "voronoi_many_polygons",
    ],
)
def test_voronoi_grid(request, function_tmpdir, grid_case):
    name = request.node.name.replace("/", "_").replace("\\", "_").replace(":", "_")
    ncpl, vor, gridprops, grid = grid_case()

    # ensure that all cells have 3 or more points
    invalid_cells = [i for i, ivts in enumerate(vor.iverts) if len(ivts) < 3]
    assert len(invalid_cells) == 0

    # make a plot including invalid cells
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot()
    ax.set_aspect("equal")
    grid.plot(ax=ax)
    ax.plot(grid.xcellcenters[invalid_cells], grid.ycellcenters[invalid_cells], "ro")
    plt.savefig(function_tmpdir / f"{name}.png")

    # ensure proper number of cells. the grid may be slightly different
    # on different platforms depending which compiler triangle is built
    # with, so allow small variations.
    tol = 10
    assert abs(ncpl - gridprops["ncpl"]) <= tol
    assert len(invalid_cells) == 0


@pytest.fixture
def structured_grid():
    return GridCases().structured_small()


@pytest.fixture
def vertex_grid():
    return GridCases().vertex_small()


@pytest.fixture
def unstructured_grid():
    return GridCases().unstructured_small()


def test_structured_thickness(structured_grid):
    thickness = structured_grid.cell_thickness
    assert np.allclose(thickness, 5.0), "thicknesses != 5."

    sat_thick = structured_grid.saturated_thickness(structured_grid.botm + 10.0)
    assert np.allclose(sat_thick, thickness), "saturated thicknesses != 5."

    sat_thick = structured_grid.saturated_thickness(structured_grid.botm + 5.0)
    assert np.allclose(sat_thick, thickness), "saturated thicknesses != 5."

    sat_thick = structured_grid.saturated_thickness(structured_grid.botm + 2.5)
    assert np.allclose(sat_thick, 2.5), "saturated thicknesses != 2.5"

    sat_thick = structured_grid.saturated_thickness(structured_grid.botm)
    assert np.allclose(sat_thick, 0.0), "saturated thicknesses != 0."

    sat_thick = structured_grid.saturated_thickness(structured_grid.botm - 100.0)
    assert np.allclose(sat_thick, 0.0), "saturated thicknesses != 0."


def test_vertices_thickness(vertex_grid):
    thickness = vertex_grid.cell_thickness
    assert np.allclose(thickness, 5.0), "thicknesses != 5."

    sat_thick = vertex_grid.saturated_thickness(vertex_grid.botm + 10.0)
    assert np.allclose(sat_thick, thickness), "saturated thicknesses != 5."

    sat_thick = vertex_grid.saturated_thickness(vertex_grid.botm + 5.0)
    assert np.allclose(sat_thick, thickness), "saturated thicknesses != 5."

    sat_thick = vertex_grid.saturated_thickness(vertex_grid.botm + 2.5)
    assert np.allclose(sat_thick, 2.5), "saturated thicknesses != 2.5"

    sat_thick = vertex_grid.saturated_thickness(vertex_grid.botm)
    assert np.allclose(sat_thick, 0.0), "saturated thicknesses != 0."

    sat_thick = vertex_grid.saturated_thickness(vertex_grid.botm - 100.0)
    assert np.allclose(sat_thick, 0.0), "saturated thicknesses != 0."


def test_unstructured_thickness(unstructured_grid):
    thickness = unstructured_grid.cell_thickness
    assert np.allclose(thickness, 5.0), "thicknesses != 5."

    sat_thick = unstructured_grid.saturated_thickness(unstructured_grid.botm + 10.0)
    assert np.allclose(sat_thick, thickness), "saturated thicknesses != 5."

    sat_thick = unstructured_grid.saturated_thickness(unstructured_grid.botm + 5.0)
    assert np.allclose(sat_thick, thickness), "saturated thicknesses != 5."

    sat_thick = unstructured_grid.saturated_thickness(unstructured_grid.botm + 2.5)
    assert np.allclose(sat_thick, 2.5), "saturated thicknesses != 2.5"

    sat_thick = unstructured_grid.saturated_thickness(unstructured_grid.botm)
    assert np.allclose(sat_thick, 0.0), "saturated thicknesses != 0."

    sat_thick = unstructured_grid.saturated_thickness(unstructured_grid.botm - 100.0)
    assert np.allclose(sat_thick, 0.0), "saturated thicknesses != 0."


def test_structured_neighbors(structured_grid):
    rook_neighbors = structured_grid.neighbors(1)
    assert np.allclose(rook_neighbors, [0, 2, 4])

    queen_neighbors = structured_grid.neighbors(1, method="queen", reset=True)
    assert np.allclose(queen_neighbors, [0, 3, 4, 2, 5])


def test_vertex_neighbors(vertex_grid):
    rook_neighbors = vertex_grid.neighbors(2)
    assert np.allclose(rook_neighbors, [0, 3, 4])

    queen_neighbors = vertex_grid.neighbors(2, method="queen", reset=True)
    assert np.allclose(queen_neighbors, [0, 1, 3, 4])


def test_unstructured_neighbors(unstructured_grid):
    rook_neighbors = unstructured_grid.neighbors(5)
    assert np.allclose(rook_neighbors, [0, 10, 1, 6, 11, 2, 7, 12])

    queen_neighbors = unstructured_grid.neighbors(5, method="queen", reset=True)
    assert np.allclose(queen_neighbors, [0, 10, 1, 6, 11, 2, 3, 7, 8, 12, 13])


def test_structured_ncb_thickness():
    grid = GridCases.structured_cbd_small()
    thickness = grid.cell_thickness

    assert thickness.shape[0] == grid.nlay + np.count_nonzero(grid.laycbd), (
        "grid cell_thickness attribute returns incorrect shape"
    )

    thickness = grid.remove_confining_beds(grid.cell_thickness)
    assert thickness.shape == grid.shape, "quasi3d confining beds not properly removed"

    sat_thick = grid.saturated_thickness(grid.cell_thickness)
    assert sat_thick.shape == grid.shape, (
        "saturated_thickness confining beds not removed"
    )

    assert sat_thick[1, 0, 0] == 20, (
        "saturated_thickness is not properly indexing confining beds"
    )


@pytest.mark.parametrize(
    "grid", [GridCases.unstructured_small(), GridCases.unstructured_medium()]
)
def test_unstructured_iverts(grid):
    iverts = grid.iverts
    assert not any(None in l for l in iverts), (
        "None type should not be returned in iverts list"
    )


@pytest.mark.parametrize(
    "grid", [GridCases.structured_small(), GridCases.structured_cbd_small()]
)
def test_get_lni_structured(grid):
    for nn in range(0, grid.nnodes):
        layer, i = grid.get_lni([nn])[0]
        assert layer * grid.ncpl + i == nn


@pytest.mark.parametrize(
    "grid",
    [
        GridCases.vertex_small(),
    ],
)
def test_get_lni_vertex(grid):
    for nn in range(0, grid.nnodes):
        layer, i = grid.get_lni([nn])[0]
        assert layer * grid.ncpl + i == nn


@pytest.mark.parametrize(
    "grid", [GridCases.unstructured_small(), GridCases.unstructured_medium()]
)
def test_get_lni_unstructured(grid):
    for nn in range(0, grid.nnodes):
        layer, i = grid.get_lni([nn])[0]
        csum = [0] + list(
            np.cumsum(
                list(grid.ncpl)
                if not isinstance(grid.ncpl, int)
                else [grid.ncpl for _ in range(grid.nlay)]
            )
        )
        assert csum[layer] + i == nn


def test_structured_convert(structured_grid):
    factor = 3
    new_grid = structured_grid.convert_grid(factor=factor)

    xf = np.sum(new_grid.xvertices) / np.sum(structured_grid.xvertices)
    yf = np.sum(new_grid.yvertices) / np.sum(structured_grid.yvertices)
    zf = np.sum(new_grid.zvertices) / np.sum(structured_grid.zvertices)
    if xf != factor or yf != factor or zf != factor:
        raise AssertionError(
            "structured grid conversion is not returning proper vertices"
        )


def test_vertex_convert(vertex_grid):
    factor = 3
    new_grid = vertex_grid.convert_grid(factor=factor)

    xf = np.sum(new_grid.xvertices) / np.sum(vertex_grid.xvertices)
    yf = np.sum(new_grid.yvertices) / np.sum(vertex_grid.yvertices)
    zf = np.sum(new_grid.zvertices) / np.sum(vertex_grid.zvertices)
    if xf != factor or yf != factor or zf != factor:
        raise AssertionError(
            "structured grid conversion is not returning proper vertices"
        )


def test_unstructured_convert(unstructured_grid):
    factor = 3
    new_grid = unstructured_grid.convert_grid(factor=factor)

    xf = np.sum(new_grid.xvertices) / np.sum(unstructured_grid.xvertices)
    yf = np.sum(new_grid.yvertices) / np.sum(unstructured_grid.yvertices)
    zf = np.sum(new_grid.zvertices) / np.sum(unstructured_grid.zvertices)
    if xf != factor or yf != factor or zf != factor:
        raise AssertionError(
            "structured grid conversion is not returning proper vertices"
        )


@requires_pkg("geopandas")
def test_geodataframe(structured_grid, vertex_grid, unstructured_grid):
    geopandas = import_optional_dependency("geopandas")
    grids = (structured_grid, vertex_grid, unstructured_grid)

    for grid in grids:
        gdf = grid.to_geodataframe()
        if not isinstance(gdf, geopandas.GeoDataFrame):
            raise TypeError("geodataframe not returning GeoDataFrame object")

        geoms = gdf.geometry.values
        for node, geom in enumerate(geoms):
            coords = geom.exterior.coords
            cv = grid.get_cell_vertices(node)
            for coord in coords:
                if coord not in cv:
                    raise AssertionError(f"Cell vertices incorrect for node={node}")


def test_unstructured_iverts_cleanup():
    grid = GridCases.structured_small()

    # begin building unstructured grid information
    top = grid.top.ravel()
    botm = grid.botm[0].ravel()
    idomain = np.ones(botm.shape, dtype=int)

    # build iac and ja
    neighbors = grid.neighbors(method="rook", reset=True)
    iac, ja = [], []
    for cell, neigh in neighbors.items():
        iac.append(len(neigh) + 1)
        ja.extend([cell] + neigh)

    # build iverts and verts without using shared vertices
    verts, iverts = [], []
    xverts, yverts = grid.cross_section_vertices
    ivt = 0
    for cid, xvs in enumerate(xverts):
        yvs = yverts[cid]
        ivts = []
        for ix, vert in enumerate(xvs[:-1]):
            ivts.append(ivt)
            verts.append([ivt, vert, yvs[ix]])
            ivt += 1

        ivts.append(ivts[0])
        iverts.append(ivts)

    ugrid = UnstructuredGrid(
        vertices=verts,
        iverts=iverts,
        xcenters=grid.xcellcenters.ravel(),
        ycenters=grid.ycellcenters.ravel(),
        iac=iac,
        ja=ja,
        top=top,
        botm=botm,
        idomain=idomain,
    )

    if ugrid.nvert != (grid.ncpl * 4):
        raise AssertionError(
            "UnstructuredGrid is being built incorrectly for test case"
        )

    cleaned_vert_num = (grid.nrow + 1) * (grid.ncol + 1)
    clean_ugrid = ugrid.clean_iverts()

    if clean_ugrid.nvert != cleaned_vert_num:
        raise AssertionError("Improper number of vertices for cleaned 'shared' iverts")


def test_structured_grid_intersect_edge_case(simple_structured_grid):
    """Test StructuredGrid.intersect() edge case: out-of-bounds x,y with z.

    This tests the specific case where x,y are out of bounds and z is provided.
    The expected behavior is to return (None, nan, nan).
    """
    grid = simple_structured_grid

    # Test out-of-bounds x,y with z coordinate
    lay, row, col = grid.intersect(-50.0, -50.0, z=5.0, forgive=True)

    # Expected behavior: lay=None, row=nan, col=nan
    assert lay is None, f"Expected lay=None, got {lay}"
    assert np.isnan(row), f"Expected row=nan, got {row}"
    assert np.isnan(col), f"Expected col=nan, got {col}"


def test_structured_grid_get_node():
    sg = StructuredGrid(nlay=3, nrow=4, ncol=5, delr=np.ones(5), delc=np.ones(4))

    # 3D node numbers
    assert sg.get_node((0, 0, 0)) == [0]
    assert sg.get_node((1, 0, 0)) == [20]
    assert sg.get_node((0, 1, 2)) == [7]
    assert sg.get_node([(0, 0, 0), (1, 0, 0)]) == [0, 20]
    assert sg.get_node([(0, 0, 0), (2, 3, 4)]) == [0, 59]

    # 2D node numbers (layer ignored)
    assert sg.get_node((0, 1, 2), node2d=True) == [7]
    assert sg.get_node((1, 1, 2), node2d=True) == [7]
    assert sg.get_node((2, 1, 2), node2d=True) == [7]
    assert sg.get_node([(0, 0, 0), (1, 0, 0), (2, 1, 2)], node2d=True) == [0, 0, 7]


def test_vertex_grid_get_node():
    nlay = 3
    ncpl = 100
    vertices = [[i, float(i % 10), float(i // 10)] for i in range(121)]
    cell2d = []
    for i in range(ncpl):
        # Simple quad cells
        iv = [i, i + 1, i + 11, i + 10]
        cell2d.append([i, 0.0, 0.0, 4] + iv)
    vg = VertexGrid(
        vertices=vertices,
        cell2d=cell2d,
        nlay=nlay,
        ncpl=ncpl,
    )

    # 3D node number
    assert vg.get_node((0, 5)) == [5]
    assert vg.get_node((1, 5)) == [105]
    assert vg.get_node((2, 99)) == [299]
    assert vg.get_node([(0, 5), (1, 5)]) == [5, 105]

    # 2D node number
    assert vg.get_node((0, 5), node2d=True) == [5]
    assert vg.get_node((1, 5), node2d=True) == [5]
    assert vg.get_node((2, 5), node2d=True) == [5]
    assert vg.get_node([(0, 10), (1, 20), (2, 30)], node2d=True) == [10, 20, 30]

    with pytest.raises(ValueError, match="VertexGrid cellid must be"):
        vg.get_node((0, 1, 2))

    with pytest.raises(IndexError, match=r"Layer .* out of range"):
        vg.get_node((5, 10))

    with pytest.raises(IndexError, match=r"Cell2d .* out of range"):
        vg.get_node((0, 200))


def test_unstructured_grid_get_node():
    ncpl = [100]
    vertices = [[i, float(i % 10), float(i // 10)] for i in range(121)]
    iverts = [[i, i + 1, i + 11, i + 10] for i in range(100)]
    ug = UnstructuredGrid(
        vertices=vertices,
        iverts=iverts,
        ncpl=ncpl,
    )

    # Test plain integers
    assert ug.get_node(5) == [5]
    assert ug.get_node(10) == [10]

    # Test tuples
    assert ug.get_node((5,)) == [5]
    assert ug.get_node((10,)) == [10]

    # Test list of integers
    assert ug.get_node([5, 10, 99]) == [5, 10, 99]

    # Test list of tuples
    assert ug.get_node([(5,), (10,), (99,)]) == [5, 10, 99]

    # node2d parameter should have no effect
    assert ug.get_node(5, node2d=True) == [5]
    assert ug.get_node((5,), node2d=True) == [5]
    assert ug.get_node([5, 10], node2d=True) == [5, 10]

    with pytest.raises(ValueError, match="UnstructuredGrid cellid"):
        ug.get_node((0, 1))

    with pytest.raises(IndexError, match=r"Node .* out of range"):
        ug.get_node(200)


@pytest.mark.mf6
def test_structured_mf6_gridprops(example_data_path):
    sim = MFSimulation.load(sim_ws=example_data_path / "mf6-freyberg")
    gwf = sim.get_model()
    dis = gwf.dis
    modelgrid = gwf.modelgrid

    new_sim = MFSimulation()
    new_gwf = ModflowGwf(new_sim)
    new_dis = ModflowGwfdis(new_gwf, **modelgrid.dis_properties())
    attrs = ("delc", "delr", "top", "botm", "idomain", "xorigin", "yorigin", "angrot")
    for attr in attrs:
        v0 = getattr(dis, attr).array
        v1 = getattr(new_dis, attr).array
        if attr in ("xorigin", "yorigin", "angrot") and v0 is None:
            v0 = 0
        np.testing.assert_allclose(
            v0, v1, err_msg=f"{attr} not consistent with valid array data"
        )


def test_structured_mf2005_gridprops(example_data_path):
    mf = Modflow.load("freyberg.nam", model_ws=example_data_path / "freyberg")
    dis = mf.dis
    modelgrid = mf.modelgrid
    modelgrid.set_coord_info(0, 0, 0)

    new_model = Modflow()
    new_dis = ModflowDis(new_model, **modelgrid.dis_properties(mf2005=True))
    attrs = ("delc", "delr", "top", "botm", "nlay", "nrow", "ncol")
    for attr in attrs:
        v0 = getattr(dis, attr)
        v1 = getattr(new_dis, attr)
        if hasattr(v0, "array"):
            v0 = v0.array
            v1 = v1.array

        np.testing.assert_allclose(
            v0, v1, err_msg=f"{attr} not consistent with valid array data"
        )


@pytest.mark.mf6
def test_vertex_mf6_gridprops(example_data_path):
    sim = MFSimulation.load(sim_ws=example_data_path / "mf6" / "test003_gwftri_disv")
    gwf = sim.get_model()
    disv = gwf.disv
    modelgrid = gwf.modelgrid

    new_sim = MFSimulation()
    new_gwf = ModflowGwf(new_sim)
    new_disv = ModflowGwfdisv(new_gwf, **modelgrid.disv_properties())

    attrs = (
        "vertices",
        "top",
        "botm",
        "idomain",
        "xorigin",
        "yorigin",
        "angrot",
        "cell2d",
    )
    for attr in attrs:
        v0 = getattr(disv, attr).array
        v1 = getattr(new_disv, attr).array
        if attr in ("xorigin", "yorigin", "angrot") and v0 is None:
            v0 = 0

        if attr in ("cell2d", "vertices"):
            for col in v0.dtype.names:
                np.testing.assert_allclose(
                    v0[col],
                    v1[col],
                    err_msg=f"{attr} not consistent with valid array data",
                )
        else:
            np.testing.assert_allclose(
                v0, v1, err_msg=f"{attr} not consistent with valid array data"
            )


@pytest.mark.mf6
def test_unstructured_mf6_gridprops(example_data_path):
    sim = MFSimulation.load(sim_ws=example_data_path / "mf6" / "test006_gwf3")
    gwf = sim.get_model()
    disu = gwf.disu
    modelgrid = gwf.modelgrid

    new_sim = MFSimulation()
    new_gwf = ModflowGwf(new_sim)
    dis_props = modelgrid.disu_properties()
    dis_props["area"] = disu.area.array
    dis_props["cl12"] = disu.cl12.array
    new_disu = ModflowGwfdisu(new_gwf, **dis_props)

    attrs = ("top", "bot", "iac", "ja", "nodes", "ihc", "xorigin", "yorigin", "angrot")
    for attr in attrs:
        v0 = getattr(disu, attr).array
        v1 = getattr(new_disu, attr).array
        if attr in ("xorigin", "yorigin", "angrot") and v0 is None:
            v0 = 0

        np.testing.assert_allclose(
            v0, v1, err_msg=f"{attr} not consistent with valid array data"
        )


def test_unstructured_disu_properties_fractional_vertices():
    vertices = [[0, 0.0, 0.0], [1, 1.5, 0.0], [2, 1.5, 1.5], [3, 0.0, 1.5]]
    grid = UnstructuredGrid(
        vertices=vertices,
        iverts=[[0, 1, 2, 3]],
        xcenters=np.array([0.75]),
        ycenters=np.array([0.75]),
        top=np.array([1.0]),
        botm=np.array([0.0]),
    )
    assert grid.disu_properties()["vertices"] == vertices


def test_unstructured_mf6_gridprops2():
    nnodes = 2
    top = np.ones((nnodes,))
    botm = np.zeros((nnodes,))
    area = np.full((nnodes,), 10)
    idomain = np.ones((nnodes,), dtype=int)
    iac = [2, 2]
    ja = [1, 2, 2, 1]
    ihc = [0, 1, 0, 1]
    cl12 = [
        0,
        10,
        0,
        10,
    ]
    hwva = [
        0,
        100,
        0,
        100,
    ]

    vertices = [
        [0, 0, 0],
        [1, 0, 10],
        [2, 10, 10],
        [3, 10, 0],
        [4, 10, 20],
        [5, 20, 20],
    ]

    cell2d = [[0, 5, 5, 5, 0, 1, 2, 3, 0], [1, 15, 5, 5, 3, 2, 4, 5, 3]]
    xoff = 100
    yoff = 100
    angrot = 10

    sim = MFSimulation()
    gwf = ModflowGwf(sim, modelname="usg_test2")
    disu = ModflowGwfdisu(
        gwf,
        xorigin=xoff,
        yorigin=yoff,
        angrot=angrot,
        nodes=nnodes,
        nja=len(ja),
        nvert=len(vertices),
        top=top,
        bot=botm,
        area=area,
        idomain=idomain,
        iac=iac,
        ja=ja,
        ihc=ihc,
        cl12=cl12,
        hwva=hwva,
        vertices=vertices,
        cell2d=cell2d,
    )
    modelgrid = gwf.modelgrid

    sim2 = MFSimulation()
    gwf2 = ModflowGwf(sim2)
    disu2 = ModflowGwfdisu(gwf2, cl12=cl12, hwva=hwva, **modelgrid.disu_properties())

    attrs = (
        "top",
        "bot",
        "iac",
        "ja",
        "nodes",
        "cl12",
        "hwva",
        "ihc",
        "cell2d",
        "vertices",
        "xorigin",
        "yorigin",
        "angrot",
    )
    for attr in attrs:
        v0 = getattr(disu, attr).array
        v1 = getattr(disu2, attr).array
        if attr in ("cell2d", "vertices"):
            for col in v0.dtype.names:
                np.testing.assert_allclose(
                    v0[col],
                    v1[col],
                    err_msg=f"{attr} column: {col} not "
                    f"consistent with valid array data",
                )
        else:
            np.testing.assert_allclose(
                v0, v1, err_msg=f"{attr} not consistent with valid array data"
            )


def test_area():
    import random

    nlay = 1
    nrow = 1
    ncol = 1
    dy = random.random() * 10
    dx = random.random() * 10
    valid_area = dx * dy
    delc = np.full((nrow,), dy)
    delr = np.full((ncol,), dx)
    top = np.ones((nrow, ncol))
    botm = np.zeros((nlay, nrow, ncol), dtype=int)
    sgrid = StructuredGrid(delc=delc, delr=delr, nlay=1, top=top, botm=botm)
    cell_area = sgrid.area
    np.testing.assert_allclose(
        [
            valid_area,
        ],
        cell_area,
        err_msg="shoelace algorithm not returning valid area within tolerance",
    )

    # triangle test
    x1 = random.random() * 10
    x2 = x1 / 2
    y2 = random.random() * 10
    verts = np.array([[0, 0, 0], [1, x1, 0], [2, x2, y2]])
    # a = 0.5 * b * h
    valid_area = 0.5 * x1 * y2

    xc = np.mean(verts.T[1])
    yc = np.mean(verts.T[2])
    cell2d = [
        (0, xc, yc, 4, 0, 1, 2, 0),
    ]
    nlay = 1
    top = np.ones((len(cell2d),))
    botm = np.zeros((nlay, len(cell2d)))

    vgrid = VertexGrid(vertices=verts, cell2d=cell2d, nlay=nlay, top=top, botm=botm)
    cell_area = vgrid.area
    np.testing.assert_allclose(
        [
            valid_area,
        ],
        cell_area,
        err_msg="shoelace algorithm not returning valid area within tolerance",
    )
