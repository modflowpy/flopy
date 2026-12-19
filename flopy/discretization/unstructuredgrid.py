import copy
import os
import warnings
from os import PathLike
from typing import Union

import numpy as np
from matplotlib.path import Path

from ..utils.geometry import is_clockwise, transform
from .grid import CachedData, Grid


class UnstructuredGrid(Grid):
    """
    Class for an unstructured model grid

    Parameters
    ----------
    vertices : list
        list of vertices that make up the grid.  Each vertex consists of three
        entries [iv, xv, yv] which are the vertex number, which should be
        zero-based, and the x and y vertex coordinates.
    iverts : list
        list of vertex numbers that comprise each cell.  This list must be of
        size nodes, if the grid_varies_by_nodes argument is true, or it must
        be of size ncpl[0] if the same 2d spatial grid is used for each layer.
    xcenters : list or ndarray
        list of x center coordinates for all cells in the grid if the grid
        varies by layer or for all cells in a layer if the same grid is used
        for all layers
    ycenters : list or ndarray
        list of y center coordinates for all cells in the grid if the grid
        varies by layer or for all cells in a layer if the same grid is used
        for all layers
    top : list or ndarray
        top elevations for all cells in the grid.
    botm : list or ndarray
        bottom elevations for all cells in the grid.
    idomain : int or ndarray
        ibound/idomain value for each cell
    lenuni : int or ndarray
        model length units
    ncpl : ndarray
        one dimensional array of size nlay with the number of cells in each
        layer.  This can also be passed in as a tuple or list as long as it
        can be set using ncpl = np.array(ncpl, dtype=int).  The sum of ncpl
        must be equal to the number of cells in the grid.  ncpl is optional
        and if it is not passed in, then it is is set using
        ncpl = np.array([len(iverts)], dtype=int), which means that all
        cells in the grid are contained in a single plottable layer.
        If the model grid defined in verts and iverts applies for all model
        layers, then the length of iverts can be equal to ncpl[0] and there
        is no need to repeat all of the vertex information for cells in layers
    crs : pyproj.CRS, int, str, optional if `prjfile` is specified
        Coordinate reference system (CRS) for the model grid
        (must be projected; geographic CRS are not supported).
        The value can be anything accepted by
        :meth:`pyproj.CRS.from_user_input() <pyproj.crs.CRS.from_user_input>`,
        such as an authority string (eg "EPSG:26916") or a WKT string.
    prjfile : str or PathLike, optional if `crs` is specified
        ESRI-style projection file with well-known text defining the CRS
        for the model grid (must be projected; geographic CRS are not supported).
        beneath the top layer.
    xoff : float
        x coordinate of the origin point (lower left corner of model grid)
        in the spatial reference coordinate system
    yoff : float
        y coordinate of the origin point (lower left corner of model grid)
        in the spatial reference coordinate system
    angrot : float
        rotation angle of model grid, as it is rotated around the origin point
    iac : list or ndarray
        optional number of connections per node array
    ja : list or ndarray
        optional jagged connection array
    ihc : list or ndarray
        optional horizontal connection indicator array (for MODFLOW 6 DISU).
        For each connection in the ja array: ihc = 0 indicates a vertical
        connection, ihc = 1 or 2 indicates a horizontal connection, with 2
        indicating that horizontal connections are vertically staggered.
    **kwargs : dict, optional
        Support deprecated keyword options.

        .. deprecated:: 3.5
           The following keyword options will be removed for FloPy 3.6:

             - ``prj`` (str or PathLike): use ``prjfile`` instead.
             - ``epsg`` (int): use ``crs`` instead.
             - ``proj4`` (str): use ``crs`` instead.

    Properties
    ----------
    vertices
        returns list of vertices that make up the grid
    cell2d
        returns list of cells and their vertices

    Methods
    -------
    get_cell_vertices(cellid)
        returns vertices for a single cell at cellid.

    Notes
    -----
    This class handles spatial representation of unstructured grids.  It is
    based on the concept of being able to support multiple model layers that
    may have a different number of cells in each layer.  The array ncpl is of
    size nlay and and its sum must equal nodes.  If the length of iverts is
    equal to ncpl[0] and the number of cells per layer is the same for each
    layer, then it is assumed that the grid does not vary by layer.  In this
    case, the xcenters and ycenters arrays must also be of size ncpl[0].
    This makes it possible to efficiently store spatial grid information
    for multiple layers.

    If the spatial grid is different for each model layer, then the
    grid_varies_by_layer flag will automatically be set to false, and iverts
    must be of size nodes. The arrays for xcenters and ycenters must also
    be of size nodes.

    """

    def __init__(
        self,
        vertices=None,
        iverts=None,
        xcenters=None,
        ycenters=None,
        top=None,
        botm=None,
        idomain=None,
        lenuni=None,
        ncpl=None,
        crs=None,
        prjfile=None,
        xoff=0.0,
        yoff=0.0,
        angrot=0.0,
        iac=None,
        ja=None,
        ihc=None,
        cell2d=None,
        **kwargs,
    ):
        super().__init__(
            "unstructured",
            top=top,
            botm=botm,
            idomain=idomain,
            lenuni=lenuni,
            crs=crs,
            prjfile=prjfile,
            xoff=xoff,
            yoff=yoff,
            angrot=angrot,
            **kwargs,
        )
        if cell2d is not None:
            # modflow 6 DISU
            xcenters = np.array([i[1] for i in cell2d])
            ycenters = np.array([i[2] for i in cell2d])
            iverts = [list(t)[4:] for t in cell2d]

        # if any of these are None, then the grid is not valid
        self._vertices = vertices
        self._iverts = iverts
        self._xc = xcenters
        self._yc = ycenters

        # if either of these are None, then the grid is not complete
        self._top = top
        self._botm = botm

        self._ncpl = None
        if ncpl is not None:
            # ensure ncpl is a 1d integer array
            self.set_ncpl(ncpl)
        else:
            # ncpl is not specified, but if the grid is valid, then it is
            # assumed to be of size len(iverts)
            if self.is_valid:
                self.set_ncpl(len(iverts))

        if iverts is not None:
            if self.grid_varies_by_layer:
                msg = (
                    "Length of iverts must equal grid nodes "
                    f"({len(iverts)} {self.nnodes})"
                )
                assert len(iverts) == self.nnodes, msg
            else:
                msg = f"Length of iverts must equal ncpl ({len(iverts)} {self.ncpl})"
                assert np.all([cpl == len(iverts) for cpl in self.ncpl]), msg

        self._iac = iac
        self._ja = ja
        self._ihc = ihc

    def set_ncpl(self, ncpl):
        if isinstance(ncpl, int):
            ncpl = np.array([ncpl], dtype=int)
        if isinstance(ncpl, (list, tuple, np.ndarray)):
            ncpl = np.array(ncpl, dtype=int)
        else:
            raise TypeError("ncpl must be a list, tuple or ndarray")
        assert ncpl.ndim == 1, "ncpl must be 1d"
        self._ncpl = ncpl
        self._require_cache_updates()

    @property
    def is_valid(self):
        iv = True
        if self._iverts is None:
            iv = False
        if self._vertices is None:
            iv = False
        if self._xc is None:
            iv = False
        if self._yc is None:
            iv = False
        return iv

    @property
    def is_complete(self):
        if self.is_valid is not None and super().is_complete:
            return True
        return False

    @property
    def nlay(self):
        if self.ncpl is None:
            return None
        else:
            return self.ncpl.shape[0]

    @property
    def grid_varies_by_layer(self):
        gvbl = False
        if self.is_valid:
            if self.ncpl[0] == len(self._iverts):
                gvbl = False
            else:
                gvbl = True
        return gvbl

    @property
    def nnodes(self):
        if self.ncpl is None:
            return None
        else:
            return self.ncpl.sum()

    @property
    def nvert(self):
        return len(self._vertices)

    @property
    def cell2d(self):
        if self.is_valid:
            ncenters = len(self._xc)
            is_layered = False
            if ncenters != self.nnodes and ncenters / self.nnodes % 0:
                is_layered = True

            ix_adj = 0
            cell2d = []
            for ix in range(self.nnodes):
                if is_layered:
                    if ix % self.ncpl[0] == 0 and ix != 0:
                        ix_adj += self.ncpl[0]
                iverts = self._iverts[ix - ix_adj]
                c2drec = [
                    ix,
                    self._xc[ix - ix_adj],
                    self._yc[ix - ix_adj],
                    len(iverts),
                ]
                c2drec.extend(iverts)
                cell2d.append(c2drec)
            return cell2d

    @property
    def iverts(self):
        if self._iverts is not None:
            return [[ivt for ivt in t if ivt is not None] for t in self._iverts]

    @property
    def verts(self):
        if self._vertices is None:
            return self._vertices
        else:
            verts = np.array([list(t)[1:] for t in self._vertices], dtype=float).T
            x, y = transform(
                verts[0],
                verts[1],
                self.xoffset,
                self.yoffset,
                self.angrot_radians,
            )
            return np.array(list(zip(x, y)))

    @property
    def iac(self):
        return self._iac

    @property
    def ja(self):
        return self._ja

    @property
    def ihc(self):
        return self._ihc

    @property
    def ncpl(self):
        return self._ncpl

    @property
    def shape(self):
        return (self.nnodes,)

    @property
    def extent(self):
        self._copy_cache = False
        xvertices = np.hstack(self.xvertices)
        yvertices = np.hstack(self.yvertices)
        self._copy_cache = True
        return (
            np.min(xvertices),
            np.max(xvertices),
            np.min(yvertices),
            np.max(yvertices),
        )

    @property
    def grid_lines(self):
        """
        Creates a series of grid line vertices for drawing
        a model grid line collection.  If the grid varies by layer, then
        return a dictionary with keys equal to layers and values equal to
        grid lines.  Otherwise, just return the grid lines

        Returns:
            dict: grid lines or dictionary of lines by layer

        """
        self._copy_cache = False
        xgrid = self.xvertices
        ygrid = self.yvertices

        grdlines = None
        if self.grid_varies_by_layer:
            grdlines = {}
            icell = 0
            for ilay, numcells in enumerate(self.ncpl):
                lines = []
                for _ in range(numcells):
                    verts = xgrid[icell]
                    for ix in range(len(verts)):
                        lines.append(
                            [
                                (xgrid[icell][ix - 1], ygrid[icell][ix - 1]),
                                (xgrid[icell][ix], ygrid[icell][ix]),
                            ]
                        )
                    icell += 1
                grdlines[ilay] = lines
        else:
            grdlines = []
            for icell in range(self.ncpl[0]):
                verts = xgrid[icell]

                for ix in range(len(verts)):
                    grdlines.append(
                        [
                            (xgrid[icell][ix - 1], ygrid[icell][ix - 1]),
                            (xgrid[icell][ix], ygrid[icell][ix]),
                        ]
                    )

        self._copy_cache = True
        return grdlines

    @property
    def xyzcellcenters(self):
        """
        Method to get cell centers and set to grid
        """
        cache_index = "cellcenters"
        if (
            cache_index not in self._cache_dict
            or self._cache_dict[cache_index].out_of_date
        ):
            self._build_grid_geometry_info()
        if self._copy_cache:
            return self._cache_dict[cache_index].data
        else:
            return self._cache_dict[cache_index].data_nocopy

    @property
    def xyzvertices(self):
        """
        Method to get model grid vertices

        Returns:
            list of dimension ncpl by nvertices
        """
        cache_index = "xyzgrid"
        if (
            cache_index not in self._cache_dict
            or self._cache_dict[cache_index].out_of_date
        ):
            self._build_grid_geometry_info()
        if self._copy_cache:
            return self._cache_dict[cache_index].data
        else:
            return self._cache_dict[cache_index].data_nocopy

    @property
    def cross_section_vertices(self):
        """
        Method to get vertices for cross-sectional plotting

        Returns
        -------
            xvertices, yvertices
        """
        xv, yv = self.xyzvertices[0], self.xyzvertices[1]
        if len(xv) == self.ncpl[0]:
            xv *= self.nlay
            yv *= self.nlay
        return xv, yv

    def cross_section_lay_ncpl_ncb(self, ncb):
        """
        Get PlotCrossSection compatible layers, ncpl, and ncb
        variables

        Parameters
        ----------
        ncb : int
            number of confining beds

        Returns
        -------
            tuple : (int, int, int) layers, ncpl, ncb
        """
        return 1, self.nnodes, 0

    def cross_section_nodeskip(self, nlay, xypts):
        """
        Get a nodeskip list for PlotCrossSection. This is a correction
        for UnstructuredGridPlotting

        Parameters
        ----------
        nlay : int
            nlay is nlay + ncb
        xypts : dict
            dictionary of node number and xyvertices of a cross-section

        Returns
        -------
            list : n-dimensional list of nodes to not plot for each layer
        """
        strt = 0
        end = 0
        nodeskip = []
        for ncpl in self.ncpl:
            end += ncpl
            layskip = []
            for nn, verts in xypts.items():
                if strt <= nn < end:
                    continue
                else:
                    layskip.append(nn)

            strt += ncpl
            nodeskip.append(layskip)

        return nodeskip

    def cross_section_adjust_indicies(self, k, cbcnt):
        """
        Method to get adjusted indices by layer and confining bed
        for PlotCrossSection plotting

        Parameters
        ----------
        k : int
            zero based model layer
        cbcnt : int
            confining bed counter

        Returns
        -------
            tuple: (int, int, int) (adjusted layer, nodeskip layer, node
            adjustment value based on number of confining beds and the layer)
        """
        return 1, k + 1, 0

    def cross_section_set_contour_arrays(
        self, plotarray, xcenters, head, elev, projpts
    ):
        """
        Method to set contour array centers for rare instances where
        matplotlib contouring is preferred over trimesh plotting

        Parameters
        ----------
        plotarray : np.ndarray
            array of data for contouring
        xcenters : np.ndarray
            xcenters array
        head : np.ndarray
            head array to adjust cell centers location
        elev : np.ndarray
            cell elevation array
        projpts : dict
            dictionary of projected cross sectional vertices

        Returns
        -------
            tuple: (np.ndarray, np.ndarray, np.ndarray, bool)
            plotarray, xcenter array, ycenter array, and a boolean flag
            for contouring
        """
        if self.ncpl[0] != self.nnodes:
            return plotarray, xcenters, None, False
        else:
            zcenters = []
            if isinstance(head, np.ndarray):
                head = head.reshape(1, self.nnodes)
                head = np.vstack((head, head))
            else:
                head = elev.reshape(2, self.nnodes)

            elev = elev.reshape(2, self.nnodes)
            for k, ev in enumerate(elev):
                if k == 0:
                    zc = [
                        ev[i] if head[k][i] > ev[i] else head[k][i]
                        for i in sorted(projpts)
                    ]
                else:
                    zc = [ev[i] for i in sorted(projpts)]
                zcenters.append(zc)

            plotarray = np.vstack((plotarray, plotarray))
            xcenters = np.vstack((xcenters, xcenters))
            zcenters = np.array(zcenters)

            return plotarray, xcenters, zcenters, True

    @property
    def map_polygons(self):
        """
        Property to get Matplotlib polygon objects for the modelgrid

        Returns
        -------
            list or dict of matplotlib.collections.Polygon
        """
        from matplotlib.path import Path

        cache_index = "xyzgrid"
        if (
            cache_index not in self._cache_dict
            or self._cache_dict[cache_index].out_of_date
        ):
            self.xyzvertices
            self._polygons = None

        if self._polygons is None:
            if self.grid_varies_by_layer:
                self._polygons = {}
                ilay = 0
                lay_break = np.cumsum(self.ncpl)
                for nn in range(self.nnodes):
                    if nn in lay_break:
                        ilay += 1

                    if ilay not in self._polygons:
                        self._polygons[ilay] = []

                    p = Path(self.get_cell_vertices(nn))
                    self._polygons[ilay].append(p)
            else:
                self._polygons = [
                    Path(self.get_cell_vertices(nn)) for nn in range(self.ncpl[0])
                ]

        return copy.copy(self._polygons)

    def disu_properties(self, mfusg=False):
        """
        Method that returns disu properties from the grid for constructing
        DISU packages for MFUSG and MF6. Note: not all required information for
        DISU construction is stored in the UnstructuredGrid class, CL12 and HWVA
        is not available from the Grid. Please double-check the properties returned
        on a case by case basis and fill in where necessary for individual applications

        Parameters
        ----------
        mfusg : bool
            boolean flag for specifying modflow USG DISU properties

        Returns
        -------
        dict : dictionary of unstructured discretization properties
        """

        dis_props = {
            "top": self._top,
            "bot": self._botm,
            "iac": self._iac,
            "ja": self._ja,
        }
        if mfusg:
            dis_props["nodelay"] = self.ncpl
            dis_props["ivc"] = np.where(self._ihc < 1, 1, 0)

        else:
            dis_props["nodes"] = self.nnodes
            dis_props["ihc"] = self._ihc
            dis_props["idomain"] = self.idomain
            dis_props["xorigin"] = self.xoffset
            dis_props["yorigin"] = self.yoffset
            dis_props["angrot"] = self.angrot

            if self.is_valid:
                dis_props["vertices"] = [[int(i) for i in v] for v in self._vertices]
                cell2d = []
                for ix, iv in enumerate(self._iverts):
                    c2d = tuple(
                        [ix, self._xc[ix], self._yc[ix], len(iv)]
                        + [int(i) for i in list(iv)]
                    )
                    cell2d.append(c2d)
                dis_props["cell2d"] = cell2d

        if self.is_valid:
            dis_props["area"] = self.area

        return dis_props

    def to_geodataframe(self):
        """
        Returns a geopandas GeoDataFrame of the model grid

        Returns
        -------
            GeoDataFrame
        """
        cache_index = "gdf_polys"
        if (
            cache_index not in self._cache_dict
            or self._cache_dict[cache_index].out_of_date
        ):
            polys = [[self.get_cell_vertices(nn)] for nn in range(self.nnodes)]
            self._cache_dict[cache_index] = CachedData(polys)
        else:
            polys = self._cache_dict[cache_index].data_nocopy

        gdf = super().to_geodataframe(polys)
        if self.nlay > 1:
            lays = []
            for ix, ncpl in enumerate(self.ncpl):
                lays.extend([ix + 1] * ncpl)
            gdf["layer"] = lays
        if self.idomain is not None:
            active = np.where(
                self.idomain.reshape(
                    (self.nnodes),
                )
                > 0,
                1,
                0,
            )
            gdf["active"] = active
        else:
            gdf["active"] = 1

        return gdf

    @property
    def geo_dataframe(self):
        """
        DEPRECATED -- Use to_geodataframe() instead. Will be removed in 3.11

        Returns a geopandas GeoDataFrame of the model grid

        Returns
        -------
            GeoDataFrame
        """
        import warnings

        warnings.warn(
            "geo_dataframe has been deprecated, use to_geodataframe() instead",
            DeprecationWarning,
        )
        return self.to_geodataframe()

    def grid_line_geodataframe(self):
        """
        Method to get a GeoDataFrame of grid lines

        Returns
        -------
            GeoDataFrame
        """
        gdf = super().to_geodataframe(self.grid_lines, featuretype="LineString")
        gdf = gdf.rename(columns={"node": "number"})
        return gdf

    def neighbors(self, node=None, **kwargs):
        """
        Method to get nearest neighbors of a cell

        Parameters
        ----------
        node : int
            model grid node number

        ** kwargs:
            method : str
                "iac" for specified connections from the DISU package
                "rook" for shared edge neighbors
                "queen" for shared vertex neighbors
            reset : bool
                flag to reset the neighbor calculation

        Returns
        -------
            list or dict : list of cell node numbers or dict of all cells and
                neighbors
        """
        method = kwargs.pop("method", None)
        reset = kwargs.pop("reset", False)
        if method == "iac":
            if self._neighbors is None or reset:
                neighbors = {}
                idx0 = 0
                for node, ia in enumerate(self._iac):
                    idx1 = idx0 + ia
                    neighbors[node] = list(self._ja[idx0 + 1 : idx1])
                self._neighbors = neighbors
            if node is not None:
                return self._neighbors[node]
            else:
                return self._neighbors
        else:
            return super().neighbors(node=node, method=method, reset=reset)

    def convert_grid(self, factor):
        """
        Method to scale the model grid based on user supplied scale factors

        Parameters
        ----------
        factor

        Returns
        -------
            Grid object
        """
        if self.is_complete:
            return UnstructuredGrid(
                vertices=[[i[0], i[1] * factor, i[2] * factor] for i in self._vertices],
                iverts=self._iverts,
                xcenters=self._xc * factor,
                ycenters=self._yc * factor,
                top=self.top * factor,
                botm=self.botm * factor,
                idomain=self.idomain,
                xoff=self.xoffset * factor,
                yoff=self.yoffset * factor,
                angrot=self.angrot,
                iac=self._iac,
                ja=self._ja,
                ihc=self._ihc,
            )
        else:
            raise AssertionError("Grid is not complete and cannot be converted")

    def clean_iverts(self, inplace=False):
        """
        Method to clean up duplicated iverts/verts when vertex information
        is supplied in the unstructured grid.

        Parameters:
        ----------
        inplace : bool
            flag to clean and reset iverts in the current modelgrid object.
            Default is False and returns a new modelgrid object

        Returns
        -------
        UnstructuredGrid or None
        """
        if self.is_valid:
            vset = {}
            for rec in self._vertices:
                vert = (rec[1], rec[2])
                if vert in vset:
                    vset[vert].add(rec[0])
                else:
                    vset[vert] = {rec[0]}

            cnt = 0
            ivert_remap = {}
            vertices = []
            for (xv, yv), iverts in vset.items():
                for iv in iverts:
                    ivert_remap[iv] = cnt
                vertices.append((cnt, xv, yv))
                cnt += 1

            iverts = [[ivert_remap[v] for v in ivs] for ivs in self.iverts]
            if inplace:
                self._vertices = vertices
                self._iverts = iverts
                self._require_cache_updates()
            else:
                return UnstructuredGrid(
                    vertices,
                    iverts=iverts,
                    xcenters=self._xc,
                    ycenters=self._yc,
                    top=self._top,
                    botm=self._botm,
                    idomain=self._idomain,
                    lenuni=self.lenuni,
                    ncpl=self._ncpl,
                    crs=self._crs,
                    prjfile=self._prjfile,
                    xoff=self.xoffset,
                    yoff=self.yoffset,
                    angrot=self.angrot,
                    iac=self._iac,
                    ja=self._ja,
                    ihc=self._ihc,
                )

    def intersect(self, x, y, z=None, local=False, forgive=False):
        """
        Get the CELL2D number of a point with coordinates x and y

        When the point is on the edge of two cells, the cell with the lowest
        CELL2D number is returned.

        Supports both scalar and array inputs for vectorized operations.

        Parameters
        ----------
        x : float or array-like
            The x-coordinate(s) of the requested point(s)
        y : float or array-like
            The y-coordinate(s) of the requested point(s)
        z : float, array-like, or None
            optional, z-coordinate(s) of the requested point(s)
        local: bool (optional)
            If True, x and y are in local coordinates (defaults to False)
        forgive: bool (optional)
            Forgive x,y arguments that fall outside the model grid and
            return NaNs instead (defaults to False - will throw exception)

        Returns
        -------
        icell2d : int or ndarray
            The CELL2D number(s). Returns int for scalar input,
            ndarray for array input.

        """
        # Check if inputs are scalar
        x_is_scalar = np.isscalar(x)
        y_is_scalar = np.isscalar(y)
        z_is_scalar = z is None or np.isscalar(z)
        is_scalar_input = x_is_scalar and y_is_scalar and z_is_scalar

        # Convert to arrays for uniform processing
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        if z is not None:
            z = np.atleast_1d(z)

        # Validate array shapes
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        if z is not None and len(z) != len(x):
            raise ValueError("z must have the same length as x and y")

        if local:
            # transform x and y to real-world coordinates
            x, y = super().get_coords(x, y)

        xv, yv, zv = self.xyzvertices

        if self.grid_varies_by_layer:
            ncpl = self.nnodes
        else:
            ncpl = self.ncpl[0]

        # Initialize result array
        n_points = len(x)
        results = np.full(n_points, np.nan if forgive else -1, dtype=float)

        # Process each point
        for i in range(n_points):
            xi, yi = x[i], y[i]
            zi = z[i] if z is not None else None
            found = False

            for icell2d in range(ncpl):
                xa = np.array(xv[icell2d])
                ya = np.array(yv[icell2d])
                # x and y at least have to be within the bounding box of the cell
                if (
                    np.any(xi <= xa)
                    and np.any(xi >= xa)
                    and np.any(yi <= ya)
                    and np.any(yi >= ya)
                ):
                    if is_clockwise(xa, ya):
                        radius = -1e-9
                    else:
                        radius = 1e-9
                    path = Path(np.stack((xa, ya)).transpose())
                    # use a small radius, so that the edge of the cell is included
                    if path.contains_point((xi, yi), radius=radius):
                        if zi is None:
                            results[i] = icell2d
                            found = True
                            break

                        # Search through layers for z-coordinate
                        cell_idx_3d = icell2d
                        for lay in range(self.nlay):
                            if zv[0, cell_idx_3d] >= zi >= zv[1, cell_idx_3d]:
                                results[i] = cell_idx_3d
                                found = True
                                break
                            # Move to next layer
                            if lay < self.nlay - 1 and not self.grid_varies_by_layer:
                                cell_idx_3d += self.ncpl[lay]
                        if found:
                            break

            if not found and not forgive:
                raise ValueError(f"point ({xi}, {yi}) is outside of the model area")

        # Return scalar if input was scalar, otherwise return array
        if is_scalar_input:
            result = results[0]
            return int(result) if not np.isnan(result) else np.nan
        else:
            # Convert to int array where not NaN
            if not forgive:
                return results.astype(int)
            else:
                # Keep as float to preserve NaN values
                valid_mask = ~np.isnan(results)
                if np.all(valid_mask):
                    return results.astype(int)
                else:
                    return results

    @property
    def top_botm(self):
        new_top = np.expand_dims(self._top, 0)
        new_botm = np.expand_dims(self._botm, 0)
        return np.concatenate((new_top, new_botm), axis=0)

    def get_cell_vertices(self, cellid=None, node=None):
        """
        Get a set of cell vertices for a single cell.

        Parameters
        ----------
        cellid : int or tuple, optional
            Cell identifier. Can be:
            - node number (int)
            - (node,) single-element tuple
        node : int, optional
            Node number, mutually exclusive with cellid

        Returns
        -------
        list
            list of (x, y) cell vertex coordinates

        Examples
        --------
        >>> import flopy
        >>> from flopy.utils.gridutil import get_disu_kwargs
        >>> disu_props = get_disu_kwargs(1, 10, 10, 1.0, 1.0, 1.0, [0.0])
        >>> ug = flopy.discretization.UnstructuredGrid(**disu_props)
        >>> ug.get_cell_vertices(5)  # node number
        >>> ug.get_cell_vertices((5,))  # (node,) tuple
        >>> ug.get_cell_vertices(node=5)  # explicit node kwarg
        >>> ug.get_cell_vertices(cellid=5)  # explicit cellid kwarg
        """

        if cellid is not None and node is not None:
            raise ValueError("cellid and node are mutually exclusive")

        if cellid is None and node is None:
            raise TypeError("expected cellid or node argument")

        idx = node if node is not None else cellid
        if isinstance(idx, (tuple, list)):
            if len(idx) == 1:
                idx = idx[0]
            else:
                raise ValueError(
                    f"cellid tuple must have 1 element for "
                    f"unstructured grids, got {len(idx)}"
                )

        self._copy_cache = False
        cell_vert = list(zip(self.xvertices[idx], self.yvertices[idx]))
        self._copy_cache = True
        return cell_vert

    def get_node(self, cellids, node2d=False):
        """
        Get node number from cellids.

        For DISU grids, cellid IS the node number. The node2d
        parameter is accepted for API consistency but has no effect.

        Parameters
        ----------
        cellid_list : int, tuple of int, or list of int/tuple
            DISU cellid(s). Can be a plain integer, a tuple (node,),
            or a list of integers or tuples.
        node2d : bool, optional
            Accepted for API consistency. Has no effect for
            unstructured grids (no layer concept).

        Returns
        -------
        list
            list of MODFLOW node numbers

        Examples
        --------
        >>> import flopy
        >>> ug = flopy.discretization.UnstructuredGrid(ncpl=[100], ...)
        >>> ug.get_node(5)
        [5]
        >>> ug.get_node((5,))
        [5]
        >>> ug.get_node([5, 10])
        [5, 10]
        >>> ug.get_node([(5,), (10,)])
        [5, 10]
        """
        if not isinstance(cellids, list):
            cellids = [cellids]

        nodes = []
        for cellid in cellids:
            # Accept both plain integers and tuples
            if isinstance(cellid, (int, np.integer)):
                node = int(cellid)
            elif isinstance(cellid, (tuple, list)):
                if len(cellid) != 1:
                    raise ValueError(
                        "UnstructuredGrid cellid tuple must have 1 element"
                    )
                node = cellid[0]
            else:
                raise TypeError(f"Expected int or tuple, got {type(cellid).__name__}")

            if node < 0 or node >= self.nnodes:
                raise IndexError(f"Node {node} out of range [0, {self.nnodes})")
            nodes.append(node)

        return nodes

    def plot(self, **kwargs):
        """
        Plot the grid lines.

        Parameters
        ----------
        kwargs : ax, colors.  The remaining kwargs are passed into the
            the LineCollection constructor.

        Returns
        -------
        lc : matplotlib.collections.LineCollection

        """
        from ..plot import PlotMapView

        layer = 0
        if "layer" in kwargs:
            layer = kwargs.pop("layer")
        mm = PlotMapView(modelgrid=self, layer=layer)
        return mm.plot_grid(**kwargs)

    def _build_grid_geometry_info(self):
        cache_index_cc = "cellcenters"
        cache_index_vert = "xyzgrid"

        vertexdict = {int(v[0]): [v[1], v[2]] for v in self._vertices}
        xcenters = self._xc
        ycenters = self._yc
        xvertices = []
        yvertices = []

        # build xy vertex and cell center info
        for iverts in self.iverts:
            xcellvert = []
            ycellvert = []
            for ix in iverts:
                xcellvert.append(vertexdict[ix][0])
                ycellvert.append(vertexdict[ix][1])

            xvertices.append(xcellvert)
            yvertices.append(ycellvert)

        zvertices, zcenters = self._zcoords()

        if self._has_ref_coordinates:
            # transform x and y
            xcenters, ycenters = self.get_coords(xcenters, ycenters)
            xvertxform = []
            yvertxform = []
            # vertices are a list within a list
            for xcellvertices, ycellvertices in zip(xvertices, yvertices):
                xcellvertices, ycellvertices = self.get_coords(
                    xcellvertices, ycellvertices
                )
                xvertxform.append(xcellvertices)
                yvertxform.append(ycellvertices)
            xvertices = xvertxform
            yvertices = yvertxform

        self._cache_dict[cache_index_cc] = CachedData([xcenters, ycenters, zcenters])
        self._cache_dict[cache_index_vert] = CachedData(
            [xvertices, yvertices, zvertices]
        )

    def get_layer_node_range(self, layer):
        node_layer_range = [0] + list(np.add.accumulate(self.ncpl))
        return node_layer_range[layer], node_layer_range[layer + 1]

    def get_xvertices_for_layer(self, layer):
        xgrid = np.array(self.xvertices, dtype=object)
        if self.grid_varies_by_layer:
            istart, istop = self.get_layer_node_range(layer)
            xgrid = xgrid[istart:istop]
        return xgrid

    def get_yvertices_for_layer(self, layer):
        ygrid = np.array(self.yvertices, dtype=object)
        if self.grid_varies_by_layer:
            istart, istop = self.get_layer_node_range(layer)
            ygrid = ygrid[istart:istop]
        return ygrid

    def get_xcellcenters_for_layer(self, layer):
        xcenters = self.xcellcenters
        if self.grid_varies_by_layer:
            istart, istop = self.get_layer_node_range(layer)
            xcenters = xcenters[istart:istop]
        return xcenters

    def get_ycellcenters_for_layer(self, layer):
        ycenters = self.ycellcenters
        if self.grid_varies_by_layer:
            istart, istop = self.get_layer_node_range(layer)
            ycenters = ycenters[istart:istop]
        return ycenters

    def get_number_plottable_layers(self, a):
        """
        Calculate and return the number of 2d plottable arrays that can be
        obtained from the array passed (a)

        Parameters
        ----------
        a : ndarray
            array to check for plottable layers

        Returns
        -------
        nplottable : int
            number of plottable layers

        """
        nplottable = 0
        if a.size == self.nnodes:
            nplottable = self.nlay
        return nplottable

    def get_plottable_layer_array(self, a, layer):
        if a.shape[0] == self.ncpl[layer]:
            # array is already the size to be plotted
            plotarray = a
        else:
            # reshape the array into size nodes and then reset range to
            # the part of the array for this layer
            plotarray = np.reshape(a, (self.nnodes,))
            istart, istop = self.get_layer_node_range(layer)
            plotarray = plotarray[istart:istop]
        assert plotarray.shape[0] == self.ncpl[layer]
        return plotarray

    def get_plottable_layer_shape(self, layer=None):
        """
        Determine the shape that is required in order to plot in 2d for
        this grid.

        Parameters
        ----------
        layer : int
            Has no effect unless grid changes by layer

        Returns
        -------
        shape : tuple
            required shape of array to plot for a layer
        """
        shp = (self.nnodes,)
        if layer is not None:
            shp = (self.ncpl[layer],)
        return shp

    @staticmethod
    def ncpl_from_ihc(ihc, iac):
        """
        Use the ihc and iac arrays to calculate the number of cells per layer
        array (ncpl) assuming that the plottable layer number is stored in
        the diagonal position of the ihc array.

        Parameters
        ----------
        ihc : ndarray
            horizontal indicator array.  If the plottable layer number is
            stored in the diagonal position, then this will be used to create
            the returned ncpl array.  plottable layer numbers must increase
            monotonically and be consecutive with node number
        iac : ndarray
            array of size nodes that has the number of connections for a cell,
            plus one for the cell itself

        Returns
        -------
        ncpl : ndarray
            number of cells per plottable layer

        """
        from ..utils.gridgen import get_ia_from_iac

        valid = False
        ia = get_ia_from_iac(iac)

        # look through the diagonal position of the ihc array, which is
        # assumed to represent the plottable zero-based layer number
        layers = ihc[ia[:-1]]

        # use np.unique to find the unique layer numbers and the occurrence
        # of each layer number
        unique_layers, ncpl = np.unique(layers, return_counts=True)

        # make sure unique layers numbers are monotonically increasing
        # and are consecutive integers
        if np.all(np.diff(unique_layers) == 1):
            valid = True
        if not valid:
            ncpl = None
        return ncpl

    # Importing

    @classmethod
    def from_argus_export(cls, file_path, nlay=1):
        """
        Create a new UnstructuredGrid from an Argus One Trimesh file

        Parameters
        ----------
        file_path : Path-like
            Path to trimesh file

        nlay : int
            Number of layers to create

        Returns
        -------
            An UnstructuredGrid
        """

        from ..utils.geometry import get_polygon_centroid

        with open(file_path) as f:
            line = f.readline()
            ll = line.split()
            ncells, nverts = ll[0:2]
            ncells = int(ncells)
            nverts = int(nverts)
            verts = np.empty((nverts, 3), dtype=float)
            xc = np.empty((ncells), dtype=float)
            yc = np.empty((ncells), dtype=float)

            # read the vertices
            f.readline()
            for ivert in range(nverts):
                line = f.readline()
                ll = line.split()
                c, iv, x, y = ll[0:4]
                verts[ivert, 0] = int(iv) - 1
                verts[ivert, 1] = x
                verts[ivert, 2] = y

            # read the cell information and create iverts, xc, and yc
            iverts = []
            for icell in range(ncells):
                line = f.readline()
                ll = line.split()
                ivlist = []
                for ic in ll[2:5]:
                    ivlist.append(int(ic) - 1)
                if ivlist[0] != ivlist[-1]:
                    ivlist.append(ivlist[0])
                iverts.append(ivlist)
                xc[icell], yc[icell] = get_polygon_centroid(verts[ivlist, 1:])

        return cls(verts, iverts, xc, yc, ncpl=np.array(nlay * [len(iverts)]))

    @classmethod
    def from_binary_grid_file(cls, file_path, verbose=False):
        """
        Instantiate a UnstructuredGrid model grid from a MODFLOW 6 binary
        grid (*.grb) file.

        Parameters
        ----------
        file_path : str
            file path for the MODFLOW 6 binary grid file
        verbose : bool
            Write information to standard output.  Default is False.

        Returns
        -------
        return : UnstructuredGrid

        """
        from ..mf6.utils.binarygrid_util import MfGrdFile

        grb_obj = MfGrdFile(file_path, verbose=verbose)
        if grb_obj.grid_type != "DISU":
            raise ValueError(
                f"Binary grid file ({os.path.basename(file_path)}) "
                "is not a vertex (DISU) grid."
            )

        iverts = grb_obj.iverts
        if iverts is not None:
            verts = grb_obj.verts
            vertc = grb_obj.cellcenters
            xc, yc = vertc[:, 0], vertc[:, 1]

            idomain = grb_obj.idomain
            xorigin = grb_obj.xorigin
            yorigin = grb_obj.yorigin
            angrot = grb_obj.angrot

            top = np.ravel(grb_obj.top)
            botm = grb_obj.bot

            return cls(
                vertices=verts,
                iverts=iverts,
                xcenters=xc,
                ycenters=yc,
                top=top,
                botm=botm,
                idomain=idomain,
                xoff=xorigin,
                yoff=yorigin,
                angrot=angrot,
            )
        else:
            raise TypeError(
                f"{os.path.basename(file_path)} binary grid file "
                "does not include vertex data"
            )

    @classmethod
    def from_gridspec(cls, file_path: Union[str, PathLike], duplicate_decimals=9):
        """
        Create an UnstructuredGrid from a grid specification file.

        Parameters
        ----------
        file_path : str or PathLike
            Path to the grid specification file
        duplicate_decimals : int
            Two vertex positions of a cell are the same if x and y each differ
            by no more than 10**-duplicate_decimals. (default is 9)

        Returns
        -------
            An UnstructuredGrid

        Notes
        -----
        A grid specification file can list the vertices of each cell as a
        three-dimensional element, for example the four vertices of the cell
        top followed by the four vertices of the cell bottom. The cell
        vertices (``iverts``) of the returned grid keep the first vertex
        listed at each (x, y) position, in the order of the file, and skip
        any later vertex at the same position. Two positions are the same if
        x and y each differ by no more than ``10**-duplicate_decimals``. A
        cell whose listed vertices all have different (x, y) positions keeps
        all of them. The first vertex listed at each position is assumed to
        go around the cell outline in order; the order is not checked.

        Cells are vertical prisms, so a cell should list each of its (x, y)
        positions the same number of times. A vertex that repeats the vertex
        number that started a ring closes the ring and is not counted. A
        corner where the cell top meets its bottom is listed at both,
        possibly with the same vertex number. A warning is issued for any
        other cell.

        The top and bottom of each cell are the highest and lowest elevation
        of its listed vertices. Where the layer surfaces are not flat, the
        elevation ranges of cells in adjacent layers can overlap, and
        ``intersect`` with ``z`` can return the cell of the layer above.
        """

        with open(file_path) as file:

            def split_line():
                return [head.upper() for head in file.readline().strip().split()]

            header = split_line()
            while header[0][0] == "#":
                header = split_line()
            if not (len(header) == 1 and header[0] == "UNSTRUCTURED") or (
                len(header) == 2 and header == ["UNSTRUCTURED", "GWF"]
            ):
                raise ValueError("Invalid GSF file, no header")

            nnodes = int(split_line()[0])
            verts_declared = int(split_line()[0])

            vertices = []
            zverts = []

            for i in range(verts_declared):
                x, y, z = split_line()
                vertices.append([i, float(x), float(y)])
                zverts.append(float(z))

            iverts = []
            xcenters = []
            ycenters = []
            layers = []
            top = []
            bot = []
            not_prism = []

            for nn in range(nnodes):
                line = split_line()

                xc = float(line[1])
                yc = float(line[2])
                lay = float(line[4])

                # make sure number of vertices provided and declared are equal
                verts_declared = int(line[5])
                verts_provided = len(line) - 6
                if verts_declared != verts_provided:
                    raise ValueError(
                        f"Cell {nn} declares {verts_declared} vertices "
                        f"but provides {verts_provided}"
                    )

                verts = [int(vert) - 1 for vert in line[6 : 6 + verts_declared]]
                elevs = [zverts[int(line[i]) - 1] for i in range(6, 6 + verts_declared)]

                xcenters.append(xc)
                ycenters.append(yc)
                layers.append(lay)
                tol = 10.0**-duplicate_decimals
                plan = []
                plan_xy = []
                count = []
                ring_start = None
                for vert in verts:
                    # skip a vertex that closes the current ring
                    if vert == ring_start:
                        ring_start = None
                        continue
                    if ring_start is None:
                        ring_start = vert
                    x, y = vertices[vert][1:]
                    for i, (xp, yp) in enumerate(plan_xy):
                        if abs(x - xp) <= tol and abs(y - yp) <= tol:
                            count[i] += 1
                            break
                    else:
                        plan.append(vert)
                        plan_xy.append((x, y))
                        count.append(1)
                if len(set(count)) > 1:
                    not_prism.append(nn)
                iverts.append(plan)
                top.append(max(elevs))
                bot.append(min(elevs))

            if not_prism:
                cells = ", ".join(str(nn) for nn in not_prism[:10])
                if len(not_prism) > 10:
                    cells += f" and {len(not_prism) - 10} more"
                warnings.warn(
                    f"Cells {cells} list some (x, y) positions of their "
                    "vertices more often than others, so they may not be "
                    f"vertical prisms ({len(not_prism)} in all)"
                )

            _, ncpl = np.unique(layers, return_counts=True)

            return cls(
                vertices=vertices,
                iverts=iverts,
                xcenters=np.array(xcenters),
                ycenters=np.array(ycenters),
                ncpl=ncpl,
                top=np.array(top),
                botm=np.array(bot),
            )
