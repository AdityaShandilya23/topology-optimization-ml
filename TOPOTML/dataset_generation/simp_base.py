from dolfin import *
import numpy as np
from sklearn.neighbors import radius_neighbors_graph


class SIMPSolver:

    def __init__(
        self,
        E,
        nu,
        nelx,
        nely,
        volfrac,
        penal,
        rmin,

        tol_err=1e-14,

        # SUPPORT
        support="near(x[0], 0.0, tol) && on_boundary",

        # LOAD
        force=(0.0, -1.0),
        load_region="boundary",
        load_domain="x[0] == nelx && x[1] <= 1",
        # Extra named constants for the load_domain CompiledSubDomain
        # cppcode (e.g. {"load_y": 12.3}), so a varying load position
        # can be a runtime parameter of ONE compiled subdomain instead
        # of getting string-formatted into the cppcode text, which
        # would make every value produce a textually distinct (and
        # therefore separately-compiled, uncached) subdomain.
        load_domain_params=None,

        # OUTPUT
        save_xdmf=False,
        xdmf_path="output/density.xdmf"
    ):

        # ==========================================================
        # STORE PARAMETERS
        # ==========================================================

        self.E = np.float64(E)
        self.nu = np.float64(nu)


        self.nelx = nelx
        self.nely = nely

        self.volfrac = np.float64(volfrac)
        # Constant (not a plain float): penal is used as a UFL
        # exponent below (density ** penal). A plain float gets
        # baked as a literal into the generated C++, so FFC has to
        # recompile the form from scratch whenever penal changes --
        # a Constant is a runtime-settable parameter of the SAME
        # compiled form, so varying penal across cases no longer
        # triggers a fresh compile each time.
        self.penal = Constant(penal)
        self.rmin = np.float64(rmin)

        self.tol_err = tol_err

        self.support_expression = support

        self.force = tuple(np.float64(x) for x in force)
        self.load_region = load_region
        self.load_domain = load_domain
        self.load_domain_params = (
            load_domain_params or {}
        )

        self.save_xdmf = save_xdmf

        # ==========================================================
        # MATERIAL
        # ==========================================================

        self.mu = Constant(self.E)
        self.lmbda = Constant(self.nu)

        def sigma(u):
            strain = sym(grad(u))

            return (
                2.0 * self.mu * strain
                + self.lmbda * tr(strain)
                * Identity(len(u))
            )

        def psi(u):

            strain = sym(grad(u))

            return (
                self.lmbda / 2.0 * tr(strain) ** 2
                + self.mu * tr(strain * strain)
            )

        self.sigma = sigma
        self.psi = psi

        # ==========================================================
        # MESH
        # ==========================================================

        self.mesh = RectangleMesh(
            Point(0, 0),
            Point(nelx, nely),
            nelx,
            nely,
            "right/left"
        )

        # ==========================================================
        # FUNCTION SPACES
        # ==========================================================

        self.U = VectorFunctionSpace(
            self.mesh,
            "P",
            1
        )

        self.D = FunctionSpace(
            self.mesh,
            "DG",
            0

        )
        self.density_initial = Function(
            self.D,
            name="density_initial"
        )


        # ==========================================================
        # FEM FUNCTIONS
        # ==========================================================

        self.u = TrialFunction(self.U)
        self.v = TestFunction(self.U)

        self.u_sol = Function(self.U)

        self.density = Function(
            self.D,
            name="density"
        )

        self.density_old = Function(self.D)
        self.density_new = Function(self.D)

        # Initial density
        self.density.vector()[:] = volfrac
        self.density_initial.vector()[:] = self.volfrac
        # ==========================================================
        # TOTAL VOLUME
        # ==========================================================

        self.V0 = assemble(
            1 * TestFunction(self.D) * dx
        )

        # ==========================================================
        # SUPPORT
        # ==========================================================

        self.bcs = self.init_support()

        # ==========================================================
        # LOAD
        # ==========================================================

        self.F = self.init_load()

        # ==========================================================
        # VARIATIONAL PROBLEM
        # ==========================================================

        self.K = inner(
            self.density ** self.penal
            * self.sigma(self.u),
            grad(self.v)
        ) * dx

        problem = LinearVariationalProblem(
            self.K,
            self.F,
            self.u_sol,
            self.bcs
        )

        self.solver = LinearVariationalSolver(problem)

        # ==========================================================
        # FILTER
        # ==========================================================

        midpoint = np.asarray(
            [
                cell.midpoint().array()[:]
                for cell in cells(self.mesh)
            ],
            dtype=np.float64
        )

        # Only cell pairs within rmin get a nonzero filter weight
        # -- np.maximum(rmin - dist, 0) zeroes out everything past
        # rmin anyway. A dense N x N distance matrix (the old
        # sklearn.metrics.pairwise approach) is O(N^2) memory even
        # though almost every entry ends up zero once the mesh is
        # more than tiny. A radius-limited neighbor graph gives the
        # exact same nonzero weights while only storing the pairs
        # that actually matter.

        neighbor_graph = radius_neighbors_graph(
            midpoint,
            radius=rmin,
            mode="distance",
            include_self=True
        )

        neighbor_graph.data = rmin - neighbor_graph.data

        self.distance_mat = neighbor_graph.tocsr()

        self.distance_sum = np.asarray(
            self.distance_mat.sum(axis=1),
            dtype=np.float64
        ).flatten()

        # ==========================================================
        # ITERATION STATE
        # ==========================================================

        self.loop = 0
        self.change = 1.0

        # ==========================================================
        # METRIC HISTORY
        # ==========================================================

        self.history = {
            "iteration": [],
            "objective": [],
            "volume": [],
            "change": []
        }

        # ==========================================================
        # XDMF
        # ==========================================================

        self.xdmf = None

        if self.save_xdmf:

            self.xdmf = XDMFFile(
                xdmf_path
            )

    # ==============================================================
    # SUPPORT
    # ==============================================================

    def init_support(self):

        support = CompiledSubDomain(
            self.support_expression,
            tol=self.tol_err,
            nelx=self.nelx,
            nely=self.nely
        )

        bcs = [
            DirichletBC(
                self.U,
                Constant((0.0, 0.0)),
                support
            )
        ]

        return bcs

    # ==============================================================
    # LOAD
    # ==============================================================

    def init_load(self):

        # ----------------------------------------------------------
        # BOUNDARY LOAD
        # ----------------------------------------------------------

        if self.load_region == "boundary":

            load_marker = MeshFunction(
                "size_t",
                self.mesh,
                self.mesh.topology().dim() - 1
            )

            load_subdomain = CompiledSubDomain(
                self.load_domain,
                tol=self.tol_err,
                nelx=self.nelx,
                nely=self.nely,
                **self.load_domain_params
            )

            load_subdomain.mark(
                load_marker,
                1
            )

            ds = Measure(
                "ds",
                domain=self.mesh,
                subdomain_data=load_marker
            )

            F = dot(
                self.v,
                Constant(self.force)
            ) * ds(1)

            return F

        # ----------------------------------------------------------
        # INTERIOR LOAD
        # ----------------------------------------------------------

        elif self.load_region == "interior":

            load_marker = MeshFunction(
                "size_t",
                self.mesh,
                self.mesh.topology().dim()
            )

            load_subdomain = CompiledSubDomain(
                self.load_domain,
                tol=self.tol_err,
                nelx=self.nelx,
                nely=self.nely,
                **self.load_domain_params
            )

            load_subdomain.mark(
                load_marker,
                1
            )

            dx_load = Measure(
                "dx",
                domain=self.mesh,
                subdomain_data=load_marker
            )

            F = dot(
                self.v,
                Constant(self.force)
            ) * dx_load(1)

            return F

        else:

            raise ValueError(
                "load_region must be "
                "'boundary' or 'interior'"
            )

    # ==============================================================
    # ONE FEM SOLVE
    # ==============================================================

    def solve(self):
        self.solver.solve()

    # ==============================================================
    # FAST L2 PROJECTION ONTO DG0
    # ==============================================================
    #
    # dolfin's project(expr, D) builds and solves a full linear
    # system (mass matrix M against the RHS vector b) every call.
    # For a DG0 target space the basis functions have disjoint
    # per-cell support, so M is exactly diagonal with M_ii equal to
    # the volume of cell i -- which is exactly self.V0, already
    # computed once in __init__. So the "solve" is just an
    # elementwise divide; no linear solver needed at all.
    # ==============================================================

    def local_project(self, expr):

        b = assemble(
            expr * TestFunction(self.D) * dx
        )

        return np.asarray(
            b.get_local() / self.V0.get_local(),
            dtype=np.float64
        )

    # ==============================================================
    # OBJECTIVE + SENSITIVITY
    # ==============================================================

    def calculate_sensitivity(self):

        objective = (
            self.density ** self.penal
            * self.psi(self.u_sol)
        )

        sensitivity = self.local_project(
            -diff(
                objective,
                self.density
            )
        )

        return objective, sensitivity

    # ==============================================================
    # FILTER
    # ==============================================================

    def filter_sensitivity(self, sensitivity):

        density_values = self.density.vector()[:]

        sensitivity = np.divide(
            self.distance_mat
            @ np.multiply(
                density_values,
                sensitivity
            ),

            np.multiply(
                density_values,
                self.distance_sum
            )
        )

        return sensitivity

    # ==============================================================
    # OPTIMALITY CRITERIA
    # ==============================================================

    def optimality_criteria(self, sensitivity):

        l1 = 0.0
        l2 = 100000.0

        move = 0.2

        while l2 - l1 > 1e-4:

            l_mid = 0.5 * (l1 + l2)

            old_density = self.density.vector()[:]

            new_density = np.maximum(
                0.001,

                np.maximum(
                    old_density - move,

                    np.minimum(
                        1.0,

                        np.minimum(
                            old_density + move,

                            old_density
                            * np.sqrt(
                                -sensitivity
                                / self.V0
                                / l_mid
                            )
                        )
                    )
                )
            )

            self.density_new.vector()[:] = new_density

            current_vol = assemble(
                self.density_new * dx
            )

            if current_vol > self.volfrac * self.V0.sum():

                l1 = l_mid

            else:

                l2 = l_mid

        return current_vol

    # ==============================================================
    # LOG METRICS
    # ==============================================================

    def log_metrics(
        self,
        objective,
        current_vol
    ):

        density_new = self.density_new.vector()[:]
        density_old = self.density_old.vector()[:]

        # Same change definition as your original code
        self.change = np.max(
        np.abs(
            density_new - density_old
            )
        )

        objective_value = (
            self.local_project(
                objective
            ).sum()
        )

        volume_fraction = (
            current_vol
            / self.V0.sum()
        )

        self.history["iteration"].append(
            self.loop
        )

        self.history["objective"].append(
            objective_value
        )

        self.history["volume"].append(
            volume_fraction
        )

        self.history["change"].append(
            self.change
        )


        #comment

        return {
            "iteration": self.loop,
            "objective": objective_value,
            "volume": volume_fraction,
            "change": self.change
        }

    # ==============================================================
    # XDMF OUTPUT
    # ==============================================================

    def write_output(self):

        if self.save_xdmf:

            self.xdmf.write(
                self.density,
                self.loop
            )

    # ==============================================================
    # COMPLETE OPTIMIZATION LOOP
    # ==============================================================

    def optimize(
        self,
        max_iter=500,
        tolerance=0.01
    ):

        self.loop = 0
        self.change = 1.0

        while (
            self.change > tolerance
            and self.loop < max_iter
        ):

            self.loop += 1

            # ------------------------------------------------------
            # SAVE OLD DENSITY
            # ------------------------------------------------------

            self.density_old.assign(
                self.density
            )

            # ------------------------------------------------------
            # FEM SOLVE
            # ------------------------------------------------------

            self.solve()

            # ------------------------------------------------------
            # OBJECTIVE + SENSITIVITY
            # ------------------------------------------------------

            objective, sensitivity = (
                self.calculate_sensitivity()
            )

            # ------------------------------------------------------
            # FILTER
            # ------------------------------------------------------

            sensitivity = (
                self.filter_sensitivity(
                    sensitivity
                )
            )

            # ------------------------------------------------------
            # OC UPDATE
            # ------------------------------------------------------

            current_vol = (
                self.optimality_criteria(
                    sensitivity
                )
            )

            # ------------------------------------------------------
            # LOG
            # ------------------------------------------------------

            metrics = self.log_metrics(
                objective,
                current_vol
            )

            # ------------------------------------------------------
            # UPDATE DENSITY
            # ------------------------------------------------------

            self.density.assign(
                self.density_new
            )

            # ------------------------------------------------------
            # OUTPUT
            # ------------------------------------------------------

            self.write_output()

        return self.history


    # ==============================================================
    # DATASET FIELD EXPORT
    # ==============================================================

    def _cell_to_grid_index(self, cell):
        x = cell.midpoint().x()
        y = cell.midpoint().y()

        i = int(np.floor(x))
        j = int(np.floor(y))

        i = max(0, min(self.nelx - 1, i))
        j = max(0, min(self.nely - 1, j))

        return i, j

    def _dg0_to_grid(self, function):
        grid_sum = np.zeros(
            (self.nely, self.nelx),
            dtype=np.float64
        )

        grid_count = np.zeros(
            (self.nely, self.nelx),
            dtype=np.float64
        )

        values = np.asarray(
            function.vector()[:],
            dtype=np.float64
        )

        for cell in cells(self.mesh):
            i, j = self._cell_to_grid_index(cell)
            k = cell.index()

            grid_sum[j, i] += values[k]
            grid_count[j, i] += 1.0

        return (
            grid_sum
            /
            np.maximum(grid_count, 1.0)
        ).astype(np.float64)

    def get_initial_density_grid(self):
        return self._dg0_to_grid(
            self.density_initial
        )

    def get_density_grid(self):
        return self._dg0_to_grid(
            self.density
        )

    def get_support_grid(self):
        support = np.zeros(
            (self.nely, self.nelx),
            dtype=np.uint8
        )

        support[:, 0] = 1

        return support

    def get_load_x_grid(self):
        load_x = np.zeros(
            (self.nely, self.nelx),
            dtype=np.float64
        )

        load_y_position = getattr(
            self,
            "_dataset_load_y",
            None
        )

        if load_y_position is None:
            return load_x

        j_end = int(
            np.ceil(load_y_position)
        )

        j_end = max(
            1,
            min(self.nely, j_end + 1)
        )

        load_x[:j_end, -1] = self.force[0]

        return load_x

    def get_load_y_grid(self):
        load_y = np.zeros(
            (self.nely, self.nelx),
            dtype=np.float64
        )

        load_y_position = getattr(
            self,
            "_dataset_load_y",
            None
        )

        if load_y_position is None:
            return load_y

        j_end = int(
            np.ceil(load_y_position)
        )

        j_end = max(
            1,
            min(self.nely, j_end + 1)
        )

        load_y[:j_end, -1] = self.force[1]

        return load_y

    def get_passive_grid(self):
        return np.zeros(
            (self.nely, self.nelx),
            dtype=np.uint8
        )
