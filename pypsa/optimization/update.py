# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Fast in-memory rolling-horizon updates via linopy's persistent solver API."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from linopy import solvers as linopy_solvers
from linopy.constants import short_GREATER_EQUAL, short_LESS_EQUAL

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypsa import Network

logger = logging.getLogger(__name__)


@dataclass
class _RhsDiff:
    """Lightweight stand-in for `linopy.solvers.ModelDiff` for RHS-only updates."""

    con_rhs_indices: np.ndarray
    con_rhs_values: np.ndarray
    con_rhs_signs: np.ndarray

    def con_rhs_as_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) row-bounds form of the RHS updates."""
        lower = np.where(self.con_rhs_signs == short_LESS_EQUAL, -np.inf, self.con_rhs_values)
        upper = np.where(
            self.con_rhs_signs == short_GREATER_EQUAL, np.inf, self.con_rhs_values
        )
        return lower, upper


@dataclass
class _CachedSolverTemplate:
    """Pre-compiled persistent linopy Solver and flat index metadata for one horizon length."""

    solver: linopy_solvers.Solver
    vidx: Any
    cidx: Any
    n_snaps: int
    var_labels: dict[str, tuple[np.ndarray, list[str]]]
    con_labels: dict[str, tuple[np.ndarray, list[str]]]
    # Bus nodal balance
    bus_names: list[str] = field(default_factory=list)
    nodal_rows: np.ndarray | None = None
    load_bus_idx: np.ndarray | None = None
    load_signs: np.ndarray | None = None
    load_names: list[str] = field(default_factory=list)
    # Objective terms: (var_name, comp_name, mc_attr, cols, asset_names, static_mc)
    obj_terms: list[tuple[str, str, str, np.ndarray, list[str], np.ndarray]] = field(
        default_factory=list
    )
    # Fixed operational bounds: (con_name, comp_name, pu_attr, nom_attr, rows, names, nom_vals, is_upper)
    fix_bounds: list[
        tuple[str, str, str, str, np.ndarray, list[str], np.ndarray, bool]
    ] = field(default_factory=list)
    # Storage energy balance (Store / StorageUnit)
    storage_eb: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Extendable operational bounds: (con_name, comp_name, pu_attr, rows, nom_cols, names)
    ext_bounds: list[tuple[str, str, str, np.ndarray, np.ndarray, list[str]]] = field(
        default_factory=list
    )
    # Window-state tracked energy limits: (con_name, comp_name, attr, rows, names)
    e_sum_limits: list[tuple[str, str, str, np.ndarray, list[str]]] = field(
        default_factory=list
    )
    # Store cycles_max: (rows, names)
    store_cycles: tuple[np.ndarray, list[str]] | None = None
    # Spillage upper bounds: (comp_name, cols, names)
    spill_bounds: list[tuple[str, np.ndarray, list[str]]] = field(default_factory=list)
    # Flow-based GlobalConstraint-ram: (rows, names)
    flow_based_ram: tuple[np.ndarray, list[str]] | None = None


def _build_label_to_idx(labels_arr: np.ndarray) -> np.ndarray:
    """Build dense array mapping linopy label -> 0-based solver index."""
    if len(labels_arr) == 0:
        return np.empty(0, dtype=np.int64)
    max_lbl = int(np.max(labels_arr))
    mapping = np.full(max_lbl + 1, -1, dtype=np.int64)
    mapping[labels_arr.astype(np.int64)] = np.arange(len(labels_arr), dtype=np.int64)
    return mapping


def _can_use_persistent_solver(n: Network, kwargs: dict[str, Any]) -> bool:
    """Return True if linopy's persistent solver update API can be used for this run."""
    from pypsa._options import options

    solver_name = kwargs.get("solver_name") or options.params.optimize.solver_name
    try:
        solver_enum = linopy_solvers.SolverName(solver_name)
    except ValueError:
        return False
    solver_cls = getattr(linopy_solvers, solver_enum.name, None)
    if solver_cls is None or not solver_cls.supports_persistent_update:
        return False
    if kwargs.get("extra_functionality") is not None:
        return False
    if kwargs.get("multi_investment_periods", False) or getattr(n, "_multi_invest", False):
        return False
    if kwargs.get("linearized_unit_commitment", False):
        return False
    if kwargs.get("transmission_losses", False):
        return False
    if n.has_scenarios:
        return False
    return True


def _build_cached_template(
    n: Network, sns: Sequence, **kwargs: Any
) -> _CachedSolverTemplate:
    """Build the persistent linopy Solver once for `sns` and cache index metadata."""
    from pypsa._options import options

    solver_name = kwargs.get("solver_name") or options.params.optimize.solver_name
    solver_options = dict(
        kwargs.get("solver_options") or options.params.optimize.solver_options
    )
    log_to_console = kwargs.get("log_to_console", options.params.optimize.log_to_console)
    if log_to_console is not None:
        solver_options["log_to_console"] = log_to_console

    m = n.model
    m.constraints.sanitize_zeros()
    m.constraints.sanitize_infinities()

    solver = linopy_solvers.Solver.from_name(
        solver_name,
        model=m,
        io_api="direct",
        options=solver_options,
        track_updates=True,
    )
    vidx = m.variables.label_index
    cidx = m.constraints.label_index
    vmap = _build_label_to_idx(vidx.vlabels)
    cmap = _build_label_to_idx(cidx.clabels)

    var_labels: dict[str, tuple[np.ndarray, list[str]]] = {}
    for vname in m.variables:
        v = m.variables[vname]
        lbls = v.labels.values
        mapped = np.where(lbls >= 0, vmap[np.maximum(lbls, 0)], -1)
        vdims = v.labels.dims
        asset_coord = (
            [str(x) for x in v.labels.coords[vdims[-1]].values]
            if len(vdims) >= 1
            else []
        )
        var_labels[vname] = (mapped, asset_coord)

    con_labels: dict[str, tuple[np.ndarray, list[str]]] = {}
    for cname in m.constraints:
        c = m.constraints[cname]
        lbls = c.labels.values
        mapped = np.where(lbls >= 0, cmap[np.maximum(lbls, 0)], -1)
        cdims = c.labels.dims
        asset_coord = (
            [str(x) for x in c.labels.coords[cdims[-1]].values]
            if len(cdims) >= 1
            else []
        )
        con_labels[cname] = (mapped, asset_coord)

    tpl = _CachedSolverTemplate(
        solver=solver,
        vidx=vidx,
        cidx=cidx,
        n_snaps=len(sns),
        var_labels=var_labels,
        con_labels=con_labels,
    )

    # 1. Bus nodal balance metadata
    if "Bus-nodal_balance" in con_labels:
        rows, bus_names = con_labels["Bus-nodal_balance"]
        tpl.nodal_rows = rows
        tpl.bus_names = bus_names
        bus_to_idx = {b: i for i, b in enumerate(bus_names)}
        if not n.c.loads.static.empty:
            loads_static = n.c.loads.static
            tpl.load_names = [str(x) for x in loads_static.index]
            tpl.load_bus_idx = np.array(
                [bus_to_idx[str(loads_static.at[ln, "bus"])] for ln in loads_static.index],
                dtype=np.int64,
            )
            tpl.load_signs = loads_static["sign"].to_numpy(dtype=np.float64)

    # 2. Objective linear cost terms
    for vname, comp_name, mc_attr in (
        ("Generator-p", "Generator", "marginal_cost"),
        ("StorageUnit-p_dispatch", "StorageUnit", "marginal_cost"),
        ("StorageUnit-p_store", "StorageUnit", "marginal_cost_storage"),
        ("Link-p", "Link", "marginal_cost"),
        ("Store-p", "Store", "marginal_cost"),
        ("Store-p_dispatch", "Store", "marginal_cost_dispatch"),
        ("Store-p_store", "Store", "marginal_cost_store"),
    ):
        if vname not in var_labels:
            continue
        cols, names = var_labels[vname]
        static_df = n.c[comp_name].static
        if mc_attr in static_df.columns:
            static_mc = static_df.loc[names, mc_attr].to_numpy(dtype=np.float64)
        else:
            static_mc = np.zeros(len(names), dtype=np.float64)
        tpl.obj_terms.append((vname, comp_name, mc_attr, cols, names, static_mc))

    # 3. Fixed operational bounds (RHS-only updates)
    for con_name, comp_name, pu_attr, nom_attr, is_upper in (
        ("Generator-fix-p-upper", "Generator", "p_max_pu", "p_nom", True),
        ("Generator-fix-p-lower", "Generator", "p_min_pu", "p_nom", False),
        ("Line-fix-s-upper", "Line", "s_max_pu", "s_nom", True),
        ("Line-fix-s-lower", "Line", "s_max_pu", "s_nom", False),
        ("Link-fix-p-upper", "Link", "p_max_pu", "p_nom", True),
        ("Link-fix-p-lower", "Link", "p_min_pu", "p_nom", False),
        ("Store-fix-e-upper", "Store", "e_max_pu", "e_nom", True),
        ("Store-fix-e-lower", "Store", "e_min_pu", "e_nom", False),
    ):
        if con_name not in con_labels:
            continue
        rows, names = con_labels[con_name]
        nom_vals = n.c[comp_name].static.loc[names, nom_attr].to_numpy(dtype=np.float64)
        if comp_name == "Line" and not is_upper:
            nom_vals = -nom_vals
        tpl.fix_bounds.append(
            (con_name, comp_name, pu_attr, nom_attr, rows, names, nom_vals, is_upper)
        )

    # 4. StorageUnit & Store energy balance metadata
    for comp_name, level_var, init_attr, cyclic_attr in (
        ("StorageUnit", "StorageUnit-state_of_charge", "state_of_charge_initial", "cyclic_state_of_charge"),
        ("Store", "Store-e", "e_initial", "e_cyclic"),
    ):
        eb_name = f"{comp_name}-energy_balance"
        if eb_name not in con_labels or level_var not in var_labels:
            continue
        eb_rows, names = con_labels[eb_name]
        level_cols, _ = var_labels[level_var]
        static_df = n.c[comp_name].static
        # PyPSA energy_balance always has (-1, level) on LHS
        signs = np.full(len(names), -1.0, dtype=np.float64)
        tpl.storage_eb[comp_name] = {
            "eb_rows": eb_rows,
            "names": names,
            "level_cols": level_cols,
            "signs": signs,
            "init_attr": init_attr,
            "cyclic": static_df.loc[names, cyclic_attr].to_numpy(dtype=bool),
        }

    # 5. Extendable operational bounds (LHS coeff on nominal variable)
    for con_name, comp_name, pu_attr, nom_var in (
        ("Generator-ext-p-upper", "Generator", "p_max_pu", "Generator-p_nom"),
        ("Generator-ext-p-lower", "Generator", "p_min_pu", "Generator-p_nom"),
        ("Line-ext-s-upper", "Line", "s_max_pu", "Line-s_nom"),
        ("Link-ext-p-upper", "Link", "p_max_pu", "Link-p_nom"),
        ("Link-ext-p-lower", "Link", "p_min_pu", "Link-p_nom"),
        ("Store-ext-e-upper", "Store", "e_max_pu", "Store-e_nom"),
        ("Store-ext-e-lower", "Store", "e_min_pu", "Store-e_nom"),
    ):
        if con_name not in con_labels or nom_var not in var_labels:
            continue
        rows, names = con_labels[con_name]
        nom_cols_all, nom_names = var_labels[nom_var]
        nom_map = {nm: int(c) for nm, c in zip(nom_names, nom_cols_all)}
        nom_cols = np.array([nom_map[nm] for nm in names], dtype=np.int64)
        tpl.ext_bounds.append((con_name, comp_name, pu_attr, rows, nom_cols, names))

    # 6. Tracked e_sum_min / e_sum_max (window state RHS)
    for comp_name in ("Generator", "Link", "Process", "Store"):
        for attr in ("e_sum_min", "e_sum_max"):
            con_name = f"{comp_name}-{attr}"
            if con_name in con_labels:
                rows, names = con_labels[con_name]
                tpl.e_sum_limits.append((con_name, comp_name, attr, rows, names))

    # 7. Store cycles_max (window state RHS)
    if "Store-cycles_max" in con_labels:
        rows, names = con_labels["Store-cycles_max"]
        tpl.store_cycles = (rows, names)

    # 8. Spillage variable upper bounds (inflow)
    for comp_name in ("StorageUnit", "Store"):
        vname = f"{comp_name}-spill"
        if vname in var_labels:
            cols, names = var_labels[vname]
            tpl.spill_bounds.append((comp_name, cols, names))

    # 9. Flow-based GlobalConstraint-ram RHS
    if "GlobalConstraint-ram" in con_labels:
        rows, names = con_labels["GlobalConstraint-ram"]
        tpl.flow_based_ram = (rows, names)

    return tpl


def _update_cached_template(
    tpl: _CachedSolverTemplate, n: Network, sns: Sequence
) -> None:
    """Update persistent solver costs, bounds, RHS, and LHS coeffs in place for `sns`."""
    solver = tpl.solver
    T = tpl.n_snaps

    w_obj = n.snapshot_weightings["objective"].loc[sns].to_numpy(dtype=np.float64)
    w_sto = n.snapshot_weightings["stores"].loc[sns].to_numpy(dtype=np.float64)

    ctx = solver._apply_begin(tpl.vidx, tpl.cidx)
    try:
        # 1. Objective costs
        obj_cols: list[np.ndarray] = []
        obj_vals: list[np.ndarray] = []
        for _vname, comp_name, mc_attr, cols, names, static_mc in tpl.obj_terms:
            dyn = n.c[comp_name].dynamic
            dyn_mc = dyn.get(mc_attr)
            if dyn_mc is not None and not dyn_mc.empty:
                mc_mat = np.broadcast_to(static_mc[None, :], (T, len(names))).copy()
                sliced = dyn_mc.loc[sns]
                for j, nm in enumerate(names):
                    if nm in sliced.columns:
                        mc_mat[:, j] = sliced[nm].to_numpy(dtype=np.float64)
            else:
                mc_mat = static_mc[None, :]
            new_costs = w_obj[:, None] * mc_mat
            valid = cols >= 0
            if np.any(valid):
                obj_cols.append(cols[valid].astype(np.int32))
                obj_vals.append(new_costs[valid].astype(np.float64))
        if obj_cols:
            solver._apply_obj_linear(
                ctx, np.concatenate(obj_cols), np.concatenate(obj_vals)
            )

        # Accumulate RHS updates for a single _apply_con_rhs call
        rhs_rows: list[np.ndarray] = []
        rhs_vals: list[np.ndarray] = []
        rhs_signs: list[np.ndarray] = []

        # 2. Bus-nodal_balance RHS (equality)
        if tpl.nodal_rows is not None and tpl.load_bus_idx is not None:
            rhs = np.zeros((T, len(tpl.bus_names)), dtype=np.float64)
            p_set_static = n.c.loads.static["p_set"].to_numpy(dtype=np.float64)
            p_set_dyn = n.c.loads.dynamic.p_set
            sliced_loads = p_set_dyn.loc[sns] if not p_set_dyn.empty else None
            for l_idx, lname in enumerate(tpl.load_names):
                b_idx = tpl.load_bus_idx[l_idx]
                sign = tpl.load_signs[l_idx]
                if sliced_loads is not None and lname in sliced_loads.columns:
                    vals = sliced_loads[lname].to_numpy(dtype=np.float64)
                else:
                    vals = p_set_static[l_idx]
                rhs[:, b_idx] += (-sign) * vals
            flat_rows = tpl.nodal_rows.ravel().astype(np.int32)
            valid = flat_rows >= 0
            if np.any(valid):
                rhs_rows.append(flat_rows[valid])
                rhs_vals.append(rhs.ravel()[valid])
                rhs_signs.append(np.full(int(np.sum(valid)), "=", dtype="U2"))

        # 3. Fixed operational bounds
        for _con_name, comp_name, pu_attr, _nom_attr, rows, names, nom_vals, is_upper in tpl.fix_bounds:
            static_pu = n.c[comp_name].static.loc[names, pu_attr].to_numpy(dtype=np.float64)
            pu_mat = np.broadcast_to(static_pu[None, :], (T, len(names))).copy()
            pu_dyn = n.c[comp_name].dynamic.get(pu_attr)
            if pu_dyn is not None and not pu_dyn.empty:
                sliced_pu = pu_dyn.loc[sns]
                for j, nm in enumerate(names):
                    if nm in sliced_pu.columns:
                        pu_mat[:, j] = sliced_pu[nm].to_numpy(dtype=np.float64)
            bound = (pu_mat * nom_vals[None, :]).ravel()
            flat_rows = rows.ravel().astype(np.int32)
            valid = flat_rows >= 0
            if np.any(valid):
                sign_code = short_LESS_EQUAL if is_upper else short_GREATER_EQUAL
                rhs_rows.append(flat_rows[valid])
                rhs_vals.append(bound[valid])
                rhs_signs.append(np.full(int(np.sum(valid)), sign_code, dtype="U2"))

        # 4. StorageUnit / Store energy balance RHS (equality)
        for comp_name, info in tpl.storage_eb.items():
            eb_rows = info["eb_rows"]
            names = info["names"]
            signs = info["signs"]
            init_attr = info["init_attr"]
            cyclic = info["cyclic"]
            static_df = n.c[comp_name].static
            init_vals = static_df.loc[names, init_attr].to_numpy(dtype=np.float64)
            inflow_static = (
                static_df.loc[names, "inflow"].to_numpy(dtype=np.float64)
                if "inflow" in static_df.columns
                else np.zeros(len(names), dtype=np.float64)
            )
            inflow_dyn = n.c[comp_name].dynamic.get("inflow")
            sliced_inflow = (
                inflow_dyn.loc[sns] if inflow_dyn is not None and not inflow_dyn.empty else None
            )
            eb_rhs = np.zeros((T, len(names)), dtype=np.float64)
            for s, nm in enumerate(names):
                if sliced_inflow is not None and nm in sliced_inflow.columns:
                    inf_vals = sliced_inflow[nm].to_numpy(dtype=np.float64)
                else:
                    inf_vals = np.full(T, inflow_static[s], dtype=np.float64)
                eb_rhs[:, s] = w_sto * inf_vals
                if not cyclic[s]:
                    eb_rhs[0, s] += init_vals[s]
                eb_rhs[:, s] *= signs[s]
            flat_rows = eb_rows.ravel().astype(np.int32)
            valid = flat_rows >= 0
            if np.any(valid):
                rhs_rows.append(flat_rows[valid])
                rhs_vals.append(eb_rhs.ravel()[valid])
                rhs_signs.append(np.full(int(np.sum(valid)), "=", dtype="U2"))

        # 5. Window-state e_sum_min / e_sum_max RHS
        for _con_name, comp_name, attr, rows, names in tpl.e_sum_limits:
            vals = n.c[comp_name].static.loc[names, attr].to_numpy(dtype=np.float64)
            valid = rows >= 0
            if np.any(valid):
                sign_code = short_GREATER_EQUAL if attr == "e_sum_min" else short_LESS_EQUAL
                rhs_rows.append(rows[valid].astype(np.int32))
                rhs_vals.append(vals[valid].astype(np.float64))
                rhs_signs.append(np.full(int(np.sum(valid)), sign_code, dtype="U2"))

        # 6. Window-state Store cycles_max RHS
        if tpl.store_cycles is not None:
            rows, names = tpl.store_cycles
            stores_static = n.c.stores.static
            cmax = stores_static.loc[names, "cycles_max"].to_numpy(dtype=np.float64)
            enom = stores_static.loc[names, "e_nom"].to_numpy(dtype=np.float64)
            rhs = np.where(np.isfinite(cmax), cmax * enom, np.inf)
            valid = rows >= 0
            if np.any(valid):
                rhs_rows.append(rows[valid].astype(np.int32))
                rhs_vals.append(rhs[valid].astype(np.float64))
                rhs_signs.append(np.full(int(np.sum(valid)), short_LESS_EQUAL, dtype="U2"))

        # 7. Flow-based GlobalConstraint-ram RHS
        if tpl.flow_based_ram is not None:
            rows, names = tpl.flow_based_ram
            ram_dyn = n.c.global_constraints.dynamic.get("ram")
            if ram_dyn is not None and not ram_dyn.empty:
                rhs = ram_dyn.loc[sns, names].fillna(0.0).to_numpy(dtype=np.float64)
                valid = rows >= 0
                if np.any(valid):
                    rhs_rows.append(rows[valid].astype(np.int32))
                    rhs_vals.append(rhs[valid].astype(np.float64))
                    rhs_signs.append(np.full(int(np.sum(valid)), short_LESS_EQUAL, dtype="U2"))

        if rhs_rows:
            diff = _RhsDiff(
                con_rhs_indices=np.concatenate(rhs_rows),
                con_rhs_values=np.concatenate(rhs_vals),
                con_rhs_signs=np.concatenate(rhs_signs),
            )
            solver._apply_con_rhs(ctx, diff)

        # 8. Extendable operational bounds (LHS coeff on nominal variable)
        coef_r: list[int] = []
        coef_c: list[int] = []
        coef_v: list[float] = []
        for _con_name, comp_name, pu_attr, rows, nom_cols, names in tpl.ext_bounds:
            static_pu = n.c[comp_name].static.loc[names, pu_attr].to_numpy(dtype=np.float64)
            pu_dyn = n.c[comp_name].dynamic.get(pu_attr)
            sliced_pu = pu_dyn.loc[sns] if pu_dyn is not None and not pu_dyn.empty else None
            for j, nm in enumerate(names):
                col = int(nom_cols[j])
                if sliced_pu is not None and nm in sliced_pu.columns:
                    pu = sliced_pu[nm].to_numpy(dtype=np.float64)
                else:
                    pu = np.full(T, static_pu[j], dtype=np.float64)
                for t in range(T):
                    r = int(rows[t, j])
                    if r >= 0:
                        coef_r.append(r)
                        coef_c.append(col)
                        coef_v.append(-float(pu[t]))
        if coef_r:
            solver._apply_con_coefs(
                ctx,
                np.asarray(coef_r, dtype=np.int32),
                np.asarray(coef_c, dtype=np.int32),
                np.asarray(coef_v, dtype=np.float64),
            )

        # 9. Spillage variable upper bounds (inflow)
        for comp_name, cols, names in tpl.spill_bounds:
            static_inf = n.c[comp_name].static.loc[names, "inflow"].to_numpy(dtype=np.float64)
            inf_mat = np.broadcast_to(static_inf[None, :], (T, len(names))).copy()
            inf_dyn = n.c[comp_name].dynamic.get("inflow")
            if inf_dyn is not None and not inf_dyn.empty:
                sliced_inf = inf_dyn.loc[sns]
                for j, nm in enumerate(names):
                    if nm in sliced_inf.columns:
                        inf_mat[:, j] = sliced_inf[nm].to_numpy(dtype=np.float64)
            ub = np.clip(inf_mat, 0.0, None)
            valid = cols >= 0
            if np.any(valid):
                f_cols = cols[valid].astype(np.int32)
                solver._apply_var_bounds(
                    ctx,
                    f_cols,
                    np.zeros(len(f_cols), dtype=np.float64),
                    ub[valid].astype(np.float64),
                )
    finally:
        solver._apply_end(ctx)


def _solve_cached_solver(
    tpl: _CachedSolverTemplate, n: Network, sns: Sequence
) -> tuple[str, str]:
    """Run the persistent linopy Solver and write window results directly to `n`."""
    result = tpl.solver.solve(assign=False)
    status = result.status
    if not status.is_ok:
        return status.status.value, status.termination_condition.value

    sol = result.solution
    col_val = np.asarray(sol.primal, dtype=np.float64)
    row_dual = np.asarray(sol.dual, dtype=np.float64)
    n._objective = float(sol.objective)

    def _write_2d(vname: str, comp_name: str, attr: str, sign: float = 1.0) -> None:
        if vname not in tpl.var_labels:
            return
        cols, names = tpl.var_labels[vname]
        vals = np.where(cols >= 0, col_val[np.maximum(cols, 0)], np.nan) * sign
        target = n.c[comp_name].dynamic[attr]
        if target.empty:
            n.c[comp_name].dynamic[attr] = pd.DataFrame(
                np.nan, index=n.snapshots, columns=names
            )
            target = n.c[comp_name].dynamic[attr]
        target.loc[sns, names] = vals

    _write_2d("Generator-p", "Generator", "p")
    _write_2d("Line-s", "Line", "p0", 1.0)
    _write_2d("Line-s", "Line", "p1", -1.0)
    _write_2d("Link-p", "Link", "p")
    _write_2d("Link-p", "Link", "p0")
    _write_2d("StorageUnit-p_dispatch", "StorageUnit", "p_dispatch")
    _write_2d("StorageUnit-p_store", "StorageUnit", "p_store")
    _write_2d("StorageUnit-state_of_charge", "StorageUnit", "state_of_charge")
    _write_2d("StorageUnit-spill", "StorageUnit", "spill")
    _write_2d("Store-p", "Store", "p")
    _write_2d("Store-p_store", "Store", "p_store")
    _write_2d("Store-e", "Store", "e")

    if "StorageUnit-p_dispatch" in tpl.var_labels and "StorageUnit-p_store" in tpl.var_labels:
        su_dyn = n.c.storage_units.dynamic
        su_dyn["p"].loc[sns] = (
            su_dyn["p_dispatch"].loc[sns] - su_dyn["p_store"].loc[sns]
        )

    if tpl.nodal_rows is not None:
        duals = np.where(
            tpl.nodal_rows >= 0, row_dual[np.maximum(tpl.nodal_rows, 0)], np.nan
        )
        w_obj = n.snapshot_weightings["objective"].loc[sns].to_numpy(dtype=np.float64)[:, None]
        mp = np.divide(duals, w_obj, out=np.zeros_like(duals), where=w_obj != 0)
        mp_target = n.c.buses.dynamic["marginal_price"]
        if mp_target.empty:
            n.c.buses.dynamic["marginal_price"] = pd.DataFrame(
                np.nan, index=n.snapshots, columns=tpl.bus_names
            )
            mp_target = n.c.buses.dynamic["marginal_price"]
        mp_target.loc[sns, tpl.bus_names] = mp

    return "ok", "optimal"
