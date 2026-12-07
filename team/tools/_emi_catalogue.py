"""Catalogue of direct CO2 emission factors of carriers with known carbon."""

import pandas as pd
from cet_units import Q, ureg

# Molar-mass ratio of CO2 to carbon.
CO2_PER_C: float = 44.009 / 12.011

# Flow name -> either a constant (t CO2 per unit of flow) or a flow ID of
# `cet_units`, from whose carbon content the factor is derived. Extend by
# adding entries here or by passing `extra` to `direct_emission_factors`.
CATALOGUE: dict[str, float | str] = {
    "Electricity": 0.0,
    "Heat": 0.0,
    "Hydrogen": "H2",
    "Ammonia": "NH3",
    "Methanol": "MeOH",
    "Captured CO2": "CO2",
}

# Units of the factors that are given as constants.
CONSTANT_UNITS: dict[str, str] = {
    "Electricity": "MWh",
    "Heat": "GJ",
    "Methanol": "t_MeOH",
}


def _from_cet_units(flow_id: str) -> float:
    """CO2 released per mass of flow (t/t) from its carbon content."""
    ureg.define_flows([flow_id])
    try:
        carbon = Q(f"1 t_{flow_id}").to(f"t_{flow_id}_C").m
    except Exception as exc:
        # Flows without a carbon unit contain no carbon.
        if f"t_{flow_id}_C" not in str(exc):
            raise
        return 0.0
    # Pure CO2 is exact by definition (`cet_units` rounds its ratios).
    return 1.0 if flow_id == "CO2" else carbon * CO2_PER_C


def direct_emission_factors(
    *flows: str,
    extra: dict[str, float | str] | None = None,
) -> pd.DataFrame:
    """Direct CO2 emission factors of flows listed in the catalogue.

    Parameters
    ----------
    *flows : str
        Names of the flows, as used in `Input|{flow}` and `Output|{flow}`.
        Only the flows asked for are returned, because the factor of a
        carbon-containing flow changes the carbon balance of every process
        that takes it in or puts it out.
    extra : dict[str, float | str], optional
        Entries that extend or override the catalogue.

    Returns
    -------
    pd.DataFrame
        Columns `variable`, `value`, `unit`, to pass as (part of) `using`.

    """
    catalogue = CATALOGUE | (extra or {})
    records = []
    for flow in flows:
        if flow not in catalogue:
            raise Exception(f"No catalogue entry for flow: {flow}")
        entry = catalogue[flow]
        if isinstance(entry, str):
            value = _from_cet_units(entry)
            # Methanol and ammonia have their own mass units.
            per = f"t_{entry}" if entry in ("MeOH", "NH3") else "t"
        else:
            value = float(entry)
            per = CONSTANT_UNITS.get(flow, "t")
        records.append(
            {
                "variable": f"Emission Factor|{flow}|Direct|CO2",
                "value": value,
                "unit": f"t CO2 / {per}",
            }
        )
    return pd.DataFrame.from_records(records)
