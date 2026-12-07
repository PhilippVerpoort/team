from re import match
from typing import Callable
from warnings import warn

import pandas as pd
from cet_units import Q

from ._netting import net_intermediates


def _parse_factor(var: str) -> tuple[str, str, str | None, str | None] | None:
    """Split a factor name into flow, category, direction, and species."""
    if not var.startswith("Emission Factor|"):
        return None
    m = match(
        r"^Emission Factor\|(?P<flow>[^|]+)\|(?:"
        r"(?P<direct>Direct)\|(?P<species_d>[^|]+)"
        r"|(?P<chain>Supply Chain)(?:\|(?P<species_s>[^|]+))?"
        r"|(?P<eol>End-of-Life)(?:\|(?P<species_e>[^|]+))?"
        r"|(?P<credit>Credit)\|(?P<direction>Input|Output)"
        r"(?:\|(?P<species_c>[^|]+))?"
        r")$",
        var,
    )
    if not m:
        raise Exception(f"Unknown type of emission factor: {var}")
    category = m["direct"] or m["chain"] or m["eol"] or m["credit"]
    species = (
        m["species_d"] or m["species_s"] or m["species_e"] or m["species_c"]
    )
    return m["flow"], category, m["direction"], species


def calc_emissions(
    data: dict[str, float | Q | pd.Series] | pd.DataFrame,
) -> dict[str, float | Q | pd.Series]:
    """Calculate emissions from inputs, outputs, and emission factors.

    Four categories of emission factors are distinguished:

    * `Emission Factor|{flow}|Direct|{species}`: carbon (mass) balance.
      Inputs count positive, outputs negative.
    * `Emission Factor|{flow}|Supply Chain[|{species}]`: counted for inputs
      only. Ignored for outputs, with a warning unless an output credit is
      defined.
    * `Emission Factor|{flow}|End-of-Life[|{species}]`: counted for outputs
      only. Ignored for inputs, with a warning. Added on top of reported
      totals and not subject to capture.
    * `Emission Factor|{flow}|Credit|{Input or Output}[|{species}]`: applied
      to the given direction and added with the sign as written.

    A reported total `GHG Emissions|{species}` takes precedence over the
    balance (and capture) of that species. Without a reported total, captured
    CO2 is taken from `Output|Captured CO2`, or else from `Capture Rate`
    applied to the net CO2 balance.

    Factors of zero produce no entry; they only declare that a flow is known.

    Parameters
    ----------
    data : dict[str, float | Q | pd.Series] | pd.DataFrame
        A dict or dataframe on which to perform the calculation.

    Returns
    -------
    dict[str, float | Q | pd.Series]
        A dict containing the calculations.

    """
    # Collect inputs/outputs and emission factors.
    flows = [
        (m[1], m[2], var)
        for var in data
        if (m := match(r"^(Input|Output)\|(.*)$", var))
    ]
    factors = {parsed: var for var in data if (parsed := _parse_factor(var))}

    # A flow may not have both an aggregated and a species-wise factor.
    for flow, category, direction, species in factors:
        if species is None and any(
            s is not None
            for f, c, d, s in factors
            if (f, c, d) == (flow, category, direction)
        ):
            raise Exception(
                "Both aggregated and species-wise emission factors are given "
                f"for: {flow}|{category}"
            )

    # Species for which a total is reported.
    reported = {
        m[1] for var in data if (m := match(r"^GHG Emissions\|([^|]+)$", var))
    }

    ret = {}

    def add(name, value):
        ret[name] = ret[name] + value if name in ret else value

    def is_zero(factor) -> bool:
        values = getattr(factor, "values", factor)
        magnitude = getattr(values, "quantity", values)
        magnitude = getattr(magnitude, "magnitude", magnitude)
        return bool((pd.Series(magnitude) == 0).all())

    no_direct = {"Input": [], "Output": []}
    ignored_chain = []
    ignored_eol = []
    co2_balance = []
    for io_type, flow, io in flows:
        direct_species = set()
        # Captured CO2 leaving a process is CO2 by definition.
        if (
            io_type == "Output"
            and flow == "Captured CO2"
            and (flow, "Direct", None, "CO2") not in factors
        ):
            direct_species.add("CO2")
            if "CO2" not in reported:
                value = -1 * data[io] * Q("1 t CO2 / t")
                add(f"GHG Emissions|{flow}|Direct|CO2", value)

        for (ef_flow, category, direction, species), var in factors.items():
            if ef_flow != flow:
                continue
            factor = data[var]
            suffix = f"|{species}" if species else ""
            if category == "Direct":
                direct_species.add(species)
                if species in reported or is_zero(factor):
                    continue
                sign = +1 if io_type == "Input" else -1
                value = sign * data[io] * factor
                add(f"GHG Emissions|{flow}|Direct{suffix}", value)
                if species == "CO2" and flow != "Captured CO2":
                    co2_balance.append(value)
            elif category == "Supply Chain":
                if io_type == "Output":
                    ignored_chain.append(flow)
                elif not is_zero(factor):
                    value = data[io] * factor
                    add(f"GHG Emissions|{flow}|Supply Chain{suffix}", value)
            elif category == "End-of-Life":
                if io_type == "Input":
                    ignored_eol.append(flow)
                elif not is_zero(factor):
                    value = data[io] * factor
                    add(f"GHG Emissions|{flow}|End-of-Life{suffix}", value)
            elif direction == io_type and not is_zero(factor):
                value = data[io] * factor
                add(f"GHG Emissions|{flow}|Credit|{direction}{suffix}", value)

        # A reported total makes the direct factors unnecessary.
        if not direct_species and "CO2" not in reported:
            no_direct[io_type].append(io)

    # Capture from a capture rate, if captured CO2 is not given as a flow.
    if (
        "Capture Rate" in data
        and "Output|Captured CO2" not in data
        and "CO2" not in reported
        and co2_balance
    ):
        rate = data["Capture Rate"]
        rate = (
            rate.pint.to("dimensionless")
            if isinstance(rate, pd.Series)
            else rate.to("dimensionless")
        )
        total = co2_balance[0]
        for value in co2_balance[1:]:
            total = total + value
        ret["GHG Emissions|Capture|CO2"] = -1 * rate * total

    # Warnings.
    for io_type, missing in no_direct.items():
        if missing:
            warn(
                "There are no direct emission factors specified for the "
                f"following {io_type.lower()}s: " + ", ".join(missing)
            )
    ignored = [
        flow
        for flow in ignored_chain
        if (flow, "Credit", "Output") not in {k[:3] for k in factors}
    ]
    if ignored:
        warn(
            "Supply-chain emission factors are not applied to outputs: "
            + ", ".join(sorted(set(ignored)))
        )
    if ignored_eol:
        warn(
            "End-of-life emission factors are not applied to inputs: "
            + ", ".join(sorted(set(ignored_eol)))
        )

    return ret


def calc_GHGI(
    data: dict[str, float | Q | pd.Series] | pd.DataFrame,
    name: str | None = None,
    reference: str | None = None,
) -> dict[str, float | Q | pd.Series]:
    """Calculate emissions intensity of a product or service.

    Parameters
    ----------
    data : dict[str, float | Q | pd.Series] | pd.DataFrame
        A dict or dataframe on which to perform the calculation.
    name : str, optional
        Name of the product or service for which the greenhouse-gas intensity
        is calculated. By default, the name is left empty.
    reference : str, optional
        The reference activity variable by which the final emissions intensity
        should be divided. By default, no division is performed.

    Returns
    -------
    dict[str, float | Q | pd.Series]
        A dict containing the calculations.

    """
    # Get reference.
    ref = data.get(reference) if reference else 1.0

    # Raise exception if reference is zero or cannot be found in the data.
    if reference and ref is None:
        raise Exception("Reference is not provided in data: " + reference)

    # Define return dict.
    ret = {}

    # Find entries containing GHG Emissions.
    for emi in data:
        m = match(r"^GHG Emissions\|(.*)", emi)
        if m:
            ret[m.group(1)] = data[emi]

    # Add name to prefix.
    prefix = "GHGI|"
    if name is not None:
        prefix += str(name) + "|"

    # Divide by reference before returning.
    return {(prefix + key): value / ref for key, value in ret.items()}


def calc_GHGI_pc(
    data: dict[str, float | Q | pd.Series] | pd.DataFrame,
    name: str | None = None,
    reference: str | None = None,
    pat: Callable | None = None,
    process_chain=None,
    show_intermediates: bool = False,
    **kwargs,
):
    """Calculate emissions intensity of a product/service for a process chain.

    Parameters
    ----------
    data : dict[str, float | Q | pd.Series] | pd.DataFrame
        A dict or dataframe on which to perform the calculation.
    name : str, optional
        Name of the product or service for which the greenhouse-gas intensity
        is calculated. By default, the name is left empty.
    reference : str, optional
        The reference activity variable by which the final emissions intensity
        should be divided. By default, no division is performed.
    pat : Callable, optional
        Pattern for finding the respective process parameters in the data.
        By default, the pattern `Tech|{process}` will be assumed.
    process_chain : ProcessChain, optional
        The process chain, from which intermediate flows are known. Without
        it, no terms are removed.
    show_intermediates : bool, optional
        Whether to keep the terms of intermediate flows that cancel between
        processes (direct emissions). By default False. Only relevant with
        `process_chain`.
    **kwargs
        Keyword arguments for `calc_GHGI`.

    Returns
    -------
    dict[str, float | Q | pd.Series]
        A dict containing the calculations.

    """
    # Get functional unit.
    if reference is not None:
        if name is not None:
            fu = data.get(f"Functional Unit|{name}|{reference}")
        else:
            fu = data.get(f"Functional Unit|{reference}")
        if fu is None:
            raise Exception(
                "Functional unit could not be found in data: " + str(reference)
            )
    else:
        fu = None

    # Set variable name prefix.
    prefix_scale = "Scaling|"
    if name is not None:
        prefix_scale += str(name) + "|"

    # Get list of processes with scaling.
    processes = [
        c.removeprefix(prefix_scale)
        for c in data
        if c.startswith(prefix_scale)
    ]

    # Raise exception if no scalings are found.
    if not processes:
        raise Exception("Scaling factors for processes could not be found.")

    # Set default pattern if not provide.
    if pat is None:
        pat = "Tech|{proc}|".format

    # Loop over processes and determine LCOX. Rescale according to computed
    # scalings. Divide by functional unit if specified. Then return.
    results = {}
    for proc in processes:
        prefix_tech = pat(proc=proc)
        ret_proc = calc_GHGI(
            data.rename(columns=lambda c: c.removeprefix(prefix_tech)),
            **kwargs,
        )
        factor = data[prefix_scale + proc]
        if fu is not None:
            factor = factor / fu
        results[proc] = {
            var_name.removeprefix("GHGI|"): var_value * factor
            for var_name, var_value in ret_proc.items()
        }

    if process_chain is not None:
        # Terms that count only where a flow enters or leaves the chain.
        net_intermediates(
            results,
            data,
            process_chain,
            pat,
            prefix_scale,
            one_sided_in=("{flow}|Supply Chain", "{flow}|Credit|Input"),
            one_sided_out=("{flow}|End-of-Life", "{flow}|Credit|Output"),
            paired=()
            if show_intermediates
            else (("{flow}|Direct", "{flow}|Direct"),),
        )

    ret = {}
    for proc, terms in results.items():
        if name is not None:
            prefix_new = f"GHGI|{name}|{proc}|"
        else:
            prefix_new = f"GHGI|{proc}|"
        ret |= {(prefix_new + c): value for c, value in terms.items()}
    return ret
