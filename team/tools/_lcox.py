from re import match, sub
from typing import Callable, Optional
from warnings import warn

import pandas as pd
from cet_units import Q, ureg

from ._netting import net_intermediates


@ureg.wraps(ureg.dimensionless / ureg.year, (ureg.dimensionless, ureg.year))
def annuity_factor(ir: Q, bl: Q) -> Q:
    """Calculate annuity factor from interest rate and book lifetime.

    Also sometimes referred to as the capital recovery factor (CRF).

    Parameters
    ----------
    ir : Q
        Interest rate. Should be a float or dimensionless pint quantity object.
    bl : Q
        Book lifetime. Should be a pint quantity object of dimension `[time]`.

    Returns
    -------
    Q
        The annuity factor per year computed from interest rate and book
        lifetime. The return is a pint quantity object of dimension `1/[time]`.
        When multiplied with the CAPEX, it gives the annualised capital cost.

    """
    return (ir * (1 + ir) ** bl / ((1 + ir) ** bl - 1)) / Q("1 a")


def calc_LCOX(
    data: dict[str, float | Q | pd.Series] | pd.DataFrame,
    name: str | None = None,
    reference: str | None = None,
    interest_rate: Optional[float | Q] = None,
    book_lifetime: Optional[Q] = None,
) -> dict[str, float | Q | pd.Series]:
    """Calculate levelised costs of a product or service.

    Parameters
    ----------
    data : dict[str, float | Q | pd.Series] | pd.DataFrame
        A dict or dataframe on which to perform the calculation.
    name : str, optional
        Name of the product or service for which the levelised cost is
        calculated. By default, the name is left empty.
    reference : str, optional
        The reference activity variable by which the final levelised cost
        should be divided. By default, no division is performed.
    interest_rate : float | Q, optional
        The interest rate to assume in the cost calculation. If none is
        provided, `data` is searched for `Interest Rate`. If this cannot be
        found either, the capital costs cannot be computed.
    book_lifetime : float | Q, optional
        The book lifetime to assume in the cost calculation. If none is
        provided, `data` is searched for `Book Lifetime` or `Lifetime`. If
        this cannot be found either, the capital costs cannot be computed.

    Returns
    -------
    dict[str, float | Q | pd.Series]
        A dict containing the calculations.

    """
    # Get all relevant variables.
    ref = data.get(reference) if reference else 1.0
    interest_rate = interest_rate or data.get("Interest Rate")
    book_lifetime = (
        book_lifetime or data.get("Book Lifetime") or data.get("Lifetime")
    )
    capex = data.get("CAPEX")
    fopex = data.get("OPEX Fixed")
    vopex = data.get("OPEX Variable")
    ocf = data.get("OCF", 1.0)
    ghg_price = data.get("GHG Price")

    # Raise exception if reference is set, but data is undefined or zero.
    if reference is not None and ref is None:
        raise Exception("Reference is not provided in data: " + reference)

    # Define return dict.
    ret = {}

    # Process CAPEX and Fixed OPEX if provided.
    if capex is not None or fopex is not None:
        # Get reference capacity.
        cap_ref = cap_ref_io = None
        name_cap_ref = None
        for c in data:
            if match(r"^(Input|Output) Capacity\|.*$", c):
                name_cap_ref = c
                cap_ref = data[c]
                name_cap_ref_io = sub(
                    r"(Input|Output) Capacity",
                    r"\1",
                    name_cap_ref,
                )
                cap_ref_io = data.get(name_cap_ref_io)
                if cap_ref_io is not None:
                    continue
        if cap_ref is None:
            warn(
                "Could not find a reference capacity for CAPEX and/or Fixed "
                "OPEX."
            )
        elif cap_ref_io is None:
            warn(
                "Found reference capacity for CAPEX and/or Fixed "
                "OPEX, but no corresponding reference Input/Output: "
                + name_cap_ref
            )

        # Calculate Capital Cost and Fixed OM Cost.
        if cap_ref is not None and cap_ref_io is not None:
            if capex is not None:
                if interest_rate is not None and book_lifetime is not None:
                    if isinstance(interest_rate, float | int | str):
                        interest_rate = Q(interest_rate)
                    if isinstance(book_lifetime, str):
                        book_lifetime = Q(book_lifetime)
                    elif isinstance(book_lifetime, float | int):
                        book_lifetime = book_lifetime * Q("year")
                    anf = annuity_factor(interest_rate, book_lifetime)
                    ret["Capital"] = anf * capex / ocf / cap_ref * cap_ref_io
                else:
                    warn(
                        "Could not calculate capital cost due to missing "
                        "interest rate and/or book lifetime."
                    )

            if fopex is not None:
                ret["OM Fixed"] = fopex / ocf / cap_ref * cap_ref_io

    # Add variable OPEX.
    if vopex is not None:
        ret["OM Variable"] = vopex

    # Calculate Input Costs and Output Revenues.
    unused = []
    for io in data:
        # Loop only over Inputs/Outputs.
        if not match(r"^(Input|Output)\|.*", io):
            continue
        # Split variable into type (Input/Output) and flow (Elec, H2, CH4 etc).
        io_type, io_flow = io.split("|", 2)
        # Get corresponding price for flow. If not found, report as unused.
        io_price = data.get("Price|" + io_flow)
        if io_price is None:
            if io != reference:
                unused.append(io)
            continue
        # Inputs are counted as costs, outputs are counted as revenues.
        io_sign = +1 if io_type == "Input" else -1
        io_word = "Cost" if io_type == "Input" else "Revenue"
        # Combine type, word, and flow into new name.
        io_name = f"{io_type} {io_word}|{io_flow}"
        ret[io_name] = io_sign * data[io] * io_price

    # Warn about unused IO variables.
    if unused:
        warn(
            "The following inputs/outputs are not used in LCOX, "
            "because they are neither the reference nor is an "
            "associated price given: " + ", ".join(unused)
        )

    # Add Costs from CO2 pricing if provided.
    if ghg_price is not None:
        # Find entries containing GHG Emissions.
        for emi in data:
            m = match(r"^GHG Emissions\|(.*)", emi)
            if m:
                ret[f"GHG Pricing|{m.group(1)}"] = ghg_price * data[emi]

    # Add name to prefix.
    prefix = "LCOX|"
    if name is not None:
        prefix += name + "|"

    # Divide by reference before returning.
    return {(prefix + key): value / ref for key, value in ret.items()}


def calc_LCOX_pc(
    data: dict[str, float | Q | pd.Series] | pd.DataFrame,
    name: str | None = None,
    reference: str | None = None,
    pat: Callable | None = None,
    process_chain=None,
    show_intermediates: bool = False,
    **kwargs,
):
    """Calculate levelised costs of a product/service for a process chain.

    Parameters
    ----------
    data : dict[str, float | Q | pd.Series] | pd.DataFrame
        A dict or dataframe on which to perform the calculation.
    name : str, optional
        Name of the product or service for which the levelised cost is
        calculated. By default, the name is left empty.
    reference : str, optional
        The reference activity variable by which the final levelised cost
        should be divided. By default, no division is performed.
    pat : Callable, optional
        Pattern for finding the respective process parameters in the data.
        By default, the pattern `Tech|{process}` will be assumed.
    process_chain : ProcessChain, optional
        The process chain, from which intermediate flows are known. Without
        it, no terms are removed.
    show_intermediates : bool, optional
        Whether to keep the terms of intermediate flows that cancel between
        processes (prices and GHG pricing of direct emissions). By default
        False. Only relevant with `process_chain`.
    **kwargs
        Keyword arguments for `calc_LCOX`.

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
        ret_proc = calc_LCOX(
            data.rename(columns=lambda c: c.removeprefix(prefix_tech)),
            **kwargs,
        )
        factor = data[prefix_scale + proc]
        if fu is not None:
            factor = factor / fu
        results[proc] = {
            var_name.removeprefix("LCOX|"): var_value * factor
            for var_name, var_value in ret_proc.items()
        }

    if process_chain is not None:
        # GHG pricing follows the rules of the emissions it is based on.
        paired = (
            ("Output Revenue|{flow}", "Input Cost|{flow}"),
            ("GHG Pricing|{flow}|Direct", "GHG Pricing|{flow}|Direct"),
        )
        net_intermediates(
            results,
            data,
            process_chain,
            pat,
            prefix_scale,
            one_sided_in=(
                "GHG Pricing|{flow}|Supply Chain",
                "GHG Pricing|{flow}|Credit|Input",
            ),
            one_sided_out=(
                "GHG Pricing|{flow}|End-of-Life",
                "GHG Pricing|{flow}|Credit|Output",
            ),
            paired=() if show_intermediates else paired,
        )

    ret = {}
    for proc, terms in results.items():
        if name is not None:
            prefix_new = f"LCOX|{name}|{proc}|"
        else:
            prefix_new = f"LCOX|{proc}|"
        ret |= {(prefix_new + c): value for c, value in terms.items()}
    return ret
