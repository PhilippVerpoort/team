"""Treatment of intermediate flows in process chains."""

from warnings import warn

import pandas as pd

# Share below which a flow counts as fully used within the chain.
TOLERANCE = 1e-9


def _external_share(data, pat, scaling_prefix, producer, flow, targets):
    """Share of a producer's output that is not used within the chain."""
    output = data[pat(proc=producer) + f"Output|{flow}"]
    total = output * data[scaling_prefix + producer]
    used = sum(
        data[pat(proc=t) + f"Input|{flow}"].pint.to(output.pint.units)
        * data[scaling_prefix + t]
        for t in targets
    )
    share = (1 - (used / total).pint.to("dimensionless")).pint.magnitude
    return share.mask(share.abs() < TOLERANCE, 0.0)


def _scale(results, key, share):
    """Scale a term of the producer; remove it if nothing is left."""
    if (share == 0).all():
        del results[key]
    else:
        results[key] = results[key] * share


def net_intermediates(
    results: dict[str, dict],
    data: pd.DataFrame,
    process_chain,
    pat,
    scaling_prefix: str,
    one_sided_in: tuple[str, ...] = (),
    one_sided_out: tuple[str, ...] = (),
    paired: tuple[tuple[str, str], ...] = (),
):
    """Remove terms of flows that are passed on within a process chain.

    Parameters
    ----------
    results : dict[str, dict]
        Terms by process and component, already scaled. Changed in place.
    data : pd.DataFrame
        Data with inputs, outputs, and scaling factors.
    process_chain : ProcessChain
        Defines which process feeds which.
    pat : Callable
        Pattern of the process parameters in `data`.
    scaling_prefix : str
        Prefix of the scaling factors in `data`.
    one_sided_in : tuple[str, ...]
        Component patterns (with `{flow}`) removed from receiving processes.
    one_sided_out : tuple[str, ...]
        Component patterns that count only for the share of the producer's
        output that leaves the chain.
    paired : tuple[tuple[str, str], ...]
        Pairs of component patterns (producer, receiver) that cancel each
        other. They are netted only if all sides are present, so that totals
        never change.

    Notes
    -----
    A process that both takes in and puts out the same linked flow is not
    supported, because its terms cannot be separated.

    """

    def matches(proc, pattern):
        return [
            c
            for c in results.get(proc, {})
            if c == pattern or c.startswith(pattern + "|")
        ]

    for producer, links in process_chain.proc_graph.items():
        for flow, targets in links.items():
            if not targets:
                continue
            share = _external_share(
                data, pat, scaling_prefix, producer, flow, targets
            )

            for pattern in one_sided_out:
                for c in matches(producer, pattern.format(flow=flow)):
                    _scale(results[producer], c, share)
            for pattern in one_sided_in:
                for target in targets:
                    for c in matches(target, pattern.format(flow=flow)):
                        del results[target][c]

            for pattern_out, pattern_in in paired:
                out = pattern_out.format(flow=flow)
                in_ = pattern_in.format(flow=flow)
                # Species-wise components share the suffix on both sides.
                suffixes = {
                    c.removeprefix(out) for c in matches(producer, out)
                } | {
                    c.removeprefix(in_)
                    for t in targets
                    for c in matches(t, in_)
                }
                for suffix in sorted(suffixes):
                    sides = [(producer, out + suffix)]
                    sides += [(t, in_ + suffix) for t in targets]
                    if not all(c in results.get(p, {}) for p, c in sides):
                        warn(
                            f"Term of intermediate flow '{flow}' is kept, "
                            "because it is not present on all sides: "
                            + in_
                            + suffix
                        )
                        continue
                    _scale(results[producer], out + suffix, share)
                    for target in targets:
                        del results[target][in_ + suffix]
