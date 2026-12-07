"""Tests for the treatment of intermediate flows in process chains."""

import unittest
import warnings

import pandas as pd
import pint_pandas  # noqa: F401

from team.tools import (
    ProcessChain,
    calc_emissions,
    calc_GHGI_pc,
    calc_LCOX_pc,
)

# A makes 1 t of X per run, B turns 2 t of X into 1 t of Y.
CHAIN = ProcessChain("A -> X => B -> Y", name="r")


def to_frame(columns):
    """Turn `{name: (value, unit)}` into a dataframe with pint columns."""
    return pd.DataFrame(
        {
            k: pd.Series([float(v)], dtype=f"pint[{u}]")
            for k, (v, u) in columns.items()
        }
    )


def build(sold=0.0, factor_both_sides=True):
    """Build data of the chain; `sold` t of X also leave the chain."""
    columns = {
        "Tech|A|Input|Gas": (1, "t"),
        "Tech|A|Output|X": (1, "t"),
        "Tech|B|Input|X": (2, "t"),
        "Tech|B|Output|Y": (1, "t"),
        "Scaling|r|A": (2 + sold, "dimensionless"),
        "Scaling|r|B": (1, "dimensionless"),
        "Functional Unit|r|B|Y": (1, "t"),
    }
    for proc in ("A", "B"):
        factors = {
            "Emission Factor|Gas|Direct|CO2": (3, "t CO2/t"),
            "Emission Factor|X|Direct|CO2": (1, "t CO2/t"),
            "Emission Factor|X|Supply Chain": (0.5, "t CO2/t"),
            "Emission Factor|X|End-of-Life": (1, "t CO2/t"),
            "Emission Factor|Y|End-of-Life": (2, "t CO2/t"),
        }
        if proc == "B" and not factor_both_sides:
            del factors["Emission Factor|X|Direct|CO2"]
        prefix = f"Tech|{proc}|"
        own = {
            k.removeprefix(prefix): v
            for k, v in columns.items()
            if k.startswith(prefix)
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            emissions = calc_emissions(to_frame(own | factors))
        for name, value in emissions.items():
            columns[prefix + name] = (
                value.pint.magnitude[0],
                str(value.pint.units),
            )
        columns[prefix + "Price|X"] = (10, "EUR_2024/t")
        columns[prefix + "Price|Gas"] = (5, "EUR_2024/t")
    return to_frame(columns)


def run(func, data, **kwargs):
    """Run a process-chain calculation and return `{process|term: value}`."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = func(data, name="r", reference="B|Y", **kwargs)
    return {k.split("|", 2)[2]: v.pint.magnitude[0] for k, v in result.items()}


class TestIntermediateFlows(unittest.TestCase):
    """Tests for `calc_GHGI_pc` and `calc_LCOX_pc` with a process chain."""

    def assertTerms(self, result, expected):
        """Assert that two dicts of terms are equal up to rounding."""
        self.assertEqual(set(result), set(expected))
        for key, value in expected.items():
            self.assertAlmostEqual(result[key], value, msg=key)

    def test_intermediate_is_hidden_by_default(self):
        """Test that no term of the intermediate flow is left."""
        self.assertTerms(
            run(calc_GHGI_pc, build(), process_chain=CHAIN),
            {"A|Gas|Direct|CO2": 6, "B|Y|End-of-Life": 2},
        )
        self.assertTerms(
            run(calc_LCOX_pc, build(), process_chain=CHAIN),
            {"A|Input Cost|Gas": 10},
        )

    def test_switch_restores_cancelling_terms(self):
        """Test `show_intermediates`, which must not change totals."""
        for func in (calc_GHGI_pc, calc_LCOX_pc):
            shown = run(
                func,
                build(),
                process_chain=CHAIN,
                show_intermediates=True,
            )
            hidden = run(func, build(), process_chain=CHAIN)
            self.assertEqual(len(shown), len(hidden) + 2)
            self.assertAlmostEqual(sum(shown.values()), sum(hidden.values()))
            # One-sided terms of the intermediate flow stay removed.
            self.assertNotIn("A|X|End-of-Life", shown)
            self.assertNotIn("B|X|Supply Chain", shown)

    def test_part_of_intermediate_leaving_the_chain(self):
        """Test the share of an intermediate flow that leaves the chain."""
        result = run(calc_GHGI_pc, build(sold=1), process_chain=CHAIN)
        self.assertAlmostEqual(result["A|X|End-of-Life"], 1)
        self.assertAlmostEqual(result["A|X|Direct|CO2"], -1)
        self.assertNotIn("B|X|Supply Chain", result)
        result = run(calc_LCOX_pc, build(sold=1), process_chain=CHAIN)
        self.assertAlmostEqual(result["A|Output Revenue|X"], -10)

    def test_one_sided_direct_term_is_kept(self):
        """Test that terms are only netted if present on all sides."""
        data = build(factor_both_sides=False)
        with self.assertWarnsRegex(UserWarning, "not present on all sides"):
            result = calc_GHGI_pc(
                data, name="r", reference="B|Y", process_chain=CHAIN
            )
        self.assertIn("GHGI|r|A|X|Direct|CO2", result)

    def test_without_process_chain_nothing_is_removed(self):
        """Test the behaviour without a process chain."""
        result = run(calc_GHGI_pc, build())
        for term in (
            "A|X|End-of-Life",
            "B|X|Supply Chain",
            "A|X|Direct|CO2",
            "B|X|Direct|CO2",
        ):
            self.assertIn(term, result)

    def test_data_is_not_modified(self):
        """Test that the scaling factors of the input data are kept."""
        data = build()
        before = data.copy()
        for func in (calc_GHGI_pc, calc_LCOX_pc):
            run(func, data, process_chain=CHAIN)
        pd.testing.assert_frame_equal(data, before)


if __name__ == "__main__":
    unittest.main()
