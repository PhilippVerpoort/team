"""Tests for emission calculations and the emission-factor catalogue."""

import unittest
import warnings

import pandas as pd
import pint_pandas  # noqa: F401
from cet_units import Q

from team.tools import calc_emissions, direct_emission_factors

GAS = {
    "Input|Natural Gas": Q("10 GJ"),
    "Emission Factor|Natural Gas|Direct|CO2": Q("0.05 t CO2/GJ"),
}
ELECTRICITY = {
    "Input|Electricity": Q("2 MWh"),
    "Output|Electricity": Q("0.5 MWh"),
    "Emission Factor|Electricity|Supply Chain": Q("0.1 t CO2/MWh"),
}


def calc(data):
    """Calculate emissions in t CO2, ignoring warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {k: v.to("t CO2").m for k, v in calc_emissions(data).items()}


class TestCalcEmissions(unittest.TestCase):
    """Tests for `calc_emissions`."""

    def assertTerms(self, result, expected):
        """Assert that two dicts of terms are equal up to rounding."""
        self.assertEqual(set(result), set(expected))
        for key, value in expected.items():
            self.assertAlmostEqual(result[key], value, msg=key)

    def test_input_and_output_of_same_flow_do_not_overwrite(self):
        """Test that supply-chain factors apply to inputs only."""
        with self.assertWarnsRegex(UserWarning, "not applied to outputs"):
            calc_emissions(ELECTRICITY)
        self.assertTerms(
            calc(ELECTRICITY),
            {"GHG Emissions|Electricity|Supply Chain": 0.2},
        )

    def test_output_credit_is_added_as_written(self):
        """Test that credits keep their sign."""
        credit = {
            "Emission Factor|Electricity|Credit|Output": Q("-0.1 t CO2/MWh")
        }
        self.assertTerms(
            calc(ELECTRICITY | credit),
            {
                "GHG Emissions|Electricity|Supply Chain": 0.2,
                "GHG Emissions|Electricity|Credit|Output": -0.05,
            },
        )

    def test_direct_balance_nets_inputs_and_outputs(self):
        """Test the carbon balance of direct emissions."""
        self.assertTerms(
            calc(GAS | {"Output|Natural Gas": Q("4 GJ")}),
            {"GHG Emissions|Natural Gas|Direct|CO2": 0.3},
        )

    def test_capture_rate_applies_to_own_balance(self):
        """Test capture based on a capture rate."""
        result = calc(GAS | {"Capture Rate": Q("90 percent")})
        self.assertAlmostEqual(result["GHG Emissions|Capture|CO2"], -0.45)

    def test_captured_flow_takes_precedence_over_rate(self):
        """Test that captured CO2 given as a flow replaces the rate."""
        result = calc(
            GAS
            | {
                "Capture Rate": Q("90 percent"),
                "Output|Captured CO2": Q("200 kg"),
            }
        )
        self.assertNotIn("GHG Emissions|Capture|CO2", result)
        self.assertAlmostEqual(
            result["GHG Emissions|Captured CO2|Direct|CO2"], -0.2
        )

    def test_reported_total_replaces_balance_but_not_supply_chain(self):
        """Test precedence of reported totals."""
        data = (
            GAS
            | ELECTRICITY
            | {
                "GHG Emissions|CO2": Q("1 t CO2"),
                "Output|Captured CO2": Q("200 kg"),
                "Capture Rate": Q("90 percent"),
            }
        )
        self.assertEqual(
            list(calc(data)), ["GHG Emissions|Electricity|Supply Chain"]
        )

    def test_end_of_life_counts_for_outputs_only(self):
        """Test the end-of-life category."""
        factor = {"Emission Factor|Methanol|End-of-Life": Q("1 t CO2/t")}
        self.assertTerms(
            calc(factor | {"Output|Methanol": Q("2 t")}),
            {"GHG Emissions|Methanol|End-of-Life": 2},
        )
        with self.assertWarnsRegex(UserWarning, "not applied to inputs"):
            result = calc_emissions(factor | {"Input|Methanol": Q("2 t")})
        self.assertEqual(result, {})

    def test_end_of_life_adds_to_capture(self):
        """Test that end-of-life emissions are not captured."""
        result = calc(
            GAS
            | {
                "Capture Rate": Q("90 percent"),
                "Output|Methanol": Q("1 t"),
                "Emission Factor|Methanol|End-of-Life": Q("1 t CO2/t"),
            }
        )
        self.assertAlmostEqual(result["GHG Emissions|Capture|CO2"], -0.45)
        self.assertAlmostEqual(result["GHG Emissions|Methanol|End-of-Life"], 1)

    def test_separate_warnings_for_inputs_and_outputs(self):
        """Test warnings on missing direct emission factors."""
        with self.assertWarns(UserWarning) as context:
            calc_emissions({"Input|Lime": Q("1 t"), "Output|Slag": Q("1 t")})
        messages = [str(w.message) for w in context.warnings]
        self.assertTrue(any("inputs: Input|Lime" in m for m in messages))
        self.assertTrue(any("outputs: Output|Slag" in m for m in messages))

    def test_unknown_category_raises(self):
        """Test that unknown categories are rejected."""
        with self.assertRaisesRegex(Exception, "Unknown type"):
            calc_emissions({"Emission Factor|Coal|Total": Q("1 t CO2/t")})

    def test_aggregated_and_species_factors_raise(self):
        """Test that mixing aggregated and species factors is rejected."""
        with self.assertRaisesRegex(Exception, "Both aggregated"):
            calc_emissions(
                {
                    "Emission Factor|Coal|Supply Chain": Q("1 t CO2/t"),
                    "Emission Factor|Coal|Supply Chain|CH4": Q("1 t CH4/t"),
                }
            )

    def test_dataframe_with_pint_columns(self):
        """Test calculation on a dataframe."""
        df = pd.DataFrame(
            {
                k: pd.Series([v.m, v.m], dtype=f"pint[{v.u}]")
                for k, v in GAS.items()
            }
        )
        result = calc_emissions(df)["GHG Emissions|Natural Gas|Direct|CO2"]
        for value in result.pint.to("t CO2").pint.magnitude:
            self.assertAlmostEqual(value, 0.5)


class TestCatalogue(unittest.TestCase):
    """Tests for `direct_emission_factors`."""

    def test_values(self):
        """Test constant and derived factors."""
        df = direct_emission_factors(
            "Electricity",
            "Hydrogen",
            "Ammonia",
            "Methanol",
            "Captured CO2",
        )
        values = dict(zip(df["variable"].str.split("|").str[1], df["value"]))
        for flow in ("Electricity", "Hydrogen", "Ammonia"):
            self.assertEqual(values[flow], 0)
        self.assertAlmostEqual(values["Methanol"], 1.374, delta=0.005)
        self.assertEqual(values["Captured CO2"], 1)


if __name__ == "__main__":
    unittest.main()
