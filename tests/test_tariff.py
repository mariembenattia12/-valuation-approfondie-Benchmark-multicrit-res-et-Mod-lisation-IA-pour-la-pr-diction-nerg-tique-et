import unittest

import numpy as np
import pandas as pd

from src.tariff import (
    TariffConfig,
    calculate_interval_costs,
    calculate_monthly_bill,
    classify_time_period,
    power_factor_adjustment_rate,
)


class TariffModelTests(unittest.TestCase):
    def test_contract_time_periods(self):
        self.assertEqual(classify_time_period("2026-01-12 08:00"), "full")
        self.assertEqual(classify_time_period("2026-01-12 19:00"), "peak_evening")
        self.assertEqual(classify_time_period("2026-01-12 22:00"), "offpeak")
        self.assertEqual(classify_time_period("2026-07-13 10:00"), "peak_morning")
        self.assertEqual(classify_time_period("2026-07-13 20:00"), "peak_evening")
        self.assertEqual(classify_time_period("2026-07-12 12:00"), "offpeak")

    def test_power_factor_rules(self):
        values = power_factor_adjustment_rate(np.array([0.94, 0.85, 0.78, 0.74, 0.59]))
        np.testing.assert_allclose(values, [-0.02, 0.0, 0.005, 0.02, 0.215], rtol=1e-7)

    def test_power_factor_adjustment_uses_monthly_energy_totals(self):
        frame = pd.DataFrame(
            {
                "target_timestamp": pd.to_datetime(
                    ["2026-01-05 10:00", "2026-01-05 10:15"]
                ),
                "AEa": [100.0, 100.0],
                "AEr": [0.0, 100.0],
            }
        )
        tariff = TariffConfig(tariff_mode="uniforme_facture", full_price=0.291)

        costs = calculate_interval_costs(frame, tariff)

        expected_monthly_pf = 200 / np.hypot(200, 100)
        np.testing.assert_allclose(costs["power_factor"], expected_monthly_pf)
        np.testing.assert_allclose(costs["pf_adjustment_rate"], 0.0)
        np.testing.assert_allclose(costs["energy_cost_before_tax_tnd"], [29.1, 29.1])
        self.assertTrue(costs["pf_below_0_90"].all())

        monthly = calculate_monthly_bill(costs, tariff)
        self.assertAlmostEqual(monthly.loc[0, "power_factor"], expected_monthly_pf)
        self.assertTrue(monthly.loc[0, "pf_below_0_90"])
        self.assertFalse(monthly.loc[0, "pf_contractual_penalty"])

    def test_monthly_bill_reports_the_pf_used_for_invoice_reconciliation(self):
        frame = pd.DataFrame(
            {
                "target_timestamp": [pd.Timestamp("2026-09-15 12:00")],
                "AEa": [101065.0],
                "AEr": [38162.0],
                "invoice_pf": [0.94],
            }
        )
        tariff = TariffConfig(
            full_price=0.291,
            peak_price=0.291,
            offpeak_price=0.291,
            evening_peak_price=0.291,
            tariff_mode="uniforme_facture",
        )
        costs = calculate_interval_costs(frame, tariff, power_factor_column="invoice_pf")

        monthly = calculate_monthly_bill(costs, tariff)

        self.assertAlmostEqual(monthly.loc[0, "power_factor"], 0.94)
        self.assertAlmostEqual(monthly.loc[0, "pf_adjustment_rate"], -0.02)

    def test_invoice_tariff_parameters(self):
        tariff = TariffConfig(
            peak_price=0.291,
            full_price=0.291,
            offpeak_price=0.291,
            evening_peak_price=0.291,
            subscribed_power_price=5.0,
            municipal_surcharge=0.010,
            tariff_mode="uniforme_facture",
        )
        self.assertEqual(tariff.full_price, 0.291)
        self.assertEqual(tariff.subscribed_power_price, 5.0)
        self.assertEqual(tariff.municipal_surcharge, 0.010)


if __name__ == "__main__":
    unittest.main()
