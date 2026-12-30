import unittest
import numpy as np
from analysis import factor, fit, forecast, STEPS


class ForecastTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.x = rng.normal(size=80).cumsum()
        self.z = rng.normal(size=(500, STEPS))

    def test_covariance(self):
        for h in (.2, .5, .8):
            root = factor(25, h).cumsum(axis=0)
            t = np.arange(1, 26)
            expected = (t[:, None]**(2*h) + t**(2*h)
                        - abs(t[:, None]-t)**(2*h))/2
            np.testing.assert_allclose(root @ root.T, expected, atol=1e-10)

    def test_brownian(self):
        p = fit(self.x[:50], .5)
        d = np.diff(self.x[:50])
        self.assertAlmostEqual(p["mu"], d.mean())
        self.assertAlmostEqual(p["sigma"], d.std())
        point, lo, hi, risk = forecast(self.x, [55], p, self.z)[0]
        self.assertAlmostEqual(point, self.x[55]+STEPS*d.mean())
        self.assertAlmostEqual(hi-lo, 2*1.959964*np.sqrt(STEPS)*d.std())
        self.assertTrue(0 <= risk <= 1)

    def test_future_values_do_not_enter_forecast(self):
        p = fit(self.x[:50])
        before = forecast(self.x, [55], p, self.z)
        self.x[56:] += 1000
        np.testing.assert_allclose(before, forecast(self.x, [55], p, self.z))


if __name__ == "__main__":
    unittest.main()
