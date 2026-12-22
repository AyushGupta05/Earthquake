import unittest

import numpy as np
import pandas as pd

from experiments import decision_data as d


class ShiftData(unittest.TestCase):
    def test_weather_uses_dates_and_no_target(self):
        when = pd.date_range("2010-01-01", "2014-12-31", freq="32h")
        rows = pd.DataFrame(dict(year=when.year, month=when.month, day=when.day, hour=when.hour,
                                 DEWP=1., TEMP=2., PRES=3., Iws=4., Is=5., Ir=6.,
                                 cbwd=np.where(when.year <= 2012, "S", "X")))
        rows["pm2.5"] = np.arange(len(when), dtype=float)
        rows.loc[1, "pm2.5"] = np.nan
        out = d.build("beijing", "time", rows)
        self.assertNotIn(1, out.source_rows)
        np.testing.assert_array_equal(out.source_rows[out.cal], np.flatnonzero(when.year == 2013))
        np.testing.assert_array_equal(out.source_rows[out.test], np.flatnonzero(when.year == 2014))
        self.assertEqual(out.x.shape[1], 17)
        rows.loc[when.year == 2014, "pm2.5"] *= -100.
        check = d.build("beijing", "time", rows)
        self.assertEqual(out.pins(), check.pins())
        self.assertFalse(np.array_equal(check.y[check.test], out.y[out.test]))
        self.assertEqual(out.threshold, np.quantile(out.y[out.fit], .99))

    def test_one_row_per_metro_hour(self):
        stamps = pd.date_range("2014-06-01", "2018-01-01", freq="5D")
        n = len(stamps)
        rows = pd.DataFrame(dict(date_time=stamps.strftime("%Y-%m-%d %H:%M:%S"),
                                 temp=2., weather_main="Clouds", weather_description="X",
                                 rain_1h=0., snow_1h=0., holiday="None",
                                 clouds_all=2., traffic_volume=np.arange(n)))
        rows = pd.concat([rows, rows.iloc[[2]].assign(traffic_volume=1.e9)], ignore_index=True)
        out = d.build("metro", "time", rows)
        np.testing.assert_array_equal(out.y, np.arange(n))
        self.assertTrue(np.all(stamps[out.cal].year == 2016))

    def test_order_and_news_disclosures(self):
        n = 240
        rows = pd.DataFrame(dict(url=np.arange(n), timedelta=np.repeat(np.arange(120), 2),
                                 marker=np.arange(n), shares=np.arange(n), kw_avg=2.,
                                 self_reference_min_shares=5., LDA_04=1.))
        rows.loc[4, "url"] = 117
        out = d.build("news", "time", rows)
        self.assertNotIn(4, out.source_rows)
        self.assertIn(117, out.source_rows)
        self.assertEqual(out.x.shape[1], 1)
        self.assertEqual(out.source_rows[out.fit[0]], 238)
        self.assertLess(out.y[out.test].max(), out.y[out.cal].min())
        self.assertLess(out.y[out.cal].max(), out.y[out.fit].min())
        self.assertEqual(len(out.fit), 144)
        self.assertEqual(len(out.cal), 48)

    def test_turbine_splits_and_shuffle(self):
        n = 672
        df = pd.DataFrame(dict(year=np.repeat(np.arange(2011, 2016), n),
                               x=np.arange(5*n), CO=np.arange(5*n), NOX=1.))
        a = d.build("turbine", "time", df)
        b = d.build("turbine", "shuffle", df)
        self.assertEqual(a.x.shape, (5*n, 1))
        self.assertEqual(a.cal[0], 2*n)
        self.assertEqual(a.test[0], 3*n)
        self.assertFalse(np.array_equal(a.test, b.test))
        self.assertEqual(b.pins(), d.build("turbine", "shuffle", df).pins())
        for key in ("fit", "cal", "test"):
            self.assertEqual(len(getattr(a, key)), len(getattr(b, key)))
        np.testing.assert_array_equal(np.sort(np.r_[b.fit,b.cal,b.test]), np.arange(5*n))
        self.assertFalse(np.intersect1d(b.groups[b.fit], b.groups[b.test]).size)

    def test_invalid_split_and_imputation(self):
        with self.assertRaises(ValueError):
            d.assignment(np.arange(3), np.array([0, 0, 1]), "time")
        with self.assertRaises(ValueError):
            d.merge_groups(np.array([2, 2, 3]), np.arange(3))
        x = d.encode(pd.DataFrame({"x":[0., 4., np.nan, 1000.], "b":["b","a","c","d"]}),
                     np.arange(2))
        np.testing.assert_array_equal(x[2], [2., 0., 0.])
        np.testing.assert_array_equal(x[3], [1000., 0., 0.])
