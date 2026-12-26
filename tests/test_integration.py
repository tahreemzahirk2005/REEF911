"""Offline checks against the observed survey file and the retrieved satellite cache."""
import unittest
import numpy as np
import pandas as pd
from download_data import read_cache, CACHE
from src.data_loading import (ROOT, RAW, canonical_lon, prior_month, eligible_samples, load_reefs,
                              KEY, CONFIG, PROCESSED)
from src.integration import axes, haversine, integrate, candidates, attach, CELL, needed


@unittest.skipUnless((ROOT / CONFIG["coral_csv"]).exists() and (RAW / "axes.csv").exists(),
                     "Local survey CSV and NOAA grid metadata required")
class MatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_reefs()
        cls.times, cls.lat, cls.lon = axes()
        cls.samples, cls.audit = eligible_samples(cls.raw, cls.times)
        cls.sites, cls.cells = candidates(cls.samples, cls.lat, cls.lon, CONFIG["max_distance_km"])

    def test_wrap_and_distance(self):
        np.testing.assert_allclose(canonical_lon(np.array([0, 180, 359, -90])), [0,-180,-1,-90])
        self.assertAlmostEqual(float(haversine(0,179.99,0,-179.99)), 2.2239, places=3)
        self.assertEqual(haversine(25,35,25,35),0)

    def test_dates(self):
        series = pd.Series(["2002-07-31","2002-08-01","2016-03-01","2020-01-01"])
        self.assertEqual(prior_month(series).tolist(), ["2002-06","2002-07","2016-02","2019-12"])
        self.assertNotIn("2002-06",self.times)
        self.assertEqual(len(self.times),238)

    def test_sample_unit(self):
        self.assertEqual(len(self.samples),19266)
        self.assertFalse(self.samples.duplicated(KEY).any())
        self.assertTrue((self.samples.Percent_Bleaching.gt(0) == self.samples.target).all())
        self.assertTrue(self.samples.Percent_Bleaching.between(0,100).all())
        self.assertEqual(len(self.raw), len(self.audit))
        self.assertEqual(self.audit.reason.eq("eligible").sum(),len(self.samples))

    def test_grid(self):
        self.assertTrue(self.cells.distance_km.between(0,CONFIG["max_distance_km"]).all())
        self.assertFalse(self.cells.duplicated(["point",*CELL]).any())
        self.assertTrue(self.cells.groupby("point").distance_km.diff().dropna().ge(0).all())

    @unittest.skipUnless(CACHE.exists(), "NOAA satellite cache required")
    def test_returned_missing_vs_unqueried(self):
        cache = read_cache()
        self.assertTrue(len(cache) > 0)
        missing = cache[cache.chlor_a.isna()]
        self.assertFalse(missing.empty)
        observed = attach(self.cells,missing)
        self.assertFalse(observed.valid.any())
        self.assertTrue(observed._merge.eq("both").any())
        with self.assertRaisesRegex(RuntimeError,"Incomplete NOAA cache"):
            integrate(self.raw,missing,save=False)

    @unittest.skipUnless(CACHE.exists() and (PROCESSED / "integrated.csv").exists(),
                         "NOAA satellite cache and integrated survey file required")
    def test_nearest_valid_full_cache(self):
        cache = read_cache()
        self.assertTrue(needed(self.cells,cache).empty)
        eligible, matched, _ = integrate(self.raw,cache,save=False)
        self.assertEqual(len(eligible),len(self.samples))
        self.assertEqual(len(matched),len(pd.read_csv(PROCESSED/"integrated.csv",low_memory=False)))
        self.assertFalse(matched.duplicated(KEY).any())
        self.assertTrue((matched.sat_month==prior_month(matched.Date)).all())
        self.assertTrue(eligible[eligible.status!="matched"].chlor_a.isna().all())
        self.assertTrue(matched.chlor_a.between(.001,100).all())
        observed = attach(self.cells,cache)
        self.assertEqual(len(cache.merge(self.cells[CELL].drop_duplicates(),on=CELL)),len(cache))
        nearest = observed[observed.valid].groupby("point").distance_km.min()
        np.testing.assert_allclose(nearest.loc[matched.point],matched.distance_km)
        # A farther cached value cannot hide an unqueried closer center.
        fallback = matched.loc[matched["rank"]>1, "point"].iat[0]
        group = self.cells[self.cells.point==fallback]
        far = group.iloc[1:].merge(cache,on=CELL)[[*CELL,"chlor_a"]]
        self.assertEqual(needed(group,far).iloc[0].tolist(),group[CELL].iloc[0].tolist())
        np.testing.assert_allclose(haversine(matched.Latitude_Degrees, matched.Longitude_Degrees,
                                              matched.cell_lat, matched.cell_lon),matched.distance_km,atol=1e-8)


if __name__ == "__main__":
    unittest.main()
