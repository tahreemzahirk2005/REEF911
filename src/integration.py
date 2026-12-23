"""Match each survey to the nearest valid previous-month pixel within a radius."""
from itertools import product
import numpy as np
import pandas as pd
from .data_loading import (RAW, PROCESSED, REPORTS, CONFIG, KEY, canonical_lon,
                           eligible_samples, prior_month)

CELL = ["sat_month", "iy", "ix"]
EARTH_KM = 6371.0088


def axes():
    a = pd.read_csv(RAW / "axes.csv", skiprows=[1])
    t, lat, lon = [a[c].dropna().to_numpy() for c in ("time", "latitude", "longitude")]
    timestamps = pd.to_datetime(t, utc=True)
    months = timestamps.strftime("%Y-%m").tolist()
    expected = pd.period_range("2002-07", "2022-04", freq="M").astype(str).tolist()
    if months != expected or len(lat) != 4320 or len(lon) != 8640:
        raise ValueError("Unexpected NOAA axes")
    if not (np.allclose(np.diff(lat), -1/24, atol=0.0001)
            and np.allclose(np.diff(lon), 1/24, atol=0.0001)):
        raise ValueError("Unexpected grid spacing")
    return dict(zip(months,t)), lat, lon


def haversine(lat1, lon1, lat2, lon2):
    a, b = np.radians(lat1), np.radians(lat2)
    h = np.sin((a-b)/2)**2 + np.cos(a)*np.cos(b)*np.sin(np.radians(lon1-lon2)/2)**2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def candidates(samples, lat, lon, radius):
    """Enumerate only neighboring centers on the regular MODIS grid, including wraparound."""
    if not 0 < radius <= 25:
        raise ValueError("Use a positive matching radius up to 25 km")
    sites = samples[["Latitude_Degrees", "Longitude_Degrees", "sat_month"]].drop_duplicates()
    y, x = sites.Latitude_Degrees.to_numpy(), sites.Longitude_Degrees.to_numpy() % 360
    if np.max(np.abs(y)) > 75:
        raise ValueError("Neighborhood bounds intended for nonpolar reef sites")
    i = np.floor((90-y)*24).astype(int)
    j = np.floor(x*24).astype(int)
    deg = np.degrees(radius / EARTH_KM)
    ny = int(np.ceil(deg*24 + 0.5))
    nx = int(np.ceil(deg*24/np.cos(np.radians(np.abs(y).max()+deg)) + 0.5))
    frames = []
    for dy, dx in product(range(-ny, ny+1), range(-nx, nx+1)):
        iy, ix = i+dy, (j+dx) % len(lon)
        dist = haversine(y, x, lat[iy], lon[ix])
        mask = dist <= radius
        if mask.any():
            frames.append(pd.DataFrame({"point": np.flatnonzero(mask),
                                        "iy": iy[mask], "ix": ix[mask],
                                        "distance_km": dist[mask]}))
    sites = sites.reset_index(drop=True).rename_axis("point").reset_index()
    if not frames:
        return sites, pd.DataFrame(columns=["point", *CELL, "distance_km", "rank"])
    c = pd.concat(frames, ignore_index=True).sort_values(["point","distance_km","iy","ix"])
    c["sat_month"] = sites.sat_month.to_numpy()[c.point.to_numpy()]
    c["rank"] = c.groupby("point").cumcount()+1
    return sites, c.reset_index(drop=True)


def attach(c, cache):
    """No entry means not queried. A returned NaN means queried but unavailable."""
    out = c.merge(cache, how="left", on=CELL, validate="many_to_one", indicator=True)
    out["valid"] = out.chlor_a.between(0.001, 100)
    return out


def needed(c, cache):
    """Fetch only the nearest unevaluated center for each still-unmatched point."""
    a = attach(c, cache)
    decisive = a[a.valid | a._merge.eq("left_only")].drop_duplicates("point")
    return (decisive[decisive._merge == "left_only"][CELL]
            .drop_duplicates().sort_values(["sat_month", "ix", "iy"]))


def integrate(raw, cache, radius=None, save=True):
    times, lat, lon = axes()
    radius = CONFIG["max_distance_km"] if radius is None else radius
    samples, audit = eligible_samples(raw, times)
    sites, c = candidates(samples, lat, lon, radius)
    a = attach(c, cache)
    # Any unqueried nearer cell could change the result. Do not count outages as no-data.
    decisive = a[a.valid | a._merge.eq("left_only")].drop_duplicates("point")
    if decisive._merge.eq("left_only").any():
        raise RuntimeError("Incomplete NOAA cache. Run python download_data.py to resume.")
    chosen = decisive[["point", *CELL, "distance_km", "rank", "chlor_a"]].copy()
    chosen["cell_lat"] = lat[chosen.iy.to_numpy(int)]
    chosen["cell_lon"] = canonical_lon(lon[chosen.ix.to_numpy(int)])
    pts = sites.merge(chosen, on=["point","sat_month"], how="left", validate="one_to_one")
    pts["sat_time"] = pts.sat_month.map(times)
    pts["status"] = np.select([pts.chlor_a.notna(), ~pts.point.isin(c.point)],
                              ["matched", "outside radius"], default="no valid pixel")
    enriched = samples.merge(pts, on=["Latitude_Degrees","Longitude_Degrees","sat_month"],
                             how="left", validate="many_to_one")
    matched = enriched.dropna(subset=["chlor_a"]).reset_index(drop=True)
    if (len(enriched) != len(samples) or enriched.duplicated(KEY).any()
            or not matched.distance_km.between(0,radius).all()
            or not (prior_month(enriched.Date) == enriched.sat_time.str[:7]).all()):
        raise AssertionError("Integration invariant failed")
    report = {"original_rows": len(raw), "overlap_before_label_filter": int(audit.sat_month.isin(times).sum()),
              **audit.reason.value_counts().to_dict(), "unique_points_with_month": len(pts),
              "matched": len(matched), "unmatched": len(samples)-len(matched),
              "outside_radius": int(enriched.status.eq("outside radius").sum()),
              "no_valid_pixel": int(enriched.status.eq("no valid pixel").sum()),
              "missing_chlor_a": int(enriched.chlor_a.isna().sum()),
              "coverage_pct": round(100*len(matched)/len(samples), 3),
              "matched_sites": matched.Site_ID.nunique(), "fallback_matches": int((matched["rank"]>1).sum()),
              "max_distance_km": radius, "final_rows": len(matched), "final_columns": matched.shape[1]}
    quality = pd.Series(report, name="value").rename_axis("measure").to_frame()
    if save:
        for folder in (REPORTS, PROCESSED):
            folder.mkdir(parents=True, exist_ok=True)
        quality.to_csv(REPORTS / "integration.csv")
        matched.distance_km.describe(percentiles=[.25,.5,.75,.95]).to_csv(REPORTS / "distance_km.csv")
        audit.to_csv(PROCESSED / "row_audit.csv", index=False)
        enriched.to_csv(PROCESSED / "eligible.csv", index=False)
        matched.to_csv(PROCESSED / "integrated.csv", index=False)
    return enriched, matched, quality
