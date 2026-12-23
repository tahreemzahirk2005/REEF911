"""Fetch only NOAA Aqua chlorophyll cells needed by the public BCO-DMO surveys."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from pathlib import Path
import hashlib
import threading
import time
import numpy as np
import pandas as pd
import requests
from src.data_loading import ROOT, RAW, CONFIG, load_reefs, eligible_samples
from src.integration import CELL, axes, candidates, needed, integrate

DATASET = "aqua_chla_monthly_2018_0"
BASE = "https://oceanwatch.pifsc.noaa.gov/erddap/"
GRID = BASE + "griddap/" + DATASET
CACHE = RAW / (DATASET + ".csv")
LOCAL = threading.local()
PUBLIC_SHA256 = "78cc014b1e7887f26f4c44a40d4d9213212f3c6217541c6a1b69e723b61bfacb"


def fetch(url, params=None):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for attempt in range(7):
        try:
            r = LOCAL.session.get(url, params=params, timeout=(25,100))
            r.raise_for_status()
            return r.text
        except requests.RequestException as exc:
            code = exc.response.status_code if exc.response is not None else None
            if code in (400, 404, 414) or attempt == 6:
                raise RuntimeError(f"NOAA retrieval failed ({code}). Run again to resume.") from None
            time.sleep(min(60,2**(attempt+1)))


def metadata():
    RAW.mkdir(exist_ok=True, parents=True)
    for name, suffix, token in [("axes.csv", ".csv?time,latitude,longitude", "time,latitude,longitude"),
                                 ("metadata.das", ".das", 'String units "mg m-3"')]:
        dest = RAW / name
        if not dest.exists():
            text = fetch(GRID + suffix)
            if token not in text:
                raise ValueError(f"Bad NOAA response for {name}")
            dest.write_text(text, encoding="utf-8")
    return axes()


def read_cache():
    if not CACHE.exists():
        return pd.DataFrame(columns=[*CELL, "chlor_a"]).astype({"iy":int,"ix":int,"chlor_a":float})
    df = pd.read_csv(CACHE)
    if df.duplicated(CELL).any():
        raise ValueError("Duplicate satellite keys")
    return df


def query(cells, times, lat, lon):
    # Nearest/1 at actual pixel centers returns the stored value, even when missing.
    # No survey coordinates, identifiers or labels go to the service.
    rows = [f"{times[m]},{lat[i]:.5f},{lon[j]:.5f}" for m,i,j in cells.itertuples(index=False,name=None)]
    txt = fetch(BASE+"convert/interpolate.csv", {
        "TimeLatLonTable": "time,latitude,longitude\n"+"\n".join(rows),
        "requestCSV": DATASET+"/chlor_a/Nearest/1"})
    r = pd.read_csv(StringIO(txt))
    expected = DATASET+"_chlor_a_Nearest_1"
    if (len(r)!=len(cells) or expected not in r or
        r.time.tolist()!=cells.sat_month.map(times).tolist() or
        not np.allclose(r.latitude,lat[cells.iy],rtol=0,atol=0.00005) or
        not np.allclose(r.longitude,lon[cells.ix],rtol=0,atol=0.00005)):
        raise ValueError("Unexpected NOAA time, location or variable. Batch not saved.")
    return cells.assign(chlor_a=pd.to_numeric(r[expected], errors="raise").to_numpy())


def download():
    path = ROOT / CONFIG["coral_csv"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != PUBLIC_SHA256:
        raise ValueError("Expected the unmodified public BCO-DMO 773466 CSV. Check config.yaml.")
    times, lat, lon = metadata()
    raw = load_reefs(path)
    samples, _ = eligible_samples(raw, times)
    sites, c = candidates(samples, lat, lon, CONFIG["max_distance_km"])
    print(f"{len(samples)} surveys, {len(sites)} distinct locations with month", flush=True)
    cached = read_cache()
    for stage in range(int(c["rank"].max())):
        todo = needed(c, cached)
        if todo.empty:
            break
        batches = [todo.iloc[j:j+68] for j in range(0,len(todo),68)]
        print(f"Pass {stage+1}: {len(todo)} new cells, {len(batches)} requests", flush=True)
        with ThreadPoolExecutor(2) as pool:
            tasks = [pool.submit(query, part, times, lat, lon) for part in batches]
            for count, job in enumerate(as_completed(tasks),1):
                try:
                    cached = pd.concat([cached, job.result()],ignore_index=True)
                except Exception:
                    for task in tasks:
                        task.cancel()
                    raise
                temp = CACHE.with_suffix(".part")
                cached.to_csv(temp, index=False)
                temp.replace(CACHE)
                if count%5 == 0 or count==len(tasks):
                    print(f"  {count}/{len(tasks)} batches complete, {len(cached)} cells cached",flush=True)
    _, _, quality = integrate(raw,cached)
    print(quality.to_string())


if __name__ == "__main__":
    download()
