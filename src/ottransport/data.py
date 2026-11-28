"""Card and Krueger (1994) New Jersey and Pennsylvania fast-food data and ACS person records, pinned by checksum."""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

# Data live in the repo's data/ folder unless OT_DATA_DIR points elsewhere (for example shared cluster storage).
DATA_DIR = Path(os.environ.get("OT_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))

# Card and Krueger (1994, AER 84:772), the data set Torous, Gunsilius and Rigollet (2024, Sec. 4.3) reanalyse.
# Public on David Card's website.
CK_URL = "https://davidcard.berkeley.edu/data_sets/njmin.zip"
CK_SHA256 = "41a29aec6b489658b20030d044a2b20a5f5a04b871cde41df057afd6013ba587"
# (name, first column, last column) of public.dat, 1-based and inclusive, from the codebook in the zip
CK_COLUMNS = [("sheet", 1, 3), ("chain", 5, 5), ("co_owned", 7, 7), ("state", 9, 9), ("southj", 11, 11),
              ("centralj", 13, 13), ("northj", 15, 15), ("pa1", 17, 17), ("pa2", 19, 19), ("shore", 21, 21),
              ("empft", 26, 30), ("emppt", 32, 36), ("nmgrs", 38, 42), ("wage_st", 44, 48),
              ("hrsopen", 78, 82), ("psoda", 84, 88), ("pfry", 90, 94), ("pentree", 96, 100), ("nregs", 102, 103),
              ("status2", 110, 110), ("empft2", 122, 126), ("emppt2", 128, 132), ("nmgrs2", 134, 138),
              ("wage_st2", 140, 144), ("hrsopen2", 168, 172), ("psoda2", 174, 178), ("pfry2", 180, 184),
              ("pentree2", 186, 190), ("nregs2", 192, 193)]
CHAINS = {1: "Burger King", 2: "KFC", 3: "Roy Rogers", 4: "Wendy's"}


def _download(url: str, path: Path) -> None:
    """Fetch url to path with a named client (some hosts refuse Python's default User-Agent)."""
    req = urllib.request.Request(url, headers={"User-Agent": "ot-causal-transport/0.1"})
    with urllib.request.urlopen(req) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f)


# Fallback when a source rejects a download: the Internet Archive's copy, accepted only if its checksum matches.
WAYBACK = "https://web.archive.org/web/2019id_/{url}"


def _fetch(url: str, path: Path, sha256: str, tries: int = 3) -> Path:
    """Return path once it holds the file with the pinned checksum, downloading it if needed from url or its
    Internet Archive copy. A download that fails the checksum (for example an error page from a server that is
    rate-limiting) is retried, and never kept."""
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part, errors = path.with_name(path.name + ".part"), []
    for attempt in range(tries):
        for source in (url, WAYBACK.format(url=url)):
            try:
                _download(source, part)
            except OSError as e:
                errors.append(f"{source}: {e}")
                continue
            if (digest := hashlib.sha256(part.read_bytes()).hexdigest()) == sha256:
                part.rename(path)
                return path
            errors.append(f"{source}: checksum {digest}")
        if attempt < tries - 1:
            time.sleep(30 * (attempt + 1))
    part.unlink(missing_ok=True)
    raise ValueError(f"No copy of {url} matched checksum {sha256}; wait a few minutes and rerun (verified files are "
                     "kept). Attempts:\n" + "\n".join(errors))


def fetch_card_krueger(path: Path | None = None) -> Path:
    """Download njmin.zip if missing and verify its checksum."""
    return _fetch(CK_URL, Path(path) if path else DATA_DIR / "card_krueger" / "njmin.zip", CK_SHA256)


def load_card_krueger(path: Path | None = None, complete: bool = True) -> pd.DataFrame:
    """One row per store: nj (1 = New Jersey, the treated group), chain, wave-1 and wave-2 variables.

    With complete=True, keeps the stores with full- and part-time employment in both waves: 391 stores, 76 in
    Pennsylvania and 315 in New Jersey, the sample of Torous et al. (Sec. 4.3).
    """
    with zipfile.ZipFile(fetch_card_krueger(path)) as z:
        raw = z.read("public.dat").decode("latin-1")
    d = pd.read_fwf(io.StringIO(raw), colspecs=[(a - 1, b) for _, a, b in CK_COLUMNS],
                    names=[n for n, _, _ in CK_COLUMNS], na_values=".")
    d = d.rename(columns={"state": "nj"}).assign(chain=lambda x: x.chain.map(CHAINS))
    if complete:
        d = d.dropna(subset=["empft", "emppt", "empft2", "emppt2"]).reset_index(drop=True)
    return d


# American Community Survey 1-year Public Use Microdata Sample, person records, one zip per state and year, from the
# Census Bureau (public-use data; no license restrictions). Checksums pinned for 2011, 2013 and 2015, every state and
# DC.
ACS_URL = "https://www2.census.gov/programs-surveys/acs/data/pums/{year}/1-Year/csv_p{state}.zip"
ACS_SHA256 = {line.split()[1]: line.split()[0]
              for line in (Path(__file__).with_name("acs_pums_sha256.txt")).read_text().splitlines() if line}
ACS_STATES = sorted({k.split("csv_p")[1][:2] for k in ACS_SHA256})
# Person variables kept by default (see the PUMS data dictionary of each year): identifiers and weights, demographics,
# work and income, health insurance. Dollar amounts are in that year's dollars; multiply by ADJINC / 1e6.
ACS_COLUMNS = ["SERIALNO", "ST", "PUMA", "PWGTP", "ADJINC", "AGEP", "SEX", "RAC1P", "HISP", "CIT", "MAR", "SCHL",
               "ESR", "WKHP", "WAGP", "SEMP", "PINCP", "POVPIP", "HICOV", "HINS1", "HINS2", "HINS4", "WKW"]


def fetch_acs_pums(year: int, state: str, directory: Path | None = None) -> Path:
    """Download one state's ACS 1-year person file for one year if missing, and verify its pinned checksum."""
    state = state.lower()
    key = f"{year}/csv_p{state}.zip"
    if key not in ACS_SHA256:
        raise KeyError(f"No pinned checksum for {key}; add it to acs_pums_sha256.txt after checking the file.")
    path = (Path(directory) if directory else DATA_DIR / "acs_pums") / key
    return _fetch(ACS_URL.format(year=year, state=state), path, ACS_SHA256[key])


def load_acs(years=(2013, 2015), states=None, columns=ACS_COLUMNS, min_age: int = 19, max_age: int = 64):
    """Person records for the given years and states (lower-case postal codes, default all), adults aged min_age
    to max_age, with a `year` column and the requested columns that exist in that year's file. Income columns are
    converted to dollars of each survey year with ADJINC. Defining the treated group (for example the states that
    expanded Medicaid on 1 January 2014) is left to the analysis."""
    frames = []
    for year in years:
        for state in states or ACS_STATES:
            with zipfile.ZipFile(fetch_acs_pums(year, state)) as z:
                name = next(n for n in z.namelist() if n.endswith(".csv"))
                with z.open(name) as f:
                    d = pd.read_csv(f, usecols=lambda c: c in columns, low_memory=False)
            d = d[(d.AGEP >= min_age) & (d.AGEP <= max_age)]
            for c in ("WAGP", "SEMP", "PINCP"):
                if c in d and "ADJINC" in d:
                    d[c] = d[c] * d.ADJINC / 1e6
            frames.append(d.assign(year=year, state=state))
    return pd.concat(frames, ignore_index=True)


def fetch_all(years=(2011, 2013, 2015)) -> None:
    """Download every file the scripts read (Card and Krueger, ACS person records for every state), about 1.6 GB.
    Run it once on a login node when compute nodes have no internet access: python -m ottransport.data"""
    fetch_card_krueger()
    for year in years:
        for state in ACS_STATES:
            fetch_acs_pums(year, state)
    print(f"data ready in {DATA_DIR}")


if __name__ == "__main__":
    fetch_all()
