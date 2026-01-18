import re
import pandas as pd
import numpy as np
from datetime import datetime
import pytz
from io import StringIO
import requests
from io import StringIO

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Makes df.columns a simple Index of strings (handles MultiIndex from read_html).
    """
    if isinstance(df.columns, pd.MultiIndex):
        # join multi-level columns like ("Release", "Time") -> "Release Time"
        df.columns = [" ".join([str(x) for x in tup if x is not None]).strip() for tup in df.columns]
    else:
        df.columns = [str(c).strip() for c in df.columns]
    return df

def fetch_html(url: str, timeout: int = 30) -> str:
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.text

ET = pytz.timezone("US/Eastern")

BLS_HOME_BY_YEAR = {
    2022: "https://www.bls.gov/schedule/2022/home.htm",
    2023: "https://www.bls.gov/schedule/2023/home.htm",
    2024: "https://www.bls.gov/schedule/2024/home.htm",
}

FED_FOMC_CAL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"

# Map release name fragments -> our event_type + impact
BLS_TARGETS = [
    ("Consumer Price Index", "CPI", "HIGH"),
    ("Producer Price Index", "PPI", "MEDIUM"),
    ("Employment Situation", "NFP", "HIGH"),
]

def _parse_bls_schedule_year(year: int) -> pd.DataFrame:
    """
    Pull CPI/PPI/NFP release datetimes from BLS "Schedule of Selected Releases <year>".
    The page includes date + time + release title. Official source. :contentReference[oaicite:2]{index=2}
    """
    url = BLS_HOME_BY_YEAR[year]
    html = fetch_html(url)
    tables = pd.read_html(StringIO(html))

    # BLS pages have many small tables; concatenate those that look like schedule tables.
    all_rows = []
    for t in tables:
        t = normalize_columns(t.copy())

        cols = [c.lower() for c in t.columns]
        # BLS sometimes has "Release" as "Release" or "Release Name", etc.
        has_date = any("date" in c for c in cols)
        has_time = any("time" in c for c in cols)
        has_release = any("release" in c for c in cols)

        if not (has_date and has_time and has_release):
            continue

        # Map to our standardized names by picking the first matching column
        date_col = next(c for c in t.columns if "date" in c.lower())
        time_col = next(c for c in t.columns if "time" in c.lower())
        rel_col  = next(c for c in t.columns if "release" in c.lower())

        df = t[[date_col, time_col, rel_col]].copy()
        df.columns = ["Date", "Time", "Release"]

        df = df.dropna(subset=["Date", "Release"])

        # Normalize
        df["Release"] = df["Release"].astype(str)
        df["Time"] = df["Time"].astype(str).str.strip()
        df["Date"] = df["Date"].astype(str).str.strip()

        # Keep only the releases we care about
        mask = np.zeros(len(df), dtype=bool)
        event_type = np.array([""] * len(df), dtype=object)
        impact = np.array([""] * len(df), dtype=object)

        for fragment, etype, imp in BLS_TARGETS:
            m = df["Release"].str.contains(fragment, case=False, na=False)
            mask |= m.values
            event_type[m.values] = etype
            impact[m.values] = imp

        df = df.loc[mask].copy()
        if df.empty:
            continue

        df["event_type"] = event_type[mask]
        df["impact"] = impact[mask]

        # Parse datetime
        # Example date strings on BLS pages: "Friday, January 07, 2022"
        # Time strings: "08:30 AM", sometimes empty for holidays.
        dt = pd.to_datetime(df["Date"] + " " + df["Time"], errors="coerce")
        df = df.loc[~dt.isna()].copy()
        df["event_time_et"] = dt.dt.tz_localize("US/Eastern")

        all_rows.append(df[["event_time_et", "event_type", "impact"]])

    if not all_rows:
        return pd.DataFrame(columns=["event_time_et", "event_type", "impact"])

    out = pd.concat(all_rows, ignore_index=True).drop_duplicates()
    out = out.sort_values("event_time_et").reset_index(drop=True)
    return out


def _parse_fomc_from_fed() -> pd.DataFrame:
    """
    Pull FOMC meeting date ranges from Fed page and convert to decision timestamp.
    We label decision time as 14:00 ET on the LAST day of the meeting.
    Official source. :contentReference[oaicite:3]{index=3}
    """
    # Get all year sub-tables by reading HTML
    # We'll parse visible text looking for patterns like "March 15-16" etc.
    import requests
    from bs4 import BeautifulSoup

    html = fetch_html(FED_FOMC_CAL)
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(" ", strip=True)

    # We'll extract meeting date ranges for 2022-2024 in a pragmatic way:
    # Look for patterns: "<Month> <d>-<d>" and "<Month> <d>-<d>*" and "<Month> <d>"
    # Then infer year by scanning near "2022 FOMC Meetings", etc.
    #
    # Safer approach: scrape per-year sections. We'll do a simpler but effective approach:
    year_blocks = {}
    for year in [2022, 2023, 2024]:
        # take slice starting at "YYYY FOMC Meetings" up to next year
        start = text.find(f"{year} FOMC Meetings")
        if start == -1:
            continue
        end = text.find(f"{year+1} FOMC Meetings")
        block = text[start:end] if end != -1 else text[start:]
        year_blocks[year] = block

    rows = []
    month_names = ("January February March April May June July August September October November December").split()

    for year, block in year_blocks.items():
        # find month + date-range occurrences
        # examples: "March 15-16", "June 14-15", "January 31-February 1" (cross-month)
        # We'll handle both same-month and cross-month.
        # Same-month pattern:
        for m in month_names:
            # same month ranges like "March 15-16"
            for match in re.finditer(rf"{m}\s+(\d{{1,2}})\s*-\s*(\d{{1,2}})", block):
                d1 = int(match.group(1))
                d2 = int(match.group(2))
                # decision timestamp = last day of range at 14:00 ET
                dt = ET.localize(datetime(year, month_names.index(m) + 1, d2, 14, 0, 0))
                rows.append((dt, "FOMC", "HIGH"))

            # single-day (rare, but handle): "March 8"
            for match in re.finditer(rf"{m}\s+(\d{{1,2}})(?!\s*-\s*\d)", block):
                d = int(match.group(1))
                # Ignore if it's clearly part of another number context; keep it simple:
                # We'll include as a meeting day only if "Statement" appears nearby (hard),
                # so we skip single-day by default.
                pass

        # cross-month ranges like "January 31-February 1"
        for match in re.finditer(r"([A-Za-z]+)\s+(\d{1,2})\s*-\s*([A-Za-z]+)\s+(\d{1,2})", block):
            m1, d1, m2, d2 = match.group(1), int(match.group(2)), match.group(3), int(match.group(4))
            if m1 in month_names and m2 in month_names:
                dt = ET.localize(datetime(year, month_names.index(m2) + 1, d2, 14, 0, 0))
                rows.append((dt, "FOMC", "HIGH"))

    out = pd.DataFrame(rows, columns=["event_time_et", "event_type", "impact"])
    out = out.drop_duplicates().sort_values("event_time_et").reset_index(drop=True)
    return out


def build_calendar(start_ts: str, end_ts: str) -> pd.DataFrame:
    start = pd.to_datetime(start_ts)
    end = pd.to_datetime(end_ts)

    # Ensure tz-aware ET
    if start.tzinfo is None:
        start = start.tz_localize("US/Eastern")
    else:
        start = start.tz_convert("US/Eastern")

    if end.tzinfo is None:
        end = end.tz_localize("US/Eastern")
    else:
        end = end.tz_convert("US/Eastern")

    # BLS schedules
    bls = pd.concat([_parse_bls_schedule_year(y) for y in [2022, 2023, 2024]], ignore_index=True)

    # FOMC
    fomc = _parse_fomc_from_fed()

    cal = pd.concat([bls, fomc], ignore_index=True).drop_duplicates()
    cal = cal.sort_values("event_time_et").reset_index(drop=True)

    # Filter to your dataset span (with a little padding, optional)
    cal = cal[(cal["event_time_et"] >= start) & (cal["event_time_et"] <= end)].copy()
    return cal


if __name__ == "__main__":
    # Your dataset span (you can also parse from CSV min/max)
    start_ts = "2022-02-24 00:00:00-05:00"
    end_ts   = "2024-02-21 23:00:00-05:00"

    cal = build_calendar(start_ts, end_ts)

    # Write output
    cal.to_csv("macro_events_us.csv", index=False)
    print("Saved macro_events_us.csv with", len(cal), "events")
    print(cal.head(10))
