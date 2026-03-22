# dataset_sp500.py
#
# Adapted from the original Vola-BERT dataset (Dataset_Rates_30M) for S&P 500
# hourly E-mini futures data.
#
# Key differences from the original:
#   - Data format: single CSV with columns [Datetime, High, Low, Close, Open]
#     Datetime is already in US/Eastern timezone (no GMT conversion needed)
#   - Frequency: hourly bars (vs 30-minute in the original)
#   - Market sessions: US equity time-based (pre-market / regular / after-hours /
#     overnight) rather than geographic FX sessions (Tokyo / London / NY)
#   - Economic events: US macro calendar (FOMC, CPI, PPI, NFP) rather than
#     FXStreet per-currency events
#   - Week filter threshold: weeks with fewer than 60 rows after feature
#     engineering warmup are dropped (vs 230 in the 30-minute FX version)
#   - Technical indicator windows scaled to hourly data:
#       Bollinger / EMA / momentum window = 20h (vs 12 x 30min = 6h)
#   - Interday volatility lags: 1h, 2h, 4h, 8h, 24h (vs same-time-previous-day
#     slots used in FX version)
#   - No Volume column in this dataset; removed from feature list
#   - Target variable: r_t = ln(H_t / L_t), the log high-low range,
#     which is proportional to the Parkinson (1980) volatility estimator

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from src.utils import StandardScaler


# Token vocabularies

# Market session: reflects US equity market structure
#   0 = overnight/closed  (20:00 - 04:00 ET, and all Sunday bars)
#   1 = pre_market        (04:00 - 09:30 ET)
#   2 = regular           (09:30 - 16:00 ET)
#   3 = after_hours       (16:00 - 20:00 ET)
#
# Event type: US macro events that drive equity volatility
#   0 = NONE, 1 = CPI, 2 = PPI, 3 = NFP, 4 = FOMC
#
# Event impact: severity of the event
#   0 = NONE, 1 = MEDIUM, 2 = HIGH

TOKEN_MAPPINGS = {
    "market_session": {
        "overnight": 0,
        "pre_market": 1,
        "regular":    2,
        "after_hours": 3,
    },
    "event_type": {
        "NONE": 0,
        "CPI":  1,
        "PPI":  2,
        "NFP":  3,
        "FOMC": 4,
    },
    "event_impact": {
        "NONE":   0,
        "MEDIUM": 1,
        "HIGH":   2,
    },
}

# Vocabulary sizes — pass this dict to EquityBERT as semantic_tokens
SEMANTIC_TOKEN_VOCAB = {
    "market_session": 4,
    "event_type":     5,
    "event_impact":   3,
}


# Helper: US equity session label

def session_label(dt):
    """
    Classifies a US/Eastern timestamp into one of four equity market sessions.

    Arguments:
        dt: a timezone-aware pandas Timestamp in America/New_York

    Returns:
        str: one of 'overnight', 'pre_market', 'regular', 'after_hours'

    Session boundaries (ET):
        pre_market  : 04:00 -- 09:29
        regular     : 09:30 -- 15:59  (NYSE core session)
        after_hours : 16:00 -- 19:59
        overnight   : 20:00 -- 03:59  and all Sunday bars

    Improvement over original:
        The original Vola-BERT used geographic FX sessions (Tokyo/London/NY
        overlaps). These have no meaning for US equity futures. This function
        replaces them with session boundaries that reflect actual US equity
        market microstructure — liquidity, institutional flow, and earnings
        announcement timing all vary materially across these four regimes.
    """
    # Sunday bars are always overnight (low-liquidity futures continuation)
    if dt.dayofweek == 6:
        return "overnight"

    h, m = dt.hour, dt.minute
    # Convert to total minutes for cleaner boundary checks
    mins = h * 60 + m

    if 4 * 60 <= mins < 9 * 60 + 30:
        return "pre_market"
    elif 9 * 60 + 30 <= mins < 16 * 60:
        return "regular"
    elif 16 * 60 <= mins < 20 * 60:
        return "after_hours"
    else:
        return "overnight"


# Helper: RSI (unchanged from original)

def calculate_rsi(prices, period=14):
    """
    Calculates RSI for a given price series.

    Arguments:
        prices (pd.Series): closing prices or log returns
        period (int): lookback period (default 14)

    Returns:
        pd.Series: RSI values
    """
    delta = prices.diff().dropna()
    up   = delta.clip(lower=0)
    down = delta.clip(upper=0, lower=None)
    ema_up   = up.ewm(alpha=1 / period, min_periods=period).mean()
    ema_down = down.abs().ewm(alpha=1 / period, min_periods=period).mean()
    rs  = ema_up / ema_down
    rsi = 100 - 100 / (1 + rs)
    return rsi


# Main dataset class
class Dataset_SP500_1H(Dataset):
    """
    PyTorch dataset for S&P 500 E-mini futures hourly volatility forecasting.

    Adapted from Dataset_Rates_30M (Vola-BERT) for the following changes:
        - Hourly ES futures data instead of 30-minute FX data
        - US equity session tokens instead of FX geographic session tokens
        - US macro event calendar (FOMC/CPI/PPI/NFP) instead of FXStreet events
        - Scaled technical indicator windows for hourly frequency
        - Minimum week size filter of 60 rows (vs 230 for 30-minute data)
        - No Volume feature (not present in this dataset)

    Each sample provides:
        x : (num_features, seq_len) tensor of numerical features
        tokens : dict with 'market_session', 'event_type', 'event_impact' scalars
        y : (1, pred_len) tensor of future log high-low range values
    """

    # Names of the technical indicator columns computed per week
    TECH_INDICATORS = [
        "middle_band", "upper_band", "lower_band",
        "momentum", "acceleration",
        "ema", "rsi",
    ]

    # Names of the lagged log-range columns
    # Improvement: lags chosen to capture short-term clustering (1h, 2h),
    # medium-term (4h, 8h), and intraday cyclicality (24h = same hour yesterday)
    INTERDAY_VOLAS = [f"prev_r-{lag}h" for lag in [1, 2, 4, 8, 24]]

    def __init__(
        self,
        data_path,
        events_df,
        flag="train",
        size=None,
        scale=True,
        use_technical=True,
        use_events=True,
        use_interday=True,
        use_explainable=True,
        fine_tuning_pct=None,
    ):
        """
        Arguments:
            data_path (str)        : path to sp500_data.csv
            events_df (pd.DataFrame): macro event calendar with columns
                                      ['datetime', 'event_type', 'impact']
                                      datetime must be timezone-aware (ET)
            flag (str)             : 'train', 'val', or 'test'
            size (tuple)           : (seq_len, pred_len); defaults to (48, 12)
            scale (bool)           : standardise features using training stats
            use_technical (bool)   : include Bollinger/EMA/RSI/momentum features
            use_events (bool)      : include hours-to-next-event numeric feature
            use_interday (bool)    : include lagged log-range features
            use_explainable (bool) : include semantic tokens in output
            fine_tuning_pct (float): fraction of training data to use (data-scarce
                                     experiments); None = use all training data
        """
        if size is None:
            self.seq_len  = 48   # 48h lookback (~2 trading days of 24h futures)
            self.pred_len = 12   # 12h forecast horizon
        else:
            self.seq_len, self.pred_len = size

        assert flag in ("train", "val", "test")
        self.set_type = {"train": 0, "val": 1, "test": 2}[flag]

        self.data_path       = data_path
        self.events_df       = events_df
        self.scale           = scale
        self.use_technical   = use_technical
        self.use_events      = use_events
        self.use_interday    = use_interday
        self.use_explainable = use_explainable
        self.fine_tuning_pct = fine_tuning_pct

        if flag != "train" and fine_tuning_pct is not None:
            print("Warning: fine_tuning_pct is only applied to the training split.")

        self.__read_data__()

    # ------------------------------------------------------------------
    def __read_data__(self):
        """
        Loads and preprocesses the S&P 500 CSV into per-week tensors.

        Changes from original Dataset_Rates_30M.__read_data__:
            - Parses Datetime column already in ET (no GMT->London/NY conversion)
            - Week filter threshold = 60 (not 230) to match hourly data density
            - Technical windows scaled to hourly: T=20 (not 12)
            - Lagged features are simple row-shifts (prev_r-1h = r_{t-1}, etc.)
            - Event lookup uses the supplied events_df calendar
            - Session labels computed via session_label() for US equity markets
        """
        self.scaler = StandardScaler()

        # ---- Load raw data ------------------------------------------------
        df_raw = pd.read_csv(self.data_path)

        # Datetime is stored with ET offset; parse and keep timezone
        df_raw["Datetime"] = pd.to_datetime(df_raw["Datetime"], utc=True).dt.tz_convert(
            "America/New_York"
        )
        df_raw = df_raw.sort_values("Datetime").reset_index(drop=True)

        # ---- Build event lookup: for each timestamp, nearest future event ---
        # Improvement: original used pre-flagged CSV columns per currency pair.
        # Here we build the lookup dynamically from the events_df calendar,
        # which was scraped from BLS / Federal Reserve schedules.
        events_sorted = self.events_df.sort_values("datetime").reset_index(drop=True)

        def get_event_info(ts):
            """Return (event_type, impact, hours_to_event) for timestamp ts."""
            future = events_sorted[events_sorted["datetime"] >= ts]
            if future.empty:
                return "NONE", "NONE", 999.0
            next_event = future.iloc[0]
            hours_to   = (next_event["datetime"] - ts).total_seconds() / 3600.0
            return next_event["event_type"], next_event["impact"], hours_to

        # ---- Group by ISO week and build per-week feature matrices ----------
        df_raw["iso_year"] = df_raw["Datetime"].dt.isocalendar().year.astype(int)
        df_raw["iso_week"] = df_raw["Datetime"].dt.isocalendar().week.astype(int)
        df_raw["week_key"] = (
            df_raw["iso_year"].astype(str)
            + "-W"
            + df_raw["iso_week"].astype(str).str.zfill(2)
        )

        # Minimum week size after warmup must allow at least one sample
        # warmup  ~20 rows (rolling window of 20 for Bollinger/EMA)
        # minimum ~20 + seq_len + pred_len = 20 + 48 + 12 = 80
        # We use 60 as a soft floor (some warmup rows still produce valid lags)
        MIN_WEEK_ROWS = 60

        df_data     = []   # list of feature DataFrames, one per valid week
        raw_df_data = []   # list of raw DataFrames (for token lookup)

        for week_key, week_data in df_raw.groupby("week_key"):

            if len(week_data) < MIN_WEEK_ROWS:
                # Drop weeks that are too short after filtering (holidays, etc.)
                continue

            week_data = week_data.copy().reset_index(drop=True)

            # ---- Target variable -----------------------------------------
            # r_t = ln(H_t / L_t): log high-low range
            # Proportional to Parkinson (1980) volatility estimator.
            # Using the raw log range (not scaled by 1/sqrt(4*ln2)) for exact
            # consistency with the Vola-BERT codebase.
            week_data["r"] = np.log(week_data["High"] / week_data["Low"])

            # ---- Log return (input feature, not target) -------------------
            week_data["log_return"] = np.log(
                week_data["Close"] / week_data["Close"].shift(1)
            )

            # ---- Technical indicators (all computed on log_return) --------
            # Window T=20h chosen to match ~1 trading day of regular-session
            # bars. Original used T=12 (= 6h of 30-minute bars).
            T = 20
            D = 2

            week_data["middle_band"] = week_data["log_return"].rolling(window=T).mean()
            rolling_std              = week_data["log_return"].rolling(window=T).std()
            week_data["upper_band"]  = week_data["middle_band"] + D * rolling_std
            week_data["lower_band"]  = week_data["middle_band"] - D * rolling_std

            # Momentum and acceleration (20h lookback)
            week_data["momentum"]     = (
                week_data["log_return"] - week_data["log_return"].shift(T)
            )
            week_data["acceleration"] = (
                week_data["momentum"] - week_data["momentum"].shift(T)
            )

            # EMA and RSI
            week_data["ema"] = week_data["log_return"].ewm(span=T, adjust=False).mean()
            week_data["rsi"] = calculate_rsi(week_data["log_return"], period=14)

            # ---- Lagged log-range features --------------------------------
            # Improvement: captures volatility clustering at multiple horizons.
            # Original used same-time-previous-day slots; here we use simple
            # row-shifts which are equivalent for evenly-spaced hourly data.
            for lag in [1, 2, 4, 8, 24]:
                week_data[f"prev_r-{lag}h"] = week_data["r"].shift(lag)

            # ---- Economic event features ----------------------------------
            if self.use_events:
                event_types   = []
                event_impacts = []
                hours_to_next = []
                for ts in week_data["Datetime"]:
                    etype, impact, h_to = get_event_info(ts)
                    event_types.append(etype)
                    event_impacts.append(impact)
                    hours_to_next.append(h_to)
                week_data["event_type_raw"]   = event_types
                week_data["event_impact_raw"] = event_impacts
                week_data["hours_to_event"]   = hours_to_next

            # ---- Session label (for semantic token lookup) ----------------
            if self.use_explainable:
                week_data["market_session"] = week_data["Datetime"].apply(
                    session_label
                )

            # ---- Drop NaN rows (warmup period for rolling indicators) -----
            week_data = week_data.dropna().reset_index(drop=True)

            if len(week_data) < (self.seq_len + self.pred_len):
                # After warmup, not enough rows for even one sample — skip
                continue

            # ---- Build feature matrix ------------------------------------
            used_features = []

            if self.use_technical:
                used_features += self.TECH_INDICATORS + ["log_return"]

            if self.use_events:
                used_features += ["hours_to_event"]

            if self.use_interday:
                used_features += self.INTERDAY_VOLAS

            # Target is always last column
            used_features.append("r")

            raw_df_data.append(week_data)
            df_data.append(week_data[used_features])

        # ---- Temporal train / val / test split ---------------------------
        # Identical split logic to original (70 / 15 / 15 by week count).
        train_start = 0
        if self.fine_tuning_pct is not None and self.fine_tuning_pct < 1.0:
            # Data-scarce experiment: use only the most recent fraction of
            # the training partition (matches original fine_tuning_pct logic)
            train_start = int(
                0.7 * (1 - self.fine_tuning_pct - 0.001) * len(df_data)
            )

        val_start  = int(0.70 * len(df_data))
        test_start = int(0.85 * len(df_data))
        borders    = [train_start, val_start, test_start, len(df_data)]

        # ---- Fit scaler on training data only ----------------------------
        if self.scale:
            train_frames = [
                df_data[i] for i in range(train_start, val_start)
            ]
            train_concat = pd.concat(train_frames).values
            self.scaler.fit(train_concat)

        # ---- Store split-specific weeks ----------------------------------
        lo, hi = borders[self.set_type], borders[self.set_type + 1]

        self.data     = []
        self.raw_data = []

        for i in range(lo, hi):
            week_values = df_data[i].values
            if self.scale:
                week_values = self.scaler.transform(week_values)
            self.data.append(week_values)
            if self.use_explainable:
                self.raw_data.append(raw_df_data[i])

        # ---- Index helpers (unchanged from original) ----------------------
        self.week_lens = [len(w) for w in self.data]
        self.data_len  = [
            max(0, wl - self.seq_len - self.pred_len + 1)
            for wl in self.week_lens
        ]
        self.cumsum  = np.cumsum(self.data_len)
        self.tot_len = sum(self.data_len)

        # Store num_series for model construction
        # = number of feature columns excluding the target
        self.num_series = df_data[0].shape[1] - 1  # all columns except 'r'

    # ------------------------------------------------------------------
    def __len__(self):
        return self.tot_len

    # ------------------------------------------------------------------
    def _find_week_index(self, index):
        """Binary search: find which week contains sample at global index."""
        l, r = 0, len(self.cumsum) - 1
        while l <= r:
            mid = (l + r) // 2
            if index >= self.cumsum[mid]:
                l = mid + 1
            else:
                r = mid - 1
        return l

    # ------------------------------------------------------------------
    def __getitem__(self, index):
        """
        Returns one (x, tokens), y sample.

        x shape     : (num_series, seq_len)  — numerical features
        tokens      : dict of scalar tensors (only if use_explainable=True)
        y shape     : (1, pred_len)          — future log high-low range

        Token lookup change from original:
            Original read FXStreet HIGH/MEDIUM columns per currency pair.
            Here we read the pre-computed event_type_raw and event_impact_raw
            columns from the raw_data DataFrame, then map to integer indices
            using TOKEN_MAPPINGS.
        """
        week_idx = self._find_week_index(index)
        day_idx  = index - (self.cumsum[week_idx - 1] if week_idx > 0 else 0)

        s_begin = day_idx
        s_end   = s_begin + self.seq_len
        r_begin = s_end
        r_end   = r_begin + self.pred_len

        # Numerical features: all columns except last (target 'r')
        seq_x = self.data[week_idx][s_begin:s_end, :-1]   # (seq_len, num_series)
        # Target: last column only, future window
        seq_y = self.data[week_idx][r_begin:r_end, -1:]   # (pred_len, 1)

        x = torch.tensor(seq_x, dtype=torch.float).transpose(1, 0)  # (num_series, seq_len)
        y = torch.tensor(seq_y, dtype=torch.float).transpose(1, 0)  # (1, pred_len)

        if self.use_explainable:
            # Token lookup: use the first timestep of the prediction window
            next_row = self.raw_data[week_idx].iloc[r_begin]

            # Market session token
            session_str = next_row["market_session"]
            session_tok = torch.tensor(
                TOKEN_MAPPINGS["market_session"][session_str], dtype=torch.long
            )

            # Event type token
            event_type_str = next_row.get("event_type_raw", "NONE")
            if event_type_str not in TOKEN_MAPPINGS["event_type"]:
                event_type_str = "NONE"
            event_type_tok = torch.tensor(
                TOKEN_MAPPINGS["event_type"][event_type_str], dtype=torch.long
            )

            # Event impact token
            event_impact_str = next_row.get("event_impact_raw", "NONE")
            if event_impact_str not in TOKEN_MAPPINGS["event_impact"]:
                event_impact_str = "NONE"
            event_impact_tok = torch.tensor(
                TOKEN_MAPPINGS["event_impact"][event_impact_str], dtype=torch.long
            )

            tokens = {
                "market_session": session_tok,
                "event_type":     event_type_tok,
                "event_impact":   event_impact_tok,
            }
            return (x, tokens), y

        return x, y

    # ------------------------------------------------------------------
    def inverse_transform(self, data):
        """Re-scales predictions back to original log-range scale."""
        return self.scaler.inverse_transform(data)