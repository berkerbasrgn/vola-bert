# Modified dataset.py for S&P 500 hourly data
# Adapted from original Vola-BERT FX implementation
# Key changes: Market sessions, volatility calculation, technical indicators

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from datetime import time
from io import StringIO

# ============================================================================
# CHANGE #1: Token Mappings for S&P 500
# ============================================================================
# Original FX had: London, NY, Both sessions
# S&P 500 has: Pre-market, Regular hours, After-hours
# Economic events simplified: we'll use a placeholder system

TOKEN_MAPPINGS = {
    "event_type": {"NONE": 0, "CPI": 1, "PPI": 2, "NFP": 3, "FOMC": 4},
    "event_impact": {"NONE": 0, "MEDIUM": 1, "HIGH": 2},
    "session": {
        "closed": 0,
        "pre_market": 1,
        "regular": 2,
        "after_hours": 3
    }
}



# WHY THIS CHANGE?
# - S&P 500 has distinct trading sessions with different liquidity
# - Regular hours = highest volume, tightest spreads
# - Pre/after hours = lower liquidity, wider spreads, more volatility
# - Model needs to learn these regime differences


def load_macro_calendar(csv_path: str) -> pd.DataFrame:
    cal = pd.read_csv(csv_path)
    cal["event_time_et"] = pd.to_datetime(cal["event_time_et"], utc=True)

    # Convert to US/Eastern timezone
    cal["event_time_et"] = cal["event_time_et"].dt.tz_convert("US/Eastern")

    cal["event_type"] = cal["event_type"].astype(str).str.upper()
    cal["impact"] = cal["impact"].astype(str).str.upper()
    cal = cal.sort_values("event_time_et").reset_index(drop=True)
    return cal


def attach_macro_features(
    bars: pd.DataFrame,
    calendar: pd.DataFrame,
    *,
    time_col: str = "datetime",
    window_hours: int = 1,
    max_hours_cap: int = 72
) -> pd.DataFrame:
    """
    For each hourly bar timestamp:
    - event_type/event_impact = closest event if within +/- window_hours else NONE
    - hours_to_next_event, hours_since_prev_event as numeric features
    """
    out = bars.sort_values(time_col).reset_index(drop=True).copy()

    next_ev = pd.merge_asof(
        out[[time_col]],
        calendar.rename(columns={"event_time_et": "next_event_time"})[["next_event_time", "event_type", "impact"]],
        left_on=time_col,
        right_on="next_event_time",
        direction="forward",
        allow_exact_matches=True
    )

    prev_ev = pd.merge_asof(
        out[[time_col]],
        calendar.rename(columns={"event_time_et": "prev_event_time"})[["prev_event_time", "event_type", "impact"]],
        left_on=time_col,
        right_on="prev_event_time",
        direction="backward",
        allow_exact_matches=True
    )

    out["hours_to_next_event"] = (
        (next_ev["next_event_time"] - out[time_col]).dt.total_seconds() / 3600.0
    )
    out["hours_since_prev_event"] = (
        (out[time_col] - prev_ev["prev_event_time"]).dt.total_seconds() / 3600.0
    )

    out["hours_to_next_event"] = out["hours_to_next_event"].clip(lower=0, upper=max_hours_cap).fillna(max_hours_cap)
    out["hours_since_prev_event"] = out["hours_since_prev_event"].clip(lower=0, upper=max_hours_cap).fillna(max_hours_cap)

    dist_next = out["hours_to_next_event"]
    dist_prev = out["hours_since_prev_event"]
    closest_is_next = dist_next <= dist_prev

    cand_type = np.where(closest_is_next, next_ev["event_type"], prev_ev["event_type"])
    cand_imp  = np.where(closest_is_next, next_ev["impact"], prev_ev["impact"])
    cand_dist = np.minimum(dist_next, dist_prev)

    in_window = cand_dist <= float(window_hours)

    out["event_type"] = np.where(in_window, cand_type, "NONE")
    out["event_impact"] = np.where(in_window, cand_imp, "NONE")

    out["event_type"] = pd.Series(out["event_type"]).astype(str).str.upper()
    out["event_impact"] = pd.Series(out["event_impact"]).astype(str).str.upper()

    return out

# ============================================================================
# CHANGE #2: RSI Calculation ( SAME,  still useful for S&P 500)
# ============================================================================
def calculate_rsi(prices, period=14):
    """
    RSI is asset-class agnostic - works for FX, stocks, crypto
    Measures overbought/oversold conditions
    """
    delta = prices.diff()
    up = delta.clip(lower=0)
    down = delta.clip(upper=0).abs()
    
    ema_up = up.ewm(alpha=1/period, min_periods=period).mean()
    ema_down = down.ewm(alpha=1/period, min_periods=period).mean()
    
    rs = ema_up / ema_down
    rsi = 100 - 100 / (1 + rs)
    
    return rsi


# ============================================================================
# CHANGE #3: Session Classification for S&P 500
# ============================================================================
def session_label_sp500(row):
    """
    Determines which S&P 500 trading session a timestamp belongs to.
    
    CRITICAL DIFFERENCE FROM FX:
    - FX: Sessions based on geographic overlap (Tokyo, London, NY)
    - S&P 500: Sessions based on US market hours
    
    Arguments:
        row: DataFrame row with 'datetime' column (timezone-aware)
    
    Returns:
        str: Session name from TOKEN_MAPPINGS["session"]
    """
    dt = row['datetime']
    hour = dt.hour
    minute = dt.minute
    weekday = dt.weekday()  # 0=Monday, 6=Sunday
    
    # Check if weekend (market closed)
    if weekday >= 5:  # Saturday or Sunday
        return 'closed'
    
    # Convert to time object for comparison
    current_time = time(hour, minute)
    
    # Define session boundaries (ET timezone)
    pre_market_start = time(4, 0)    # 4:00 AM
    regular_start = time(9, 30)      # 9:30 AM
    regular_end = time(16, 0)        # 4:00 PM
    after_hours_end = time(20, 0)    # 8:00 PM
    
    # Classify session
    if pre_market_start <= current_time < regular_start:
        return 'pre_market'
    elif regular_start <= current_time < regular_end:
        return 'regular'
    elif regular_end <= current_time < after_hours_end:
        return 'after_hours'
    else:
        return 'closed'

# "Session tokens provide temporal context that helps the model understand
#  volatility regimes. Regular hours typically show mean-reverting behavior,
#  while after-hours can exhibit momentum due to lower liquidity."


# MAIN DATASET CLASS - Modified for S&P 500
class Dataset_SP500_Hourly(Dataset):
    """
    PyTorch Dataset for S&P 500 hourly volatility forecasting.
    
    KEY ADAPTATIONS FROM FX VERSION:
    1. Hourly frequency (vs 30-min) - fewer data points per day
    2. Market hours awareness - gaps during closed periods
    3. Weekly grouping maintained - prevents weekend leakage
    4. Volatility calculation - Parkinson estimator (same as FX)
    5. Technical indicators - adapted for hourly timeframe
    
    METHODOLOGY EXPLANATION:
    - We use a sliding window approach: look back L hours, predict Y hours ahead
    - Each sample is independent (no overlap issues due to weekly splits)
    - Semantic tokens (session, event) added as auxiliary features
    """
    
    def __init__(
        self,
        root_path,
        flag="train",
        size=None,
        features="MS",
        target="vola",
        scale=True,
        inverse=False,
        use_technical=True,
        use_events=True,  # CHANGED: Default False (no event data yet)
        # in the original VOLABERT: use_events TRUE  whether to include macroeconomic event indicators in the input time series

        fine_tuning_pct=None,
        use_explainable=True
    ):
        """
        Arguments:
            root_path (str): Path to folder containing 'sp_500.csv'
            flag (str): 'train', 'val', or 'test'
            size (tuple): (seq_len, pred_len) - lookback and forecast horizons
            features (str): 'S' (univariate) or 'MS' (multivariate)
            target (str): Target variable name (default: 'vola')
            scale (bool): Whether to standardize features
            use_technical (bool): Include RSI, Bollinger Bands, etc.
            use_events (bool): Include economic event indicators
            use_explainable (bool): Include semantic tokens
        """
        
        if size is None:
            self.seq_len = 48   # CHANGED: 48 hours = 2 days (vs 48 hours for 30-min)
            self.pred_len = 12   # CHANGED: 12 hours = 0.5 days ahead
        else:
            self.seq_len = size[0]
            self.pred_len = size[1]
        
        assert flag in ["train", "test", "val"]
        type_map = {"train": 0, "val": 1, "test": 2}
        self.set_type = type_map[flag]
        
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.use_explainable = use_explainable
        
        self.root_path = root_path
        self.data_path = "sp500_data.csv"  
        
        self.use_technical = use_technical
        self.use_events = use_events
        self.fine_tuning_pct = fine_tuning_pct
        
        if flag != "train" and self.fine_tuning_pct is not None:
            print("Warning: fine tuning percentage specified for non-training dataset")
        
        self.__read_data__()
    
    
    def __read_data__(self):
        """
        This is where most changes happen.
        
        WHAT THIS METHOD DOES:
        1. Loads S&P 500 CSV
        2. Calculates target variable (volatility)
        3. Engineers features (technical indicators)
        4. Groups by week (prevents weekend leakage)
        5. Splits into train/val/test
        6. Standardizes features
        
        CHANGES FROM ORIGINAL:
        - Different datetime parsing
        - S&P 500 specific session logic
        - No pre-existing event columns
        - Hourly timeframe for indicators
        """

        from utils import StandardScaler  # SAME AS ORIGINAL
        self.scaler = StandardScaler()
        
        # ========== STEP 1: Load Data ==========
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))
        print(f"Loaded {len(df_raw)} rows from {self.data_path}")
        # CHANGE: Parse datetime with timezone awareness
        df_raw['datetime'] = pd.to_datetime(df_raw['Datetime'], utc=True)
        # Load macro calendar once
        self.macro_calendar = None
        if self.use_events:
            events_path = os.path.join(self.root_path, "macro_events_us.csv")
            if os.path.exists(events_path):
                self.macro_calendar = load_macro_calendar(events_path)
                print(f"Loaded macro calendar with {len(self.macro_calendar)} events")
            else:
                print("Macro events CSV not found; proceeding without event features")
                self.use_events = False

        # CRITICAL: Ensure timezone is US Eastern (S&P 500 native timezone)
        # Convert from UTC to US/Eastern
        df_raw['datetime'] = df_raw['datetime'].dt.tz_convert('US/Eastern')
        
        # WHY TIMEZONE MATTERS:
        # - Session classification depends on US market hours
        # - Economic events are released at specific ET times
        # - I handle timezone consistency: "All timestamps normalized to US/Eastern for S&P 500"
    
        
        
        # ========== STEP 2: Add Week Numbers (SAME LOGIC AS FX) ==========
        # Group by ISO week to prevent weekend data leakage
        df_raw['week_num'] = df_raw['datetime'].dt.isocalendar().week
        df_raw['year'] = df_raw['datetime'].dt.year
        df_raw['week_id'] = df_raw['year'].astype(str) + '_' + df_raw['week_num'].astype(str)
        print(f"total unique weeks: {df_raw['week_id'].nunique()}")
        # WHY WEEKLY GROUPING?
        # - Markets are closed weekends
        # - Monday open price often gaps from Friday close
        # - Without weekly splits, model could learn spurious patterns across gaps
        # - Each week is treated as a continuous sequence
        
        
        # ========== STEP 3: Feature Engineering ==========
        df_data = []
        raw_df_data = []
        df_week_groups = df_raw.groupby("week_id", sort=False)
        skipped_weeks = 0
        skipped_reasons = {"too_short_initial": 0, "too_short_after_dropna": 0}
        for week_id, week_data in df_week_groups:
            week_len_initial = len(week_data)
            
            # CHANGE: Filter out weeks with too few data points
            # S&P 500 has ~6.5 hours/day regular hours = ~33 hours/week
            # With extended hours: ~50 hours/week
            if len(week_data) < 30:
                # Skip weeks with holidays or missing data
                skipped_weeks += 1
                skipped_reasons["too_short_initial"] += 1
                continue
            
            week_data = week_data.sort_values('datetime').reset_index(drop=True)
            if self.use_events and self.macro_calendar is not None:
                week_data = attach_macro_features(
                    week_data,
                    self.macro_calendar,
                    time_col="datetime",
                    window_hours=1,   # catches 08:30 via 08:00 & 09:00 bars
                    max_hours_cap=72
                )
            else:
                week_data["event_type"] = "NONE"
                week_data["event_impact"] = "NONE"
                week_data["hours_to_next_event"] = 72.0
                week_data["hours_since_prev_event"] = 72.0

            
            # ========== CALCULATE RETURNS ==========
            # SAME AS FX
            week_data["log_return"] = np.log(week_data["Close"] / week_data["Close"].shift(1))
            week_data["return"] = week_data["Close"] / week_data["Close"].shift(1) - 1
            
            
            # ========== CALCULATE VOLATILITY (TARGET VARIABLE) ==========
            # CRITICAL: Using Parkinson's volatility estimator
            week_data["vola"] = np.log(week_data["High"] / week_data["Low"])
            
            #  This is the SAME metric as the original Vola-BERT paper for
            #  consistency in methodology validation."
            
            
            # ========== TECHNICAL INDICATORS ==========
            # CHANGED: Adapted for hourly frequency
            
            self.TECH_INDICATORS = [
                "middle_band", "upper_band", "lower_band",
                "momentum", "acceleration", "ema", "rsi"
            ]
            
            # Bollinger Bands (volatility bands)
            T = 20  # CHANGED: 20 hours lookback (vs 12 for 30-min)
            D = 2   # Standard deviations for bands
            
            week_data["middle_band"] = week_data["log_return"].rolling(window=T).mean()
            rolling_std = week_data['log_return'].rolling(window=T).std()
            week_data['upper_band'] = week_data['middle_band'] + D * rolling_std
            week_data['lower_band'] = week_data['middle_band'] - D * rolling_std

            # "Measure price deviation from mean. When price touches
            #          upper band → overbought → potential mean reversion.
            #          Provides volatility regime context to the model."
            
            
            # Momentum and Acceleration
            momentum_lookback = 20  # CHANGED: 20 hours (vs 12)
            week_data['momentum'] = week_data['log_return'] - week_data['log_return'].shift(momentum_lookback)
            week_data['acceleration'] = week_data['momentum'] - week_data['momentum'].shift(momentum_lookback)
            
            # "Momentum = velocity of price change (first derivative)
            #          Acceleration = rate of momentum change (second derivative)
            #          Like physics: position → velocity → acceleration"
            
            
            # Exponential Moving Average (EMA)
            week_data['ema'] = week_data['log_return'].ewm(span=T, adjust=False).mean()

            # "EMA weights recent data more heavily using exponential decay.
            #          More responsive to recent price action than simple MA.
            #          α = 2/(span+1), gives half-life of span/2 periods."
            
            
            # Relative Strength Index (RSI)
            RSI_n = 14
            week_data["rsi"] = calculate_rsi(week_data["log_return"], RSI_n)
            
            
            # ========== ECONOMIC EVENTS ==========
            # CHANGE: S&P 500 doesn't have built-in event data
            # I'll create placeholder columns for now
            
            self.ECONOMIC_EVENTS = ["HIGH-EVENT", "MEDIUM-EVENT", "LOW-EVENT"]
            
            if self.use_events:
                # PLACEHOLDER: In my real implementation, I'd merge with:
                # - FOMC meeting dates
                # - Jobs report releases (1st Friday each month)
                # - CPI/PPI announcements
                # - Corporate earnings calendar
                
                # For now, mark all as "no event"
                week_data["HIGH-EVENT"] = 0
                week_data["MEDIUM-EVENT"] = 0
                week_data["LOW-EVENT"] = 0
                
                # TODO: I can later add:
                # if week_data['datetime'].dt.day == 1:  # Example: 1st of month
                #     week_data.loc[week_data['datetime'].dt.hour == 8, "HIGH-EVENT"] = 1
            
            
            # ========== INTER-PERIOD VOLATILITY ==========
            # CHANGE: Previous day's volatility instead of "interday"
            # For hourly data, I look at previous hours' volatility
            
            self.PREV_VOLAS = [f"prev_vola_{i}h" for i in [1, 2, 4, 8, 24]]
            
            for i, lag in enumerate([1, 2, 4, 8, 24]):
                week_data[f"prev_vola_{lag}h"] = week_data["vola"].shift(lag)
            
            # Why include lagged volatility?
            # "Volatility exhibits autocorrelation and clustering.
            #  Mandelbrot (1963): 'Large changes tend to be followed by
            #  large changes'. Including lags captures this persistence."


            # ========== DROP MISSING VALUES ==========
            week_data = week_data.dropna()
            week_len_after_dropna = len(week_data)
            
            if len(week_data) < self.seq_len + self.pred_len:
                skipped_weeks += 1
                skipped_reasons["too_short_after_dropna"] += 1
                continue  # Skip weeks with insufficient data after cleaning
            
            
            # ========== SELECT FEATURES ==========
            self.future_feature_index = 0
            
            if self.features == "S":
                # Univariate: only volatility
                raw_week_data = week_data.copy()
                week_data = week_data[[self.target]]
                
            elif self.features == "MS":
                 # Multivariate: volatility + technical indicators + events
                used_features = []
                if self.use_technical:
                    used_features += self.TECH_INDICATORS + ["log_return"]
                    self.future_feature_index += len(self.TECH_INDICATORS + ["log_return"])
                if self.use_events:
                    used_features += ["hours_to_next_event", "hours_since_prev_event"]
# add lagged volatility
                used_features += self.PREV_VOLAS
                used_features.append(self.target)
                
                
                raw_week_data = week_data.copy()
                week_data = week_data[used_features]
            
            df_data.append(week_data)
            raw_df_data.append(raw_week_data)
        print(f"Skipped {skipped_weeks} weeks :")
        print(f"Too short initially: {skipped_reasons['too_short_initial']}")
        print(f"Too short after dropna (< {self.seq_len + self.pred_len} bars): {skipped_reasons['too_short_after_dropna']}")

        print(f"Valid weeks: {len(df_data)}")
        
        
        # ========== STEP 4: Add Session Labels ==========
        if self.use_explainable:
            for i in range(len(raw_df_data)):
                cur_df = raw_df_data[i]
                cur_df["session"] = cur_df.apply(session_label_sp500, axis=1)
                
                # For events, I'll use a simple heuristic:
                # Mark 8:30 AM ET as potential event time (jobs, CPI, etc.)
                cur_df["event_impact"] = "NONE"
                
                # Example: Mark first Friday of month at 8:30 AM as HIGH
                is_first_friday = (cur_df['datetime'].dt.day <= 7) & \
                                  (cur_df['datetime'].dt.weekday == 4)
                is_830am = (cur_df['datetime'].dt.hour == 8) & \
                           (cur_df['datetime'].dt.minute == 30)
                
                cur_df.loc[is_first_friday & is_830am, "event_impact"] = "HIGH"
        
        
        # ========== STEP 5: Train/Val/Test Split ==========
        train_start_week = 0
        
        if self.fine_tuning_pct is not None and self.fine_tuning_pct < 1:
            train_start_week = int(0.7 * (1 - self.fine_tuning_pct - 0.001) * len(df_data))
        
        val_start_week = int(0.7 * len(df_data))
        test_start_week = int(0.85 * len(df_data))
        borders = [train_start_week, val_start_week, test_start_week, len(df_data)]
                
        
        # ========== STEP 6: Standardization ==========
        if self.scale:
            if borders[1] <= borders[0]:
                raise ValueError(f"Invalid split : train_start={borders[0]}, val_start={borders[1]}")
            train_target = pd.concat([df_data[i] for i in range(train_start_week, val_start_week)]).values
            self.train_target = train_target
            self.scaler.fit(train_target)
            
            # important!!!: Only fit on training data to prevent data leakage
        
        self.data = []
        if self.use_explainable:
            self.raw_data = []
        
        for i in range(borders[self.set_type], borders[self.set_type+1]):
            week_data = df_data[i].values
            
            if self.scale:
                week_data = self.scaler.transform(week_data)
            
            self.data.append(week_data)
            
            if self.use_explainable:
                self.raw_data.append(raw_df_data[i])
        
        self.week_lens = [len(week_data) for week_data in self.data]
        self.data_len = [(week_len - self.seq_len - self.pred_len + 1) for week_len in self.week_lens]
        self.cumsum = np.cumsum(self.data_len)
        self.tot_len = sum(self.data_len)
        flag_name = ["train", "val", "test"][self.set_type]
        print(f"Dataset loaded: {self.tot_len} samples ({flag_name} set)")
        print(f"  Weeks: {len(self.data)}")
        if len(self.data) > 0:
            print(f"  Features: {self.data[0].shape[1]}")
    
    
    # ========== SAME AS ORIGINAL ==========
    def __len__(self):
        return self.tot_len
    
    
    def _find_week_index(self, index):
        """Binary search to find which week an index belongs to."""
        l = 0
        r = len(self.cumsum)
        while l <= r:
            mid = (l + r) // 2
            if index >= self.cumsum[mid]:
                l = mid + 1
            else:
                r = mid - 1
        return l
    
    
    def __getitem__(self, index):
        """
        Returns a single training sample.
        
        METHODOLOGY:
        - Input: (numerical_features, semantic_tokens)
        - Output: target_volatility
        
        Why return tuples instead of just tensors?
        "The model needs both continuous features (OHLC, indicators)
                 and discrete tokens (session, events). This dual-input design
                 enables semantic conditioning - the model learns different
                 volatility dynamics for different market regimes."
        """
        
        week_index = self._find_week_index(index)
        
        if week_index > 0:
            day_index = index - self.cumsum[week_index-1]
        else:
            day_index = index
        
        s_begin = day_index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len
        
        # Extract sequences
        seq_x = self.data[week_index][s_begin:s_end]  # (seq_len, n_features)
        seq_y = self.data[week_index][r_begin:r_end][:, -1:]  # (pred_len, 1)
        
        
        if self.use_explainable:
            next_tp = self.raw_data[week_index].iloc[r_begin]

            # Session token 
            session = torch.tensor(
                TOKEN_MAPPINGS["session"][next_tp["session"]],
                dtype=torch.long
            )

            # NEW: Event TYPE token
            event_type_str = next_tp.get("event_type", "NONE")
            event_type = torch.tensor(
                TOKEN_MAPPINGS["event_type"].get(event_type_str, 0),
                dtype=torch.long
            )

            # NEW: Event IMPACT token
            event_impact_str = next_tp.get("event_impact", "NONE")
            event_impact = torch.tensor(
                TOKEN_MAPPINGS["event_impact"].get(event_impact_str, 0),
                dtype=torch.long
            )

        
        # Convert to tensors
        x = torch.tensor(seq_x, dtype=torch.float).transpose(1, 0)
        y = torch.tensor(seq_y, dtype=torch.float).transpose(1, 0)
        
        if self.use_explainable:
            return (x, {"market_session": session, "event_type": event_type, "event_impact": event_impact}), y
        else:
            return x, y
    
    
    def inverse_transform(self, data):
        """Convert standardized predictions back to original scale."""
        return self.scaler.inverse_transform(data)


# ============================================================================
# USAGE EXAMPLE
# ============================================================================
if __name__ == "__main__":
    """
    Example of how to use this dataset class.
    """
    
    # Create dataset
    dataset = Dataset_SP500_Hourly(
        root_path="./data",
        flag="train",
        size=(48, 12),  #  48 hourly bars lookback (2 days), 12 bars forecast (0.5 day)
        features="MS",  # Multivariate
        use_technical=True,
        use_explainable=True
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Get a sample
    (x, tokens), y = dataset[0]
    print(f"Input shape: {x.shape}")  # Should be (n_features, 96)
    print(f"Output shape: {y.shape}")  # Should be (1, 24)
    print(f"Session token: {tokens['market_session']}")
    print(f"Event token: {tokens['event_type']}, Impact token: {tokens['event_impact']}")