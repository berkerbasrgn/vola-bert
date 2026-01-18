"""
Dataset for S&P 500 HOURLY data with semantic conditioning for Vola-BERT
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class StandardScaler:
    """
    StandardScaler with zero std handling
    """
    def __init__(self):
        self.mean = None
        self.std = None
    
    def fit(self, data):
        self.mean = data.mean(0)
        self.std = data.std(0)
        # Avoid division by zero: any zero std gets replaced by 1.0
        self.std = np.where(self.std == 0, 1.0, self.std)
    
    def _to_torch_like(self, arr, like_tensor: torch.Tensor):
        return torch.from_numpy(arr).type_as(like_tensor).to(like_tensor.device)

    def transform(self, data):
        if self.mean is None or self.std is None:
            raise RuntimeError("You must fit the scaler before transforming data.")
        if torch.is_tensor(data):
            mean = self._to_torch_like(self.mean, data)
            std = self._to_torch_like(self.std, data)
            return (data - mean) / std
        else:
            return (data - self.mean) / self.std
    
    def inverse_transform(self, data):
        if self.mean is None or self.std is None:
            raise RuntimeError("You must fit the scaler before inverse transforming data.")
        if torch.is_tensor(data):
            mean = self._to_torch_like(self.mean, data)
            std = self._to_torch_like(self.std, data)
            return (data * std) + mean
        else:
            return (data * self.std) + self.mean

def session_label_hourly(hour):
    """
    Map hour of day to session label for hourly data
    
    Market hours: 9:30 AM - 4:00 PM ET
    
    Args:
        hour: Hour of day (9-16)
    
    Returns:
        Session label: 'Early', 'Mid', 'Late'
    """
    if hour >= 9 and hour < 12:  # 9 AM - 12 PM
        return 'Early'
    elif hour >= 12 and hour < 14:  # 12 PM - 2 PM
        return 'Mid'
    elif hour >= 14 and hour <= 16:  # 2 PM - 4 PM
        return 'Late'
    else:
        return None  # Shouldn't happen with filtered data

class Dataset_SP500_Hourly(Dataset):
    """
    Dataset class for S&P 500 hourly data with semantic conditioning
    
    Adapted from Dataset_SP500_Daily for hourly frequency
    """
    
    def __init__(
        self,
        root_path,
        flag='train',
        size=(40, 5),
        features='MS',
        use_technical=True,
        use_events=True,
        use_interday=True,
        use_explainable=True,
        fine_tuning_pct=None,
        scaler: StandardScaler = None,
        use_volume_state: bool = False,
        volume_quantiles=(0.25, 0.75)
    ):
        """
        Args:
            root_path: where 'spy_hourly_2020_2024_vola_bert.csv' is.
            flag: 'train', 'val', or 'test'.
            size: (lookback, forecast) in hours.
            features: 'M' / 'S' style flag (kept for compatibility).
            use_technical, use_events, use_interday: feature switches.
            use_explainable: whether to return semantic tokens dict.
            fine_tuning_pct: if not None AND flag=='train', only keep last pct of training data.
            scaler: shared StandardScaler instance. If None and flag=='train', a new scaler is fitted.
            use_volume_state: if True, adds 'volume_state' semantic token.
            volume_quantiles: quantiles to define LOW / HIGH volume buckets.
        """
        # Size: (lookback, forecast)
        self.seq_len = size[0]
        self.pred_len = size[1]
        
        # Flags
        assert flag in ['train', 'val', 'test']
        self.flag = flag
        self.features = features
        self.use_technical = use_technical
        self.use_events = use_events
        self.use_interday = use_interday
        self.use_explainable = use_explainable
        self.fine_tuning_pct = fine_tuning_pct
        
        # Paths
        self.root_path = root_path
        self.scaler = scaler 
        self.use_volume_state = use_volume_state
        self.volume_quantiles = volume_quantiles
        
        # Internal state
        self.data_x = None
        self.data_y = None
        self.dates = None
        self.hours = None
        self.event_info = None
        self.volume_state = None  # only used if use_volume_state

        # Token mappings
        self.token_event = {"NONE": 0, "MEDIUM": 1, "HIGH": 2}
        self.token_session = {None: 0, "Early": 1, "Mid": 2, "Late": 3}
        self.token_volume_state = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
        
        # Load data
        self.__read_data__()
    
    def __read_data__(self):
        """
        Load and prepare hourly data
        """
        # Read CSV - adjust filename to match your output
        csv_file = 'spy_hourly_from_csv_vola_bert.csv'
        df_raw = pd.read_csv(os.path.join(self.root_path, csv_file))
        
        # Feature columns
        TECH_INDICATORS = [
            'bb_pct', 'bb_width', 'momentum', 'acceleration', 
            'ema', 'rsi', 'volume_ma_ratio'
        ]
        
        ECONOMIC_EVENTS = [
            'event_fomc', 'event_cpi', 'event_pce', 
            'event_payroll', 
        ]
        
        INTERDAY_VOLAS = [
            'prev_vola-1', 'prev_vola-2', 'prev_vola-3',
            'prev_vola-4', 'prev_vola-5'
        ]
        
        # Select features based on flags
        cols = ['log_return', 'Volume']

        if self.use_technical:
            cols += TECH_INDICATORS
        if self.use_events:
            cols += ECONOMIC_EVENTS
        if self.use_interday:
            cols += INTERDAY_VOLAS
        
        # Add target
        cols += ['vola']
        self.vola_col_index = len(cols) - 1  # Index of 'vola' in the selected columns
        cols_target = ['vola']
        

        # Ensure we have a proper datetime column called 'date'
        if 'date' in df_raw.columns:
            # This is the 'date' column from spy_hourly_from_csv_vola_bert.csv
            df_raw['date'] = pd.to_datetime(df_raw['date'], errors='coerce')
        elif 'Datetime' in df_raw.columns:
            # Fallback: original Datetime column with timezone info
            df_raw['date'] = pd.to_datetime(df_raw['Datetime'], utc=True, errors='coerce').dt.tz_convert(None)
            # Make it timezone-naive (optional but clean)
        elif 'Date' in df_raw.columns:
            df_raw['date'] = pd.to_datetime(df_raw['Date'], errors='coerce')
        else:
            raise ValueError("No suitable date column found to construct 'Week'")

        # Now 'date' is guaranteed datetime-like → .dt works
        # Ensure Week column exists
        if 'Week' not in df_raw.columns:
            df_raw['Week'] = (
                df_raw['date'].dt.isocalendar().week
                + (df_raw['date'].dt.year - df_raw['date'].dt.year.min()) * 52
            )

        # Make sure Week is integer
        df_raw['Week'] = df_raw['Week'].astype(int)

                
        # Sort by date
        df_raw['date'] = pd.to_datetime(df_raw['date'])
        df_raw = df_raw.sort_values(by='date', ascending=True)
        
        # Remove NaN rows
        df_raw = df_raw.dropna(subset=cols + cols_target)
        
        # Split by week (chronological)
        weeks = df_raw['Week'].unique()
        weeks = np.sort(weeks)
        
        n_weeks = len(weeks)
        train_weeks = int(n_weeks * 0.7)
        val_weeks = int(n_weeks * 0.15)
        
        train_week_set = weeks[:train_weeks]
        val_week_set = weeks[train_weeks:train_weeks + val_weeks]
        test_week_set = weeks[train_weeks + val_weeks:]
        
        # Split data
        if self.flag == 'train':
            df = df_raw[df_raw['Week'].isin(train_week_set)]
            
            # Fine-tuning: use only a percentage of training data
            if self.fine_tuning_pct is not None:
                n_samples = len(df)
                n_keep = int(n_samples * self.fine_tuning_pct)
                df = df.iloc[-n_keep:]  # Keep most recent
        
        elif self.flag == 'val':
            df = df_raw[df_raw['Week'].isin(val_week_set)]
        else:  # test
            df = df_raw[df_raw['Week'].isin(test_week_set)]
        
        # Reset index
        df = df.reset_index(drop=True)
        
        # Get data arrays
        df_data = df[cols]
        df_target = df[cols_target]
        
        # Fit scaler on training data only
        if self.flag == 'train' and self.scaler is None:
            self.scaler = StandardScaler()
            self.scaler.fit(df_data.values)

        self.vola_mean = float(self.scaler.mean[0])
        self.vola_std = float(self.scaler.std[0])
        # Store raw data
        self.data_x = df_data.values
        self.data_y = df_target.values
        
        # Store date and hour for session labels
        self.dates = df['date']
        self.hours = self.dates.dt.hour.values
        
        # Store event info
        self.event_info = df['event_label'].values
        
        print(f"\n{self.flag.upper()} set loaded:")
        print(f"  Samples: {len(df)}")
        print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"  Features: {len(cols)}")
        print(f"  Weeks: {len(df['Week'].unique())}")
    
    def __getitem__(self, index):
        """
        Get a sample
        
        Returns:
            If use_explainable:
                ((features, tokens_dict), target)
            Else:
                (features, target)
        """
        # Get sequence
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len
        
        # Get data
        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        
        # Scale
        seq_x_scaled = self.scaler.transform(seq_x)
        seq_y_scaled = (seq_y - self.vola_mean) / self.vola_std  # Only scale target 'vola'
        # Convert to tensors
        seq_x = torch.FloatTensor(seq_x_scaled).T  # Shape: (N, L)
        seq_y = torch.FloatTensor(seq_y_scaled).T  # Shape: (1, Y)

        # Semantic tokens
        if self.use_explainable:
            # Session: use the hour at the END of the sequence
            session_hour = self.hours[s_end - 1]
            session = session_label_hourly(session_hour)
            token_session = self.token_session[session]
            
            # Event: use the highest event in the FORECAST period
            event_labels = self.event_info[r_begin:r_end]
            if 'HIGH' in event_labels:
                event = 'HIGH'
            elif 'MEDIUM' in event_labels:
                event = 'MEDIUM'
            else:
                event = 'NONE'
            token_event = self.token_event[event]
            
            # Return with tokens
            tokens = {
                "market_session": token_session,
                "event": token_event
            }
            return (seq_x, tokens), seq_y
        else:
            return seq_x, seq_y
    
    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1