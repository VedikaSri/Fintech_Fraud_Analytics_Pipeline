"""
Fintech Fraud & Risk Analytics - Feature Engineering Pipeline
Advanced feature extraction for fraud detection model training
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import logging
import pickle
import os
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sklearn.preprocessing import RobustScaler, LabelEncoder

from scripts.load_and_validate_data import Transaction, MetadataLog

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/feature_engineering.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Advanced feature engineering for fraud detection."""
    
    # High-risk merchant categories
    HIGH_RISK_CATEGORIES = [
        'cryptocurrency', 'jewelry', 'gambling', 'wire_transfer',
        'luxury_goods', 'atm_withdrawal'
    ]
    
    # Night-time hours (02:00 - 05:00 for AML compliance)
    NIGHT_START_HOUR = 2
    NIGHT_END_HOUR = 5
    
    # Corporate/Whitelisted accounts detection thresholds
    CORPORATE_MIN_TRANSACTIONS = 500  # Minimum monthly transactions
    CORPORATE_MIN_MERCHANT_VARIETY = 10  # Diverse merchant categories
    CORPORATE_MAX_FRAUD_RATE = 0.005  # Max 0.5% fraud rate
    CORPORATE_RISK_MULTIPLIER = 0.2  # Apply 20% of risk score (80% reduction)
    
    def __init__(self, database_url: str = 'sqlite:///data/fintech_transactions.db'):
        """
        Initialize the feature engineer.
        
        Args:
            database_url: Database connection URL
        """
        self.database_url = database_url
        self.engine = create_engine(database_url)
        self.SessionLocal = sessionmaker(bind=self.engine)
        
        # Preprocessing components
        self.label_encoders = {}  # Store encoders for categorical variables
        self.scaler = RobustScaler()  # For numerical feature scaling
        self.feature_columns = []  # Store feature column names
        self.categorical_features = ['merchant_category']
        self.numerical_features = []
        
        logger.info("Initialized FeatureEngineer")
    
    def load_transaction_data(self) -> pd.DataFrame:
        """
        Load all transactions from database with essential fields.
        Directly queries the transaction table without relationships.
        
        Returns:
            DataFrame with transaction data
        """
        logger.info("Loading transaction data from database...")
        
        session = self.SessionLocal()
        try:
            # Query transactions directly using SQL for safety
            query = """
            SELECT 
                id, transaction_id, user_id, timestamp, amount, 
                merchant_category, device_id, ip_address, is_fraud
            FROM transactions
            ORDER BY user_id, timestamp
            """
            
            df = pd.read_sql_query(query, self.engine)
            
            # Ensure timestamp is datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            logger.info(f"Loaded {len(df)} transactions")
            return df
        
        finally:
            session.close()
    
    # ========================================================================
    # FEATURE 1: ROLLING WINDOW FEATURES
    # ========================================================================
    
    def calculate_rolling_window_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate rolling transaction counts within time windows.
        
        Args:
            df: Transaction DataFrame
            
        Returns:
            DataFrame with rolling window features added
        """
        logger.info("Calculating rolling window features...")
        
        # Create copies of features
        df['txn_count_10min'] = 0
        df['txn_count_1hour'] = 0
        
        # Process each user separately for efficiency
        for user_id in df['user_id'].unique():
            user_mask = df['user_id'] == user_id
            user_idx = df[user_mask].index
            
            # For each transaction, count others in time windows
            for idx in user_idx:
                current_time = df.loc[idx, 'timestamp']
                user_df = df[user_mask].copy()
                
                # 10-minute window
                window_10min_start = current_time - timedelta(minutes=10)
                count_10min = len(user_df[
                    (user_df['timestamp'] >= window_10min_start) &
                    (user_df['timestamp'] <= current_time)
                ]) - 1  # Exclude current transaction
                
                df.loc[idx, 'txn_count_10min'] = count_10min
                
                # 1-hour window
                window_1hour_start = current_time - timedelta(hours=1)
                count_1hour = len(user_df[
                    (user_df['timestamp'] >= window_1hour_start) &
                    (user_df['timestamp'] <= current_time)
                ]) - 1  # Exclude current transaction
                
                df.loc[idx, 'txn_count_1hour'] = count_1hour
            
            # Log progress
            if df[user_mask]['user_id'].iloc[0] % 500 == 0:
                logger.info(f"Processed {user_id} users...")
        
        logger.info("Completed rolling window feature calculation")
        return df
    
    # ========================================================================
    # FEATURE 2: TRANSACTION AMOUNT DEVIATION
    # ========================================================================
    
    def calculate_amount_deviation(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate average transaction amount deviation for each user.
        Deviation from user's typical spending pattern.
        
        Args:
            df: Transaction DataFrame
            
        Returns:
            DataFrame with amount deviation features added
        """
        logger.info("Calculating transaction amount deviation features...")
        
        df['amount_avg_user'] = 0.0
        df['amount_std_user'] = 1.0
        df['amount_deviation'] = 0.0
        df['amount_zscore'] = 0.0
        
        # Calculate user-level statistics
        user_stats = df.groupby('user_id')['amount'].agg(['mean', 'std']).reset_index()
        user_stats.columns = ['user_id', 'mean_amount', 'std_amount']
        
        # Replace NaN std with 1.0 (for users with only 1 transaction)
        user_stats['std_amount'] = user_stats['std_amount'].fillna(1.0)
        user_stats['std_amount'] = user_stats['std_amount'].replace(0, 1.0)
        
        # Merge statistics back to main dataframe
        df = df.merge(user_stats, on='user_id', how='left')
        
        # Calculate deviation metrics
        df['amount_avg_user'] = df['mean_amount']
        df['amount_std_user'] = df['std_amount']
        
        # Absolute deviation from user's average
        df['amount_deviation'] = np.abs(df['amount'] - df['mean_amount'])
        
        # Z-score: how many standard deviations from user's mean
        df['amount_zscore'] = (df['amount'] - df['mean_amount']) / df['std_amount']
        
        # Flag unusually high amounts (z-score > 2 or > 3 std devs)
        df['amount_unusual_high'] = (df['amount_zscore'] > 2).astype(int)
        df['amount_very_high'] = (df['amount_zscore'] > 3).astype(int)
        
        # Clean up
        df = df.drop(['mean_amount', 'std_amount'], axis=1)
        
        logger.info("Completed amount deviation feature calculation")
        return df
    
    # ========================================================================
    # FEATURE 3: TIME DELTA BETWEEN TRANSACTIONS
    # ========================================================================
    
    def calculate_time_delta_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate time differences between consecutive transactions per user.
        
        Args:
            df: Transaction DataFrame
            
        Returns:
            DataFrame with time delta features added
        """
        logger.info("Calculating time delta features...")
        
        df['time_delta_seconds'] = 0
        df['time_delta_minutes'] = 0.0
        df['time_since_last_txn'] = 0  # Boolean: within last 5 minutes
        
        # Calculate time deltas per user
        for user_id in df['user_id'].unique():
            user_mask = df['user_id'] == user_id
            user_indices = df[user_mask].index
            
            # Sort by timestamp for this user
            user_df = df[user_mask].sort_values('timestamp')
            
            for i, idx in enumerate(user_indices):
                if i == 0:
                    # First transaction has no previous transaction
                    df.loc[idx, 'time_delta_seconds'] = 0
                    df.loc[idx, 'time_delta_minutes'] = 0.0
                    df.loc[idx, 'time_since_last_txn'] = 0
                else:
                    current_time = df.loc[idx, 'timestamp']
                    previous_time = user_df.iloc[i-1]['timestamp']
                    
                    # Calculate time delta
                    delta = current_time - previous_time
                    delta_seconds = int(delta.total_seconds())
                    delta_minutes = delta_seconds / 60.0
                    
                    df.loc[idx, 'time_delta_seconds'] = delta_seconds
                    df.loc[idx, 'time_delta_minutes'] = delta_minutes
                    
                    # Flag transactions within 5 minutes of previous
                    df.loc[idx, 'time_since_last_txn'] = 1 if delta_minutes <= 5 else 0
        
        logger.info("Completed time delta feature calculation")
        return df
    
    # ========================================================================
    # FEATURE 4: AML/VELOCITY FLAGS
    # ========================================================================
    
    def calculate_aml_velocity_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate AML/Velocity flags for fraud detection.
        - Unique IPs in 24-hour window
        - Unique devices in 24-hour window
        - Night-time transactions (02:00-05:00)
        - High-risk merchant categories
        
        Args:
            df: Transaction DataFrame
            
        Returns:
            DataFrame with AML/velocity features added
        """
        logger.info("Calculating AML/Velocity flags...")
        
        # Unique IPs in 24-hour window
        df['unique_ips_24h'] = 0
        for user_id in df['user_id'].unique():
            user_mask = df['user_id'] == user_id
            user_indices = df[user_mask].index
            
            for idx in user_indices:
                current_time = df.loc[idx, 'timestamp']
                window_start = current_time - timedelta(hours=24)
                
                # Count unique IPs in 24h window
                user_subset = df[user_mask]
                ips_in_window = user_subset[
                    (user_subset['timestamp'] >= window_start) &
                    (user_subset['timestamp'] <= current_time)
                ]['ip_address'].nunique()
                
                df.loc[idx, 'unique_ips_24h'] = ips_in_window
        
        # Unique devices in 24-hour window
        df['unique_devices_24h'] = 0
        for user_id in df['user_id'].unique():
            user_mask = df['user_id'] == user_id
            user_indices = df[user_mask].index
            
            for idx in user_indices:
                current_time = df.loc[idx, 'timestamp']
                window_start = current_time - timedelta(hours=24)
                
                # Count unique devices in 24h window
                user_subset = df[user_mask]
                devices_in_window = user_subset[
                    (user_subset['timestamp'] >= window_start) &
                    (user_subset['timestamp'] <= current_time)
                ]['device_id'].nunique()
                
                df.loc[idx, 'unique_devices_24h'] = devices_in_window
        
        # Flag multiple unique IPs or devices
        df['multiple_ips_flag'] = (df['unique_ips_24h'] > 2).astype(int)
        df['multiple_devices_flag'] = (df['unique_devices_24h'] > 2).astype(int)
        
        logger.info("Completed AML/Velocity flag calculation")
        return df
    
    # ========================================================================
    # FEATURE 5: BINARY FLAGS
    # ========================================================================
    
    def calculate_binary_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create binary flags for fraud risk factors.
        
        Args:
            df: Transaction DataFrame
            
        Returns:
            DataFrame with binary flag features added
        """
        logger.info("Calculating binary flag features...")
        
        # Night-time flag (02:00 - 05:00 for AML compliance)
        df['hour'] = df['timestamp'].dt.hour
        df['is_night_transaction'] = ((df['hour'] >= self.NIGHT_START_HOUR) & 
                                     (df['hour'] <= self.NIGHT_END_HOUR)).astype(int)
        
        # High-risk merchant category flag
        df['is_high_risk_merchant'] = df['merchant_category'].isin(
            self.HIGH_RISK_CATEGORIES
        ).astype(int)
        
        # Combined risk flag (night + high-risk)
        df['is_night_high_risk'] = ((df['is_night_transaction'] == 1) & 
                                    (df['is_high_risk_merchant'] == 1)).astype(int)
        
        logger.info("Completed binary flag feature calculation")
        return df
    
    # ========================================================================
    # FEATURE 6: CORPORATE/WHITELISTED ACCOUNT DETECTION
    # ========================================================================
    
    def identify_corporate_accounts(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Identify corporate/whitelisted accounts based on historical patterns.
        Apply risk multiplier to reduce false positives.
        
        Corporate accounts typically have:
        - High transaction volume (500+ total)
        - Diverse merchant categories (10+)
        - Very low fraud rate (< 0.5%)
        - Consistent business patterns
        
        Args:
            df: Transaction DataFrame
            
        Returns:
            DataFrame with corporate account flags and risk multipliers
        """
        logger.info("Identifying corporate/whitelisted accounts...")
        
        # Calculate user-level statistics
        user_stats = df.groupby('user_id').agg({
            'transaction_id': 'count',
            'amount': ['mean', 'std'],
            'merchant_category': 'nunique',
            'is_fraud': 'sum',
            'device_id': 'nunique',
            'ip_address': 'nunique'
        }).reset_index()
        
        user_stats.columns = ['user_id', 'txn_count', 'amount_mean', 'amount_std',
                             'merchant_variety', 'fraud_count', 'device_diversity',
                             'ip_diversity']
        
        user_stats['fraud_rate'] = (user_stats['fraud_count'] / 
                                   user_stats['txn_count']).fillna(0)
        
        # Corporate account criteria
        corporate_mask = (
            (user_stats['txn_count'] >= self.CORPORATE_MIN_TRANSACTIONS) &
            (user_stats['merchant_variety'] >= self.CORPORATE_MIN_MERCHANT_VARIETY) &
            (user_stats['fraud_rate'] <= self.CORPORATE_MAX_FRAUD_RATE)
        )
        
        corporate_users = set(user_stats[corporate_mask]['user_id'].values)
        
        # Add corporate flag to main dataframe
        df['is_corporate_account'] = df['user_id'].isin(corporate_users).astype(int)
        df['corporate_risk_multiplier'] = df['is_corporate_account'].apply(
            lambda x: self.CORPORATE_RISK_MULTIPLIER if x == 1 else 1.0
        )
        
        logger.info(f"Identified {len(corporate_users)} corporate/whitelisted accounts")
        
        return df
    
    # ========================================================================
    # FEATURE 7: LEGITIMATE USER FILTERING
    # ========================================================================
    
    def identify_legitimate_high_freq_users(self, df: pd.DataFrame) -> set:
        """
        Identify legitimate high-frequency users (corporate, merchants, etc.)
        to reduce false positives.
        
        Legitimate users typically have:
        - Consistent transaction patterns
        - Regular business hours transactions
        - Varied merchant categories
        - Low fraud rate in history
        
        Args:
            df: Transaction DataFrame
            
        Returns:
            Set of legitimate high-frequency user IDs
        """
        logger.info("Identifying legitimate high-frequency users...")
        
        legitimate_users = set()
        
        # Calculate user-level statistics
        user_stats = df.groupby('user_id').agg({
            'transaction_id': 'count',
            'amount': ['mean', 'std', 'min', 'max'],
            'merchant_category': 'nunique',
            'is_fraud': 'sum',
            'is_night_transaction': 'mean',
            'timestamp': ['min', 'max']
        }).reset_index()
        
        user_stats.columns = ['user_id', 'txn_count', 'amount_mean', 'amount_std',
                             'amount_min', 'amount_max', 'merchant_variety',
                             'fraud_count', 'night_ratio', 'first_txn', 'last_txn']
        
        # Calculate activity indicators
        # Calculate time differences in hours
        time_diffs = (user_stats['last_txn'] - user_stats['first_txn']).dt.total_seconds() / 3600
        user_stats['transaction_rate_per_hour'] = user_stats['txn_count'] / time_diffs.clip(lower=1)
        
        user_stats['fraud_rate'] = user_stats['fraud_count'] / user_stats['txn_count']
        
        # Legitimate user criteria
        legitimate_mask = (
            # High frequency (> 100 txn but below extreme rates)
            (user_stats['txn_count'] > 50) &
            
            # Low fraud rate (< 2%)
            (user_stats['fraud_rate'] < 0.02) &
            
            # Regular business hours preference (< 30% at night)
            (user_stats['night_ratio'] < 0.30) &
            
            # Diverse merchants (not just one category)
            (user_stats['merchant_variety'] > 3) &
            
            # Reasonable transaction range (not extreme outliers)
            (user_stats['amount_min'] > 0) &
            (user_stats['amount_max'] < 50000)
        )
        
        legitimate_users = set(user_stats[legitimate_mask]['user_id'].values)
        
        logger.info(f"Identified {len(legitimate_users)} legitimate high-frequency users")
        logger.info(f"Legitimate users: {sorted(list(legitimate_users))[:10]}")  # Show first 10
        
        return legitimate_users
    
    def apply_legitimate_user_adjustment(self, df: pd.DataFrame, 
                                        legitimate_users: set) -> pd.DataFrame:
        """
        Reduce false positive alerts for legitimate high-frequency users.
        
        Args:
            df: Transaction DataFrame
            legitimate_users: Set of legitimate user IDs
            
        Returns:
            DataFrame with adjusted fraud risk scores
        """
        logger.info("Applying legitimate user adjustment...")
        
        df['is_legitimate_high_freq_user'] = df['user_id'].isin(legitimate_users).astype(int)
        
        # Create flag for potentially fraudulent high-frequency activity
        # (high frequency but not in legitimate list)
        df['suspicious_high_freq'] = 0
        df.loc[(df['txn_count_1hour'] > 10) & (df['is_legitimate_high_freq_user'] == 0),
               'suspicious_high_freq'] = 1
        
        logger.info("Completed legitimate user adjustment")
        return df
    
    # ========================================================================
    # FEATURE 8: ADVANCED BEHAVIORAL FEATURES
    # ========================================================================
    
    def calculate_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate advanced behavioral features that indicate anomalies.
        
        Args:
            df: Transaction DataFrame
            
        Returns:
            DataFrame with behavioral features added
        """
        logger.info("Calculating behavioral features...")
        
        # Device switching: Multiple devices in short time
        df['device_switching_flag'] = 0
        for user_id in df['user_id'].unique():
            user_mask = df['user_id'] == user_id
            user_df = df[user_mask].sort_values('timestamp')
            
            for i in user_df.index[1:]:  # Skip first transaction
                current_device = df.loc[i, 'device_id']
                prev_idx = user_df.index[user_df.index < i][-1]
                prev_device = df.loc[prev_idx, 'device_id']
                prev_time = df.loc[prev_idx, 'timestamp']
                current_time = df.loc[i, 'timestamp']
                
                # If device changed within last 10 minutes
                if (current_device != prev_device and 
                    (current_time - prev_time).total_seconds() < 600):
                    df.loc[i, 'device_switching_flag'] = 1
        
        # IP address switching: Multiple IPs in short time
        df['ip_switching_flag'] = 0
        for user_id in df['user_id'].unique():
            user_mask = df['user_id'] == user_id
            user_df = df[user_mask].sort_values('timestamp')
            
            for i in user_df.index[1:]:
                current_ip = df.loc[i, 'ip_address']
                prev_idx = user_df.index[user_df.index < i][-1]
                prev_ip = df.loc[prev_idx, 'ip_address']
                prev_time = df.loc[prev_idx, 'timestamp']
                current_time = df.loc[i, 'timestamp']
                
                # If IP changed within last 30 minutes
                if (current_ip != prev_ip and 
                    (current_time - prev_time).total_seconds() < 1800):
                    df.loc[i, 'ip_switching_flag'] = 1
        
        # Rapid transaction sequence: Multiple txns in very short time
        df['rapid_sequence_flag'] = 0
        df.loc[(df['time_delta_minutes'] < 1) & (df['time_delta_minutes'] > 0), 
               'rapid_sequence_flag'] = 1
        
        logger.info("Completed behavioral feature calculation")
        return df
    
    # ========================================================================
    # FEATURE ENGINEERING PIPELINE
    # ========================================================================
    
    def engineer_features(self) -> pd.DataFrame:
        """
        Execute the complete feature engineering pipeline.
        
        Returns:
            DataFrame with all engineered features
        """
        logger.info("="*80)
        logger.info("Starting Feature Engineering Pipeline")
        logger.info("="*80)
        
        start_time = datetime.utcnow()
        
        try:
            # Load transaction data
            df = self.load_transaction_data()
            
            # Feature 1: Rolling window counts
            df = self.calculate_rolling_window_features(df)
            
            # Feature 2: Amount deviation
            df = self.calculate_amount_deviation(df)
            
            # Feature 3: Time delta
            df = self.calculate_time_delta_features(df)
            
            # Feature 4: AML/Velocity flags
            df = self.calculate_aml_velocity_flags(df)
            
            # Feature 5: Binary flags (updated night-time window)
            df = self.calculate_binary_flags(df)
            
            # Feature 6: Corporate account detection with risk multiplier
            df = self.identify_corporate_accounts(df)
            
            # Feature 7: Legitimate user filtering
            legitimate_users = self.identify_legitimate_high_freq_users(df)
            df = self.apply_legitimate_user_adjustment(df, legitimate_users)
            
            # Feature 8: Behavioral features
            df = self.calculate_behavioral_features(df)
            
            # Calculate duration
            duration_seconds = (datetime.utcnow() - start_time).total_seconds()
            
            logger.info("\n" + "="*80)
            logger.info("FEATURE ENGINEERING COMPLETE")
            logger.info("="*80)
            logger.info(f"Total records: {len(df)}")
            logger.info(f"Total features engineered: {len(df.columns)}")
            logger.info(f"Duration: {duration_seconds:.2f} seconds")
            
            return df
        
        except Exception as e:
            logger.error(f"Feature engineering failed: {str(e)}", exc_info=True)
            raise
    
    def save_engineered_features(self, df: pd.DataFrame, output_path: str) -> None:
        """
        Save engineered features to CSV.
        
        Args:
            df: DataFrame with engineered features
            output_path: Output file path
        """
        logger.info(f"Saving engineered features to {output_path}...")
        
        df.to_csv(output_path, index=False)
        logger.info(f"Features saved successfully")
        logger.info(f"File size: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
    
    def get_feature_summary(self, df: pd.DataFrame) -> Dict:
        """
        Generate summary statistics of engineered features.
        
        Args:
            df: DataFrame with engineered features
            
        Returns:
            Dictionary with feature statistics
        """
        logger.info("Generating feature summary...")
        
        summary = {
            'total_records': len(df),
            'total_features': len(df.columns) - 1,  # Exclude transaction_id
            'fraud_rate': df['is_fraud'].mean() * 100,
            'night_transaction_rate': df['is_night_transaction'].mean() * 100,
            'high_risk_merchant_rate': df['is_high_risk_merchant'].mean() * 100,
            'device_switching_rate': df['device_switching_flag'].mean() * 100,
            'ip_switching_rate': df['ip_switching_flag'].mean() * 100,
            'rapid_sequence_rate': df['rapid_sequence_flag'].mean() * 100,
            'suspicious_high_freq_rate': df['suspicious_high_freq'].mean() * 100,
            'legitimate_high_freq_users': df['is_legitimate_high_freq_user'].sum(),
            'avg_txn_count_10min': df['txn_count_10min'].mean(),
            'max_txn_count_10min': df['txn_count_10min'].max(),
            'avg_txn_count_1hour': df['txn_count_1hour'].mean(),
            'max_txn_count_1hour': df['txn_count_1hour'].max(),
            'avg_amount_deviation': df['amount_deviation'].mean(),
            'avg_time_delta_minutes': df['time_delta_minutes'].mean(),
        }
        
        return summary
    
    def print_feature_report(self, df: pd.DataFrame) -> None:
        """
        Print detailed feature engineering report.
        
        Args:
            df: DataFrame with engineered features
        """
        summary = self.get_feature_summary(df)
        
        logger.info("\n" + "="*80)
        logger.info("FEATURE ENGINEERING REPORT")
        logger.info("="*80)
        
        logger.info(f"\nDataset Statistics:")
        logger.info(f"  Total Records: {summary['total_records']:,}")
        logger.info(f"  Total Features: {summary['total_features']}")
        logger.info(f"  Fraud Rate: {summary['fraud_rate']:.2f}%")
        
        logger.info(f"\nRolling Window Features:")
        logger.info(f"  Avg Transactions (10 min): {summary['avg_txn_count_10min']:.2f}")
        logger.info(f"  Max Transactions (10 min): {summary['max_txn_count_10min']}")
        logger.info(f"  Avg Transactions (1 hour): {summary['avg_txn_count_1hour']:.2f}")
        logger.info(f"  Max Transactions (1 hour): {summary['max_txn_count_1hour']}")
        
        logger.info(f"\nAmount Deviation Features:")
        logger.info(f"  Avg Amount Deviation: ${summary['avg_amount_deviation']:.2f}")
        logger.info(f"  Avg Time Delta (minutes): {summary['avg_time_delta_minutes']:.2f}")
        
        logger.info(f"\nBinary Flag Statistics:")
        logger.info(f"  Night Transactions: {summary['night_transaction_rate']:.2f}%")
        logger.info(f"  High-Risk Merchants: {summary['high_risk_merchant_rate']:.2f}%")
        
        logger.info(f"\nBehavioral Anomaly Flags:")
        logger.info(f"  Device Switching: {summary['device_switching_rate']:.2f}%")
        logger.info(f"  IP Switching: {summary['ip_switching_rate']:.2f}%")
        logger.info(f"  Rapid Sequences: {summary['rapid_sequence_rate']:.2f}%")
        
        logger.info(f"\nLegitimate User Filtering:")
        logger.info(f"  Legitimate High-Freq Users: {summary['legitimate_high_freq_users']:,}")
        logger.info(f"  Suspicious High-Freq Activity: {summary['suspicious_high_freq_rate']:.2f}%")
        
        logger.info("\nFeature Engineering Complete!")
        logger.info("="*80)
        
        # Print feature columns
        logger.info(f"\nFeature Columns ({summary['total_features']} total):")
        feature_cols = [col for col in df.columns if col not in 
                       ['transaction_id', 'user_id', 'device_id', 'ip_address',
                        'merchant_category', 'timestamp', 'hour']]
        for i, col in enumerate(feature_cols, 1):
            dtype = df[col].dtype
            logger.info(f"  {i:2d}. {col:30s} ({dtype})")
    
    # ========================================================================
    # PREPROCESSING: CATEGORICAL ENCODING & FEATURE SCALING
    # ========================================================================
    
    def preprocess_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Pre-process features: encode categoricals and scale numericals.
        
        Args:
            df: DataFrame with engineered features
            fit: Whether to fit encoders/scaler (True during training, False during inference)
            
        Returns:
            DataFrame with processed features
        """
        logger.info("Pre-processing features...")
        
        df_processed = df.copy()
        
        if fit:
            logger.info("FITTING preprocessing components...")
        else:
            logger.info("APPLYING existing preprocessing components...")
        
        # Encode categorical variables
        for col in self.categorical_features:
            if col in df_processed.columns:
                if fit:
                    # Fit new encoder
                    le = LabelEncoder()
                    df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    # Apply existing encoder
                    if col in self.label_encoders:
                        le = self.label_encoders[col]
                        df_processed[col] = le.transform(df_processed[col].astype(str))
        
        # Identify numerical features for scaling
        numerical_cols = [col for col in df_processed.columns if col not in 
                         ['transaction_id', 'user_id', 'timestamp', 'device_id', 
                          'ip_address', 'merchant_category', 'hour', 'id'] + 
                         self.categorical_features]
        
        if fit:
            self.numerical_features = numerical_cols
        
        # Scale numerical features
        if len(numerical_cols) > 0:
            if fit:
                logger.info(f"Fitting RobustScaler on {len(numerical_cols)} numerical features")
                df_processed[numerical_cols] = self.scaler.fit_transform(df_processed[numerical_cols])
            else:
                logger.info(f"Scaling features using fitted RobustScaler")
                df_processed[numerical_cols] = self.scaler.transform(df_processed[numerical_cols])
        
        self.feature_columns = df_processed.columns.tolist()
        
        logger.info(f"Pre-processing complete. Features shape: {df_processed.shape}")
        return df_processed
    
    # ========================================================================
    # PIPELINE PERSISTENCE
    # ========================================================================
    
    def save_pipeline(self, output_path: str) -> None:
        """
        Save the entire feature engineering pipeline to pickle file.
        This ensures consistent preprocessing for model inference.
        
        Args:
            output_path: Path to save the pipeline pickle file
        """
        logger.info(f"Saving feature engineering pipeline to {output_path}...")
        
        pipeline = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'categorical_features': self.categorical_features,
            'numerical_features': self.numerical_features,
            'feature_columns': self.feature_columns,
            'night_start_hour': self.NIGHT_START_HOUR,
            'night_end_hour': self.NIGHT_END_HOUR,
            'high_risk_categories': self.HIGH_RISK_CATEGORIES,
            'corporate_min_transactions': self.CORPORATE_MIN_TRANSACTIONS,
            'corporate_min_merchant_variety': self.CORPORATE_MIN_MERCHANT_VARIETY,
            'corporate_max_fraud_rate': self.CORPORATE_MAX_FRAUD_RATE,
            'corporate_risk_multiplier': self.CORPORATE_RISK_MULTIPLIER,
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(pipeline, f)
        
        logger.info(f"Pipeline saved successfully to {output_path}")
        logger.info(f"Pipeline contains {len(pipeline)} components")
    
    def load_pipeline(self, pipeline_path: str) -> None:
        """
        Load pre-fitted feature engineering pipeline from pickle file.
        
        Args:
            pipeline_path: Path to the saved pipeline pickle file
        """
        logger.info(f"Loading feature engineering pipeline from {pipeline_path}...")
        
        with open(pipeline_path, 'rb') as f:
            pipeline = pickle.load(f)
        
        self.label_encoders = pipeline['label_encoders']
        self.scaler = pipeline['scaler']
        self.categorical_features = pipeline['categorical_features']
        self.numerical_features = pipeline['numerical_features']
        self.feature_columns = pipeline['feature_columns']
        
        logger.info(f"Pipeline loaded successfully with {len(pipeline)} components")


def main():
    """Main execution function."""
    # Create directories if needed
    os.makedirs('../logs', exist_ok=True)
    os.makedirs('../models', exist_ok=True)
    
    try:
        # Initialize feature engineer
        engineer = FeatureEngineer()
        
        # Run feature engineering pipeline
        logger.info("\n" + "="*80)
        logger.info("STEP 1: FEATURE ENGINEERING")
        logger.info("="*80)
        df_features = engineer.engineer_features()
        
        # Print detailed report
        engineer.print_feature_report(df_features)
        
        # Pre-process features (encode categoricals, scale numericals)
        logger.info("\n" + "="*80)
        logger.info("STEP 2: PREPROCESSING (Encoding & Scaling)")
        logger.info("="*80)
        df_processed = engineer.preprocess_features(df_features, fit=True)
        
        # Save raw engineered features (before preprocessing)
        logger.info("\n" + "="*80)
        logger.info("STEP 3: SAVING ENGINEERED FEATURES")
        logger.info("="*80)
        output_features_path = '../data/engineered_features.csv'
        engineer.save_engineered_features(df_features, output_features_path)
        
        # Save processed features (after encoding and scaling)
        output_processed_path = '../data/engineered_features_processed.csv'
        logger.info(f"Saving preprocessed features to {output_processed_path}...")
        df_processed.to_csv(output_processed_path, index=False)
        logger.info(f"Preprocessed features saved successfully")
        logger.info(f"File size: {df_processed.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
        
        # Save the pipeline for inference
        logger.info("\n" + "="*80)
        logger.info("STEP 4: SAVING FEATURE ENGINEERING PIPELINE")
        logger.info("="*80)
        pipeline_path = '../models/feature_engineering_pipeline.pkl'
        engineer.save_pipeline(pipeline_path)
        
        # Print sample features for a random user
        logger.info("\n" + "="*80)
        logger.info("SAMPLE ENGINEERED FEATURES")
        logger.info("="*80)
        
        # Get a user with fraud transactions for demonstration
        fraud_df = df_features[df_features['is_fraud'] == 1]
        if len(fraud_df) > 0:
            sample_fraud = fraud_df.iloc[0]
            logger.info("\nSample Fraudulent Transaction:")
            logger.info(f"  User ID: {sample_fraud['user_id']}")
            logger.info(f"  Amount: ${sample_fraud['amount']:.2f}")
            logger.info(f"  Txn Count (10 min): {sample_fraud['txn_count_10min']}")
            logger.info(f"  Txn Count (1 hour): {sample_fraud['txn_count_1hour']}")
            logger.info(f"  Amount Z-Score: {sample_fraud['amount_zscore']:.2f}")
            logger.info(f"  Time Since Last (min): {sample_fraud['time_delta_minutes']:.2f}")
            logger.info(f"  Night Transaction (02:00-05:00): {sample_fraud['is_night_transaction']}")
            logger.info(f"  High-Risk Merchant: {sample_fraud['is_high_risk_merchant']}")
            logger.info(f"  Unique IPs (24h): {sample_fraud['unique_ips_24h']}")
            logger.info(f"  Unique Devices (24h): {sample_fraud['unique_devices_24h']}")
            logger.info(f"  Multiple IPs Flag: {sample_fraud['multiple_ips_flag']}")
            logger.info(f"  Multiple Devices Flag: {sample_fraud['multiple_devices_flag']}")
            logger.info(f"  Corporate Account: {sample_fraud['is_corporate_account']}")
            logger.info(f"  Device Switching: {sample_fraud['device_switching_flag']}")
            logger.info(f"  IP Switching: {sample_fraud['ip_switching_flag']}")
            logger.info(f"  Suspicious High-Freq: {sample_fraud['suspicious_high_freq']}")
        
        # Show legitimate user example
        legit_df = df_features[df_features['is_legitimate_high_freq_user'] == 1]
        if len(legit_df) > 0:
            sample_legit = legit_df.iloc[0]
            logger.info("\nSample Legitimate High-Frequency Transaction:")
            logger.info(f"  User ID: {sample_legit['user_id']}")
            logger.info(f"  Amount: ${sample_legit['amount']:.2f}")
            logger.info(f"  Txn Count (1 hour): {sample_legit['txn_count_1hour']}")
            logger.info(f"  Transaction Type: High-frequency but legitimate")
            logger.info(f"  Legitimate User: {sample_legit['is_legitimate_high_freq_user']}")
        
        logger.info("\n" + "="*80)
        logger.info("FEATURE ENGINEERING PIPELINE COMPLETE")
        logger.info("="*80)
    
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
