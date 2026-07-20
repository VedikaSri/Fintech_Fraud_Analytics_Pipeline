"""
Fintech Fraud & Risk Analytics - Synthetic Data Generator
Generates 100,000 realistic fintech transactions with fraud patterns and user behavior simulation.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import uuid
import random
from typing import Tuple, List
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('../logs/data_generation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)


class FinTechTransactionGenerator:
    """Generate synthetic fintech transaction data with realistic patterns."""
    
    def __init__(self, n_transactions: int = 100000, n_users: int = 10000):
        """
        Initialize the transaction generator.
        
        Args:
            n_transactions: Number of transactions to generate
            n_users: Number of unique users
        """
        self.n_transactions = n_transactions
        self.n_users = n_users
        self.start_date = datetime(2023, 1, 1)
        self.end_date = datetime(2024, 12, 31)
        
        logger.info(f"Initializing FinTechTransactionGenerator with {n_transactions} transactions and {n_users} users")
        
        # Configure merchant categories
        self.merchant_categories = [
            'grocery', 'online_retail', 'gas_station', 'restaurant', 'entertainment',
            'utilities', 'healthcare', 'transportation', 'electronics', 'clothing',
            'travel', 'insurance', 'subscription', 'atm_withdrawal', 'professional_services',
            'gambling', 'cryptocurrency', 'jewelry', 'luxury_goods', 'wire_transfer'
        ]
        
        # High-frequency users who make many transactions (potential fraud pattern)
        self.high_freq_user_ids = set(np.random.choice(self.n_users, size=500, replace=False))
        
        # Fraud-prone user IDs (elevated fraud probability)
        self.fraud_prone_users = set(np.random.choice(self.n_users, size=200, replace=False))
        
        # Create IP address pool
        self.ip_addresses = self._generate_ip_addresses(5000)
        
        # Create device ID pool
        self.device_ids = [f"DEV_{i:06d}" for i in range(10000)]
    
    def _generate_ip_addresses(self, n_ips: int) -> List[str]:
        """Generate a pool of realistic IP addresses."""
        ips = []
        for _ in range(n_ips):
            ip = f"{random.randint(1, 255)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(0, 255)}"
            ips.append(ip)
        return ips
    
    def _generate_timestamp(self) -> datetime:
        """Generate a random timestamp within the date range."""
        time_between = (self.end_date - self.start_date).total_seconds()
        random_seconds = random.randint(0, int(time_between))
        return self.start_date + timedelta(seconds=random_seconds)
    
    def _generate_transaction_amount(self, user_id: int, merchant_category: str) -> float:
        """
        Generate transaction amount based on user behavior and merchant category.
        High-frequency users and fraud patterns have unusual amounts.
        """
        if user_id in self.fraud_prone_users and random.random() < 0.3:
            # Fraud-prone users occasionally have very high amounts
            return round(np.random.exponential(500) + 1000, 2)
        
        # Category-based typical amounts
        category_amounts = {
            'grocery': (25, 150),
            'online_retail': (30, 500),
            'gas_station': (30, 80),
            'restaurant': (15, 200),
            'entertainment': (20, 300),
            'utilities': (50, 300),
            'healthcare': (50, 1000),
            'transportation': (10, 100),
            'electronics': (100, 2000),
            'clothing': (30, 400),
            'travel': (200, 5000),
            'insurance': (100, 1000),
            'subscription': (5, 100),
            'atm_withdrawal': (50, 500),
            'professional_services': (100, 2000),
            'gambling': (10, 1000),
            'cryptocurrency': (100, 10000),
            'jewelry': (500, 5000),
            'luxury_goods': (1000, 10000),
            'wire_transfer': (100, 50000),
        }
        
        min_amt, max_amt = category_amounts.get(merchant_category, (20, 500))
        return round(np.random.uniform(min_amt, max_amt), 2)
    
    def _is_fraudulent(self, user_id: int, amount: float, merchant_category: str, 
                       transaction_count_user: int) -> bool:
        """
        Determine if a transaction is fraudulent based on multiple factors.
        """
        fraud_probability = 0.02  # Base fraud rate of 2%
        
        # Fraud-prone users have higher fraud probability
        if user_id in self.fraud_prone_users:
            fraud_probability = 0.15
        
        # Very high amounts increase fraud probability
        if amount > 5000:
            fraud_probability += 0.1
        
        # High-frequency transactions increase fraud probability slightly
        if user_id in self.high_freq_user_ids:
            fraud_probability += 0.05
        
        # Certain merchant categories have higher fraud rates
        high_risk_categories = ['cryptocurrency', 'jewelry', 'gambling', 'wire_transfer']
        if merchant_category in high_risk_categories:
            fraud_probability += 0.08
        
        # Multiple transactions in short sequence (detected via transaction count)
        if transaction_count_user > 50:
            fraud_probability += 0.05
        
        return random.random() < min(fraud_probability, 0.5)  # Cap at 50%
    
    def generate_transactions(self) -> pd.DataFrame:
        """
        Generate the complete synthetic transaction dataset.
        
        Returns:
            DataFrame with columns: transaction_id, user_id, timestamp, amount,
                                   merchant_category, device_id, ip_address, is_fraud
        """
        logger.info(f"Generating {self.n_transactions} synthetic transactions...")
        
        transactions = []
        user_transaction_count = {uid: 0 for uid in range(self.n_users)}
        user_device_map = {uid: random.choice(self.device_ids) for uid in range(self.n_users)}
        user_ip_map = {uid: random.choice(self.ip_addresses) for uid in range(self.n_users)}
        
        for i in range(self.n_transactions):
            # High-frequency users appear more often in transactions
            if random.random() < 0.3:  # 30% of transactions from high-frequency users
                user_id = random.choice(list(self.high_freq_user_ids))
            else:
                user_id = random.randint(0, self.n_users - 1)
            
            merchant_category = random.choice(self.merchant_categories)
            timestamp = self._generate_timestamp()
            amount = self._generate_transaction_amount(user_id, merchant_category)
            device_id = user_device_map[user_id]
            
            # Some users occasionally use different IPs/devices
            if random.random() < 0.05:
                ip_address = random.choice(self.ip_addresses)
                device_id = random.choice(self.device_ids)
            else:
                ip_address = user_ip_map[user_id]
            
            user_transaction_count[user_id] += 1
            is_fraud = self._is_fraudulent(user_id, amount, merchant_category, 
                                           user_transaction_count[user_id])
            
            transactions.append({
                'transaction_id': str(uuid.uuid4()),
                'user_id': user_id,
                'timestamp': timestamp,
                'amount': amount,
                'merchant_category': merchant_category,
                'device_id': device_id,
                'ip_address': ip_address,
                'is_fraud': int(is_fraud)
            })
            
            if (i + 1) % 10000 == 0:
                print(f"  Generated {i + 1}/{self.n_transactions} transactions...")
        
        df = pd.DataFrame(transactions)
        
        # Sort by timestamp for realistic chronological order
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        print(f"\nDataset generation complete!")
        print(f"Total transactions: {len(df)}")
        print(f"Fraud rate: {df['is_fraud'].mean():.2%}")
        print(f"Unique users: {df['user_id'].nunique()}")
        print(f"Unique merchants: {df['merchant_category'].nunique()}")
        print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        
        return df
    
    def save_dataset(self, df: pd.DataFrame, output_path: str) -> None:
        """Save the dataset to CSV."""
        df.to_csv(output_path, index=False)
        logger.info(f"Dataset saved to: {output_path}")
        logger.info(f"File size: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
    
    def get_dataset_statistics(self, df: pd.DataFrame) -> dict:
        """Get detailed statistics about the generated dataset."""
        stats = {
            'total_transactions': len(df),
            'total_frauds': df['is_fraud'].sum(),
            'fraud_rate': df['is_fraud'].mean(),
            'unique_users': df['user_id'].nunique(),
            'unique_merchants': df['merchant_category'].nunique(),
            'unique_devices': df['device_id'].nunique(),
            'unique_ips': df['ip_address'].nunique(),
            'avg_transaction_amount': df['amount'].mean(),
            'median_transaction_amount': df['amount'].median(),
            'max_transaction_amount': df['amount'].max(),
            'min_transaction_amount': df['amount'].min(),
            'date_range': f"{df['timestamp'].min()} to {df['timestamp'].max()}",
            'high_freq_users': len(self.high_freq_user_ids),
            'fraud_prone_users': len(self.fraud_prone_users),
        }
        return stats


def main():
    """Main execution function."""
    logger.info("Starting synthetic data generation process")
    
    # Initialize generator with 100,000 transactions
    generator = FinTechTransactionGenerator(n_transactions=100000, n_users=10000)
    
    # Generate transactions
    df = generator.generate_transactions()
    
    # Save to CSV
    output_path = '../data/synthetic_transactions.csv'
    generator.save_dataset(df, output_path)
    
    # Print detailed statistics
    logger.info("="*60)
    logger.info("DATASET STATISTICS")
    logger.info("="*60)
    stats = generator.get_dataset_statistics(df)
    for key, value in stats.items():
        logger.info(f"{key:.<40} {value}")
    
    # Display sample transactions
    logger.info("="*60)
    logger.info("SAMPLE TRANSACTIONS")
    logger.info("="*60)
    logger.info(df.head(10).to_string())
    
    # Show fraud vs non-fraud distribution by merchant category
    logger.info("="*60)
    logger.info("FRAUD RATE BY MERCHANT CATEGORY")
    logger.info("="*60)
    fraud_by_category = df.groupby('merchant_category')['is_fraud'].agg(['sum', 'count', 'mean'])
    fraud_by_category.columns = ['frauds', 'total', 'fraud_rate']
    fraud_by_category = fraud_by_category.sort_values('fraud_rate', ascending=False)
    print(fraud_by_category.to_string())


if __name__ == '__main__':
    main()
