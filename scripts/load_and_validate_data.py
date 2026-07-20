"""
Fintech Fraud & Risk Analytics - Data Loading and Quality Control Pipeline
Implements SQLAlchemy-based data loading with comprehensive quality control and metadata tracking.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import sys
import logging
from typing import Dict, List, Tuple, Optional
from pathlib import Path

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, DateTime,
    Boolean, Text, Enum, UniqueConstraint, ForeignKey, Index, inspect
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship, Session
from sqlalchemy.sql import func
import enum
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/data_loading.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Create base for SQLAlchemy models
Base = declarative_base()


class DataQualityStatus(enum.Enum):
    """Enum for data quality check status."""
    SUCCESS = "Success"
    FAILED = "Failed"
    PARTIAL = "Partial"


class Transaction(Base):
    """SQLAlchemy model for fintech transactions."""
    __tablename__ = 'transactions'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(String(36), unique=True, nullable=False, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    amount = Column(Float, nullable=False)
    merchant_category = Column(String(50), nullable=False, index=True)
    device_id = Column(String(20), nullable=False, index=True)
    ip_address = Column(String(15), nullable=False)
    is_fraud = Column(Boolean, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    batch_id = Column(String(36), nullable=True, index=True)
    
    # Relationship to metadata log - commented out due to missing foreign key
    # metadata_log = relationship("MetadataLog", back_populates="transactions")
    
    __table_args__ = (
        Index('idx_user_timestamp', 'user_id', 'timestamp'),
        Index('idx_fraud_amount', 'is_fraud', 'amount'),
        Index('idx_device_ip', 'device_id', 'ip_address'),
    )


class MetadataLog(Base):
    """SQLAlchemy model for source-to-target metadata tracking."""
    __tablename__ = 'metadata_log'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    batch_id = Column(String(36), unique=True, nullable=False, index=True)
    source_file = Column(String(255), nullable=False)
    target_table = Column(String(50), nullable=False)
    record_count = Column(Integer, nullable=False)
    null_count = Column(Integer, default=0)
    validation_errors = Column(Integer, default=0)
    referential_errors = Column(Integer, default=0)
    status = Column(Enum(DataQualityStatus), nullable=False, default=DataQualityStatus.FAILED)
    error_details = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    duration_seconds = Column(Float, nullable=True)
    
    # Relationship to transactions - commented out due to missing foreign key
    # transactions = relationship("Transaction", back_populates="metadata_log")


class DataQualityControl:
    """Comprehensive data quality control module for fintech transactions."""
    
    def __init__(self, session: Session):
        """
        Initialize the Data Quality Control module.
        
        Args:
            session: SQLAlchemy Session object
        """
        self.session = session
        self.quality_report = {
            'null_checks': {},
            'schema_validation': {},
            'referential_integrity': {},
            'warnings': [],
            'errors': []
        }
    
    def check_null_values(self, df: pd.DataFrame) -> Dict:
        """
        Detect null values in the dataset.
        
        Args:
            df: DataFrame to check
            
        Returns:
            Dictionary with null value statistics
        """
        logger.info("Starting null value detection...")
        null_report = {}
        
        for column in df.columns:
            null_count = df[column].isnull().sum()
            null_percentage = (null_count / len(df)) * 100
            
            null_report[column] = {
                'null_count': int(null_count),
                'null_percentage': round(null_percentage, 2),
                'status': 'OK' if null_count == 0 else 'WARNING'
            }
            
            if null_count > 0:
                msg = f"Column '{column}' has {null_count} null values ({null_percentage:.2f}%)"
                logger.warning(msg)
                self.quality_report['warnings'].append(msg)
            else:
                logger.info(f"Column '{column}' - No null values found")
        
        self.quality_report['null_checks'] = null_report
        return null_report
    
    def validate_schema(self, df: pd.DataFrame) -> Dict:
        """
        Validate data types and value ranges against expected schema.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Dictionary with validation results
        """
        logger.info("Starting schema validation...")
        validation_report = {}
        errors = 0
        
        # Expected schema definition
        schema = {
            'transaction_id': {'type': 'string', 'max_length': 36, 'unique': True},
            'user_id': {'type': 'integer', 'min': 0, 'max': 10000},
            'timestamp': {'type': 'datetime'},
            'amount': {'type': 'float', 'min': 0},
            'merchant_category': {'type': 'string', 'valid_values': [
                'grocery', 'online_retail', 'gas_station', 'restaurant', 'entertainment',
                'utilities', 'healthcare', 'transportation', 'electronics', 'clothing',
                'travel', 'insurance', 'subscription', 'atm_withdrawal', 'professional_services',
                'gambling', 'cryptocurrency', 'jewelry', 'luxury_goods', 'wire_transfer'
            ]},
            'device_id': {'type': 'string', 'pattern': 'DEV_\\d{6}'},
            'ip_address': {'type': 'string', 'pattern': 'ipv4'},
            'is_fraud': {'type': 'boolean', 'values': [0, 1]}
        }
        
        for column, rules in schema.items():
            if column not in df.columns:
                msg = f"Column '{column}' missing from dataset"
                logger.error(msg)
                self.quality_report['errors'].append(msg)
                validation_report[column] = {'status': 'ERROR', 'message': msg}
                errors += 1
                continue
            
            col_validation = {'status': 'OK', 'violations': 0, 'messages': []}
            
            # Type validation
            if rules.get('type') == 'integer':
                if not pd.api.types.is_integer_dtype(df[column]):
                    msg = f"Column '{column}' should be integer, got {df[column].dtype}"
                    col_validation['messages'].append(msg)
                    col_validation['violations'] += 1
                    errors += 1
                    logger.warning(msg)
                
                # Range validation
                if 'min' in rules:
                    violations = (df[column] < rules['min']).sum()
                    if violations > 0:
                        msg = f"Column '{column}': {violations} values below minimum {rules['min']}"
                        col_validation['messages'].append(msg)
                        col_validation['violations'] += violations
                        logger.warning(msg)
                
                if 'max' in rules:
                    violations = (df[column] > rules['max']).sum()
                    if violations > 0:
                        msg = f"Column '{column}': {violations} values exceed maximum {rules['max']}"
                        col_validation['messages'].append(msg)
                        col_validation['violations'] += violations
                        logger.warning(msg)
            
            elif rules.get('type') == 'float':
                if not pd.api.types.is_float_dtype(df[column]) and not pd.api.types.is_integer_dtype(df[column]):
                    msg = f"Column '{column}' should be numeric, got {df[column].dtype}"
                    col_validation['messages'].append(msg)
                    col_validation['violations'] += 1
                    errors += 1
                    logger.warning(msg)
                
                if 'min' in rules:
                    violations = (df[column] < rules['min']).sum()
                    if violations > 0:
                        msg = f"Column '{column}': {violations} values below minimum {rules['min']}"
                        col_validation['messages'].append(msg)
                        col_validation['violations'] += violations
                        logger.warning(msg)
            
            elif rules.get('type') == 'boolean':
                valid_values = set(rules.get('values', [0, 1]))
                invalid_count = (~df[column].isin(valid_values)).sum()
                if invalid_count > 0:
                    msg = f"Column '{column}': {invalid_count} invalid boolean values"
                    col_validation['messages'].append(msg)
                    col_validation['violations'] += invalid_count
                    logger.warning(msg)
            
            elif rules.get('type') == 'string':
                if 'max_length' in rules:
                    violations = (df[column].str.len() > rules['max_length']).sum()
                    if violations > 0:
                        msg = f"Column '{column}': {violations} values exceed max length {rules['max_length']}"
                        col_validation['messages'].append(msg)
                        col_validation['violations'] += violations
                        logger.warning(msg)
                
                if 'valid_values' in rules:
                    invalid_count = (~df[column].isin(rules['valid_values'])).sum()
                    if invalid_count > 0:
                        msg = f"Column '{column}': {invalid_count} invalid category values"
                        col_validation['messages'].append(msg)
                        col_validation['violations'] += invalid_count
                        logger.warning(msg)
            
            # Uniqueness check
            if rules.get('unique'):
                duplicates = df[column].duplicated().sum()
                if duplicates > 0:
                    msg = f"Column '{column}': {duplicates} duplicate values (should be unique)"
                    col_validation['messages'].append(msg)
                    col_validation['violations'] += duplicates
                    errors += duplicates
                    logger.warning(msg)
            
            col_validation['status'] = 'OK' if col_validation['violations'] == 0 else 'WARNING'
            validation_report[column] = col_validation
        
        self.quality_report['schema_validation'] = validation_report
        return validation_report
    
    def check_referential_integrity(self, df: pd.DataFrame) -> Dict:
        """
        Check referential integrity constraints in the dataset.
        
        Args:
            df: DataFrame to check
            
        Returns:
            Dictionary with referential integrity results
        """
        logger.info("Starting referential integrity checks...")
        ri_report = {}
        errors = 0
        
        # Check 1: User ID consistency
        invalid_user_ids = ((df['user_id'] < 0) | (df['user_id'] >= 10000)).sum()
        ri_report['user_id_validity'] = {
            'check': 'User IDs within valid range (0-9999)',
            'violations': int(invalid_user_ids),
            'status': 'OK' if invalid_user_ids == 0 else 'WARNING'
        }
        if invalid_user_ids > 0:
            logger.warning(f"Found {invalid_user_ids} invalid user IDs")
            errors += invalid_user_ids
        
        # Check 2: Transaction ID uniqueness
        unique_txn_ids = df['transaction_id'].nunique()
        duplicate_txns = len(df) - unique_txn_ids
        ri_report['transaction_id_uniqueness'] = {
            'check': 'Transaction IDs are unique',
            'total_records': len(df),
            'unique_transactions': unique_txn_ids,
            'duplicates': duplicate_txns,
            'status': 'OK' if duplicate_txns == 0 else 'ERROR'
        }
        if duplicate_txns > 0:
            logger.error(f"Found {duplicate_txns} duplicate transaction IDs")
            errors += duplicate_txns
        
        # Check 3: Temporal consistency
        temporal_errors = (df['timestamp'].diff() < pd.Timedelta(0)).sum()
        ri_report['temporal_consistency'] = {
            'check': 'Timestamp ordering consistency',
            'violations': int(temporal_errors),
            'status': 'OK' if temporal_errors == 0 else 'WARNING'
        }
        
        # Check 4: Device and IP mapping consistency
        # Users should generally use the same devices/IPs consistently
        user_device_pairs = df.groupby('user_id')['device_id'].nunique()
        user_ip_pairs = df.groupby('user_id')['ip_address'].nunique()
        
        unusual_device_changes = (user_device_pairs > 3).sum()
        unusual_ip_changes = (user_ip_pairs > 5).sum()
        
        ri_report['device_consistency'] = {
            'check': 'Device usage consistency per user',
            'users_with_unusual_changes': int(unusual_device_changes),
            'status': 'OK' if unusual_device_changes < len(df) * 0.01 else 'WARNING'
        }
        
        ri_report['ip_consistency'] = {
            'check': 'IP address consistency per user',
            'users_with_unusual_changes': int(unusual_ip_changes),
            'status': 'OK' if unusual_ip_changes < len(df) * 0.02 else 'WARNING'
        }
        
        self.quality_report['referential_integrity'] = ri_report
        return ri_report
    
    def generate_report(self) -> Dict:
        """
        Generate a comprehensive quality control report.
        
        Returns:
            Complete quality report dictionary
        """
        logger.info("Generating comprehensive quality control report...")
        return self.quality_report


class DataLoader:
    """SQLAlchemy-based data loader for fintech transactions."""
    
    def __init__(self, database_url: str = 'sqlite:///data/fintech_transactions.db'):
        """
        Initialize the data loader.
        
        Args:
            database_url: Database connection URL
        """
        self.database_url = database_url
        self.engine = create_engine(database_url, echo=False)
        self.SessionLocal = sessionmaker(bind=self.engine)
        self.batch_id = str(datetime.utcnow().timestamp()).replace('.', '')
        logger.info(f"Initialized DataLoader with batch_id: {self.batch_id}")
    
    def setup_database(self) -> None:
        """Create all tables in the database."""
        logger.info("Setting up database schema...")
        Base.metadata.create_all(self.engine)
        logger.info("Database schema created successfully")
    
    def load_data(self, csv_path: str) -> Tuple[pd.DataFrame, int]:
        """
        Load CSV data into memory.
        
        Args:
            csv_path: Path to the CSV file
            
        Returns:
            Tuple of (DataFrame, record_count)
        """
        logger.info(f"Loading data from {csv_path}...")
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        
        df = pd.read_csv(csv_path)
        
        # Parse timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        logger.info(f"Loaded {len(df)} records from CSV")
        return df, len(df)
    
    def perform_quality_checks(self, df: pd.DataFrame, session: Session) -> Tuple[bool, Dict]:
        """
        Perform comprehensive quality control checks on the dataset.
        
        Args:
            df: DataFrame to validate
            session: SQLAlchemy Session
            
        Returns:
            Tuple of (success_flag, quality_report)
        """
        logger.info("Performing quality control checks...")
        
        qc = DataQualityControl(session)
        
        # Run all quality checks
        null_report = qc.check_null_values(df)
        schema_report = qc.validate_schema(df)
        ri_report = qc.check_referential_integrity(df)
        
        quality_report = qc.generate_report()
        
        # Determine overall success
        total_errors = len(quality_report['errors'])
        total_warnings = len(quality_report['warnings'])
        
        success = total_errors == 0
        
        logger.info(f"Quality checks complete: {total_errors} errors, {total_warnings} warnings")
        
        return success, quality_report
    
    def insert_data(self, df: pd.DataFrame, session: Session) -> int:
        """
        Insert validated data into the database.
        
        Args:
            df: DataFrame to insert
            session: SQLAlchemy Session
            
        Returns:
            Number of records inserted
        """
        logger.info(f"Inserting {len(df)} records into database...")
        
        batch_insert_size = 1000
        records_inserted = 0
        
        try:
            for i in range(0, len(df), batch_insert_size):
                batch = df.iloc[i:i+batch_insert_size]
                
                for _, row in batch.iterrows():
                    transaction = Transaction(
                        transaction_id=row['transaction_id'],
                        user_id=int(row['user_id']),
                        timestamp=row['timestamp'],
                        amount=float(row['amount']),
                        merchant_category=row['merchant_category'],
                        device_id=row['device_id'],
                        ip_address=row['ip_address'],
                        is_fraud=bool(row['is_fraud']),
                        batch_id=self.batch_id
                    )
                    session.add(transaction)
                
                session.commit()
                records_inserted += batch_insert_size
                
                if (i // batch_insert_size + 1) % 10 == 0:
                    logger.info(f"Inserted {records_inserted}/{len(df)} records...")
            
            # Handle remaining records
            remaining = len(df) % batch_insert_size
            if remaining > 0:
                records_inserted = records_inserted - batch_insert_size + remaining
            else:
                records_inserted = len(df)
            
            logger.info(f"Successfully inserted {len(df)} records")
            return len(df)
        
        except Exception as e:
            session.rollback()
            logger.error(f"Error inserting data: {str(e)}")
            raise
    
    def log_metadata(self, session: Session, csv_path: str, record_count: int,
                    quality_report: Dict, null_count: int, success: bool,
                    duration_seconds: float) -> None:
        """
        Log metadata about the data loading operation.
        
        Args:
            session: SQLAlchemy Session
            csv_path: Path to source CSV
            record_count: Total records processed
            quality_report: Quality control report
            null_count: Total null values found
            success: Whether the load was successful
            duration_seconds: Time taken for the operation
        """
        logger.info("Logging metadata to metadata_log table...")
        
        # Calculate error counts
        validation_errors = sum(
            col_info.get('violations', 0)
            for col_info in quality_report.get('schema_validation', {}).values()
        )
        
        referential_errors = sum(
            info.get('violations', 0)
            for info in quality_report.get('referential_integrity', {}).values()
        )
        
        # Create metadata log entry
        metadata_entry = MetadataLog(
            batch_id=self.batch_id,
            source_file=os.path.basename(csv_path),
            target_table='transactions',
            record_count=record_count,
            null_count=null_count,
            validation_errors=validation_errors,
            referential_errors=referential_errors,
            status=DataQualityStatus.SUCCESS if success else DataQualityStatus.FAILED,
            error_details=str(quality_report.get('errors', [])) if not success else None,
            duration_seconds=duration_seconds
        )
        
        session.add(metadata_entry)
        session.commit()
        
        logger.info(f"Metadata logged for batch_id: {self.batch_id}")
    
    def _create_failed_metadata_entry(self, session: Session, csv_path: str, 
                                     record_count: int, quality_report: Dict,
                                     error_message: str) -> None:
        """
        Create a metadata log entry for failed runs.
        
        Args:
            session: SQLAlchemy Session
            csv_path: Path to source CSV
            record_count: Total records processed (may be 0 on early failure)
            quality_report: Quality control report
            error_message: Primary error message to record
        """
        logger.info("Creating failed metadata entry...")
        
        try:
            # Ensure errors list exists
            if 'errors' not in quality_report:
                quality_report['errors'] = []
            
            # Add the error if not already present
            if error_message not in quality_report['errors']:
                quality_report['errors'].append(error_message)
            
            # Safe error count calculation
            validation_errors = sum(
                col_info.get('violations', 0)
                for col_info in quality_report.get('schema_validation', {}).values()
                if isinstance(col_info, dict)
            )
            
            referential_errors = sum(
                info.get('violations', 0)
                for info in quality_report.get('referential_integrity', {}).values()
                if isinstance(info, dict)
            )
            
            null_count = sum(
                check.get('null_count', 0)
                for check in quality_report.get('null_checks', {}).values()
                if isinstance(check, dict)
            )
            
            # Create minimal metadata entry
            metadata_entry = MetadataLog(
                batch_id=self.batch_id,
                source_file=os.path.basename(csv_path),
                target_table='transactions',
                record_count=max(0, record_count),
                null_count=null_count,
                validation_errors=validation_errors,
                referential_errors=referential_errors,
                status=DataQualityStatus.FAILED,
                error_details=str(quality_report.get('errors', [error_message])),
                duration_seconds=0.0
            )
            
            session.add(metadata_entry)
            session.commit()
            
            logger.info(f"Failed metadata entry created for batch_id: {self.batch_id} "
                       f"with error: {error_message}")
        
        except Exception as e:
            logger.error(f"Could not create metadata entry: {str(e)}")
            try:
                session.rollback()
            except Exception:
                pass
            raise
    
    def process_pipeline(self, csv_path: str) -> Dict:
        """
        Execute the complete data loading and validation pipeline.
        
        Args:
            csv_path: Path to the source CSV file
            
        Returns:
            Pipeline execution report
        """
        start_time = datetime.utcnow()
        session = self.SessionLocal()
        
        # Initialize default values for error cases
        record_count = 0
        records_inserted = 0
        null_count = 0
        load_success = False
        quality_report = {
            'null_checks': {},
            'schema_validation': {},
            'referential_integrity': {},
            'warnings': [],
            'errors': ['Pipeline not executed - unknown error']
        }
        
        try:
            # Setup database
            self.setup_database()
            
            # Load data
            try:
                df, record_count = self.load_data(csv_path)
                logger.info(f"Data load phase completed: {record_count} records loaded")
            except Exception as e:
                error_msg = f"Data loading failed: {str(e)}"
                logger.error(error_msg)
                quality_report['errors'] = [error_msg]
                duration_seconds = (datetime.utcnow() - start_time).total_seconds()
                self.log_metadata(session, csv_path, 0, quality_report, 0, False, duration_seconds)
                
                return {
                    'batch_id': self.batch_id,
                    'source_file': os.path.basename(csv_path),
                    'target_table': 'transactions',
                    'total_records': 0,
                    'records_inserted': 0,
                    'null_values': 0,
                    'success': False,
                    'duration_seconds': duration_seconds,
                    'quality_report': quality_report,
                    'error': error_msg
                }
            
            # Perform quality checks
            try:
                qc_success, quality_report = self.perform_quality_checks(df, session)
                logger.info(f"Quality control phase completed: success={qc_success}, "
                           f"errors={len(quality_report['errors'])}, "
                           f"warnings={len(quality_report['warnings'])}")
            except Exception as e:
                error_msg = f"Quality control checks failed: {str(e)}"
                logger.error(error_msg)
                quality_report['errors'].append(error_msg)
                qc_success = False
            
            # Count null values
            null_count = df.isnull().sum().sum()
            
            # Determine if data should be inserted
            has_critical_errors = len(quality_report['errors']) > 0
            
            try:
                if not has_critical_errors:
                    records_inserted = self.insert_data(df, session)
                    load_success = True
                    logger.info(f"Data insertion phase completed: {records_inserted} records inserted")
                else:
                    logger.warning(f"Skipping data insertion due to {len(quality_report['errors'])} "
                                 f"critical error(s): {quality_report['errors']}")
                    records_inserted = 0
                    load_success = False
            except Exception as e:
                error_msg = f"Data insertion failed: {str(e)}"
                logger.error(error_msg)
                quality_report['errors'].append(error_msg)
                records_inserted = 0
                load_success = False
                session.rollback()
            
            # Calculate duration
            duration_seconds = (datetime.utcnow() - start_time).total_seconds()
            
            # Log metadata (always log, even on failure)
            try:
                self.log_metadata(session, csv_path, record_count, quality_report,
                                null_count, load_success, duration_seconds)
                logger.info("Metadata logging phase completed successfully")
            except Exception as e:
                error_msg = f"Failed to log metadata: {str(e)}"
                logger.error(error_msg)
                # Try to create a minimal metadata entry
                try:
                    self._create_failed_metadata_entry(
                        session, csv_path, record_count, quality_report, error_msg
                    )
                except Exception as inner_e:
                    logger.critical(f"Failed to create metadata entry: {str(inner_e)}")
            
            # Generate execution report
            report = {
                'batch_id': self.batch_id,
                'source_file': os.path.basename(csv_path),
                'target_table': 'transactions',
                'total_records': record_count,
                'records_inserted': records_inserted,
                'null_values': null_count,
                'success': load_success,
                'duration_seconds': duration_seconds,
                'quality_report': quality_report
            }
            
            if load_success:
                logger.info("Pipeline execution completed successfully")
            else:
                logger.warning(f"Pipeline execution completed with failures: "
                              f"{len(quality_report['errors'])} errors")
            
            return report
        
        except Exception as e:
            error_msg = f"Unexpected pipeline error: {str(e)}"
            logger.error(error_msg, exc_info=True)
            
            # Final attempt to log the failure
            try:
                duration_seconds = (datetime.utcnow() - start_time).total_seconds()
                quality_report['errors'].append(error_msg)
                self._create_failed_metadata_entry(
                    session, csv_path, record_count, quality_report, error_msg
                )
            except Exception as log_error:
                logger.critical(f"Unable to log final error: {str(log_error)}")
            
            # Return error report
            return {
                'batch_id': self.batch_id,
                'source_file': os.path.basename(csv_path),
                'target_table': 'transactions',
                'total_records': record_count,
                'records_inserted': 0,
                'null_values': 0,
                'success': False,
                'duration_seconds': (datetime.utcnow() - start_time).total_seconds(),
                'quality_report': quality_report,
                'error': error_msg
            }
        
        finally:
            session.close()
    
    def get_database_stats(self) -> Dict:
        """
        Retrieve database statistics.
        
        Returns:
            Dictionary with database statistics
        """
        session = self.SessionLocal()
        
        try:
            total_transactions = session.query(func.count(Transaction.id)).scalar()
            total_fraud = session.query(func.count(Transaction.id)).filter(
                Transaction.is_fraud == True
            ).scalar()
            
            batch_logs = session.query(MetadataLog).all()
            
            stats = {
                'total_transactions': total_transactions,
                'total_fraud': total_fraud,
                'fraud_rate': (total_fraud / total_transactions * 100) if total_transactions > 0 else 0,
                'total_batches': len(batch_logs),
                'successful_batches': len([b for b in batch_logs if b.status == DataQualityStatus.SUCCESS]),
                'total_errors': sum(b.validation_errors + b.referential_errors for b in batch_logs)
            }
            
            return stats
        
        finally:
            session.close()


def main():
    """Main execution function."""
    # Create logs directory if it doesn't exist
    os.makedirs('logs', exist_ok=True)
    
    logger.info("="*80)
    logger.info("Starting Fintech Fraud & Risk Analytics - Data Loading Pipeline")
    logger.info("="*80)
    
    try:
        # Initialize data loader
        loader = DataLoader()
        
        # Process the synthetic data
        csv_path = 'data/synthetic_transactions.csv'
        report = loader.process_pipeline(csv_path)
        
        # Print execution report
        logger.info("\n" + "="*80)
        logger.info("PIPELINE EXECUTION REPORT")
        logger.info("="*80)
        logger.info(f"Batch ID: {report['batch_id']}")
        logger.info(f"Source File: {report['source_file']}")
        logger.info(f"Target Table: {report['target_table']}")
        logger.info(f"Total Records: {report['total_records']}")
        logger.info(f"Records Inserted: {report['records_inserted']}")
        logger.info(f"Null Values Found: {report['null_values']}")
        logger.info(f"Success: {report['success']}")
        logger.info(f"Duration: {report['duration_seconds']:.2f} seconds")
        
        # Print error details if present
        if 'error' in report:
            logger.error(f"\nPipeline Error: {report['error']}")
        
        # Print quality report summary
        logger.info("\n" + "="*80)
        logger.info("QUALITY CONTROL SUMMARY")
        logger.info("="*80)
        quality_report = report.get('quality_report', {})
        logger.info(f"Errors: {len(quality_report.get('errors', []))}")
        logger.info(f"Warnings: {len(quality_report.get('warnings', []))}")
        
        # Print detailed errors if any
        if quality_report.get('errors'):
            logger.error("\nQuality Control Errors:")
            for i, error in enumerate(quality_report['errors'], 1):
                logger.error(f"  {i}. {error}")
        
        # Print detailed warnings if any
        if quality_report.get('warnings'):
            logger.warning("\nQuality Control Warnings:")
            for i, warning in enumerate(quality_report['warnings'], 1):
                logger.warning(f"  {i}. {warning}")
        
        # Only print database statistics if records were inserted
        if report['records_inserted'] > 0:
            try:
                stats = loader.get_database_stats()
                logger.info("\n" + "="*80)
                logger.info("DATABASE STATISTICS")
                logger.info("="*80)
                logger.info(f"Total Transactions: {stats['total_transactions']}")
                logger.info(f"Total Fraud Cases: {stats['total_fraud']}")
                logger.info(f"Fraud Rate: {stats['fraud_rate']:.2f}%")
                logger.info(f"Total Batches Processed: {stats['total_batches']}")
                logger.info(f"Successful Batches: {stats['successful_batches']}")
                logger.info(f"Total Errors Across Batches: {stats['total_errors']}")
            except Exception as e:
                logger.error(f"Failed to retrieve database statistics: {str(e)}")
        else:
            logger.warning("No records were inserted - see quality control errors above")
        
        logger.info("\n" + "="*80)
        if report['success']:
            logger.info("Pipeline execution COMPLETED SUCCESSFULLY!")
        else:
            logger.warning("Pipeline execution COMPLETED WITH FAILURES - Check errors above")
        logger.info("="*80)
        
        # Return exit code based on success
        return 0 if report['success'] else 1
    
    except Exception as e:
        logger.error(f"Fatal error in pipeline: {str(e)}", exc_info=True)
        logger.info("\n" + "="*80)
        logger.error("Pipeline execution FAILED - Check error details above")
        logger.info("="*80)
        return 1


if __name__ == '__main__':
    main()
