"""
Fintech Risk Command Center - Streamlit Application
Real-time fraud detection and risk monitoring dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
import os
from datetime import datetime, timedelta
import time
import random
from typing import Dict, List, Optional, Tuple
import logging

# Set up logging
import os
log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, 'streamlit_app.log')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Import ML inference module
try:
    from scripts.ml_inference import FraudDetectionInference
    ML_AVAILABLE = True
    logger.info("ML inference module loaded successfully")
except ImportError as e:
    ML_AVAILABLE = False
    logger.warning(f"ML inference module not available: {e}. Some features will be limited.")

# Set page configuration
st.set_page_config(
    page_title="Fintech Risk Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 0.25rem solid #1f77b4;
    }
    .risk-high {
        color: #dc3545;
        font-weight: bold;
    }
    .risk-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .risk-low {
        color: #28a745;
        font-weight: bold;
    }
    .system-health-good {
        color: #28a745;
    }
    .system-health-warning {
        color: #ffc107;
    }
    .system-health-critical {
        color: #dc3545;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'detector' not in st.session_state:
    st.session_state.detector = None
if 'last_update' not in st.session_state:
    st.session_state.last_update = datetime.now()
if 'simulation_data' not in st.session_state:
    st.session_state.simulation_data = None

class RiskCommandCenter:
    """Main application class for the Fintech Risk Command Center."""

    def __init__(self):
        self.detector = None
        self.model_loaded = False
        self.load_ml_model()

    def load_ml_model(self):
        """Load the trained ML model for fraud detection."""
        logger.info("Attempting to load ML model")
        try:
            if ML_AVAILABLE:
                model_paths = {
                    'xgboost': '../models/xgboost_model.pkl',
                    'isolation_forest': '../models/isolation_forest_model.pkl',
                    'pipeline': '../models/feature_engineering_pipeline.pkl',
                    'metadata': '../models/ml_models_metadata.json'
                }

                # Check if all model files exist
                missing_files = [k for k, v in model_paths.items() if not os.path.exists(v)]
                if missing_files:
                    logger.warning(f"Missing model files: {', '.join(missing_files)}")
                    st.sidebar.warning(f"⚠️ Missing model files: {', '.join(missing_files)}")
                    st.sidebar.info("💡 Run ML training first: `python scripts/ml_training.py`")
                    return

                self.detector = FraudDetectionInference(
                    xgboost_path=model_paths['xgboost'],
                    isolation_forest_path=model_paths['isolation_forest'],
                    pipeline_path=model_paths['pipeline'],
                    metadata_path=model_paths['metadata']
                )
                self.model_loaded = True
                logger.info("ML model loaded successfully")
                st.sidebar.success("✅ ML Model Loaded Successfully")
            else:
                logger.error("ML inference module not found")
                st.sidebar.error("❌ ML inference module not found")
        except Exception as e:
            logger.error(f"Error loading ML model: {str(e)}")
            st.sidebar.error(f"❌ Error loading ML model: {str(e)}")
            self.model_loaded = False

    def generate_sample_data(self, n_transactions: int = 100) -> pd.DataFrame:
        """Generate sample transaction data for demonstration."""
        np.random.seed(42)

        # Sample data parameters
        merchants = ['Electronics', 'Grocery', 'Restaurant', 'Travel', 'Luxury Goods',
                    'Healthcare', 'Entertainment', 'Gas Station', 'Online Retail', 'Subscription']
        devices = [f'DEV_{i:06d}' for i in range(1000)]
        ips = [f'{np.random.randint(1,255)}.{np.random.randint(0,255)}.{np.random.randint(0,255)}.{np.random.randint(0,255)}' for _ in range(500)]

        # Generate transactions
        data = []
        base_time = datetime.now() - timedelta(hours=24)

        for i in range(n_transactions):
            timestamp = base_time + timedelta(minutes=np.random.randint(0, 1440))
            amount = np.random.exponential(500) + 50  # Skewed distribution
            merchant = np.random.choice(merchants)
            device_id = np.random.choice(devices)
            ip_address = np.random.choice(ips)
            user_id = np.random.randint(1000, 9999)

            # Add some fraudulent patterns
            is_fraud = 0
            if amount > 5000 and merchant in ['Luxury Goods', 'Wire Transfer']:
                is_fraud = 1 if np.random.random() < 0.8 else 0
            elif np.random.random() < 0.02:  # 2% base fraud rate
                is_fraud = 1

            data.append({
                'transaction_id': f'txn_{i:06d}',
                'user_id': user_id,
                'timestamp': timestamp,
                'amount': round(amount, 2),
                'merchant_category': merchant,
                'device_id': device_id,
                'ip_address': ip_address,
                'is_fraud': is_fraud
            })

        df = pd.DataFrame(data)
        return df

    def simulate_incoming_transactions(self, n_new: int = 50) -> pd.DataFrame:
        """Simulate new incoming transactions for real-time processing."""
        new_data = self.generate_sample_data(n_new)

        # Add some real-time characteristics
        now = datetime.now()
        new_data['timestamp'] = [now - timedelta(minutes=i) for i in range(n_new)]

        return new_data

    def score_transactions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score transactions using the ML model."""
        if not self.model_loaded or self.detector is None:
            # Return mock scores if model not available
            df = df.copy()
            df['risk_score'] = np.random.beta(2, 5, len(df))  # Skewed towards low risk
            df['fraud_flag'] = (df['risk_score'] > 0.7).astype(int)
            df['risk_level'] = df['risk_score'].apply(self.get_risk_level)
            df['explanation'] = df.apply(self.generate_mock_explanation, axis=1)
            return df

        try:
            # Prepare features for ML scoring
            features_df = df.copy()

            # Add required features if missing (mock data for demo)
            if 'hour_of_day' not in features_df.columns:
                features_df['hour_of_day'] = features_df['timestamp'].dt.hour

            # Score transactions
            results = []
            for _, row in features_df.iterrows():
                transaction_dict = row.to_dict()
                # Remove non-feature columns
                for col in ['transaction_id', 'timestamp', 'is_fraud']:
                    transaction_dict.pop(col, None)

                try:
                    result = self.detector.score_transaction(transaction_dict)
                    results.append(result)
                except Exception as e:
                    # Fallback to mock scoring
                    mock_result = {
                        'risk_score': np.random.beta(2, 5),
                        'fraud_flag': 0,
                        'risk_level': 'Low',
                        'explanation': 'Mock scoring due to model error'
                    }
                    results.append(mock_result)

            # Add results to dataframe
            results_df = pd.DataFrame(results)
            scored_df = pd.concat([df.reset_index(drop=True), results_df], axis=1)

            return scored_df

        except Exception as e:
            st.error(f"Error scoring transactions: {str(e)}")
            # Return original dataframe with mock scores
            df = df.copy()
            df['risk_score'] = np.random.beta(2, 5, len(df))
            df['fraud_flag'] = (df['risk_score'] > 0.7).astype(int)
            df['risk_level'] = df['risk_score'].apply(self.get_risk_level)
            df['explanation'] = df.apply(self.generate_mock_explanation, axis=1)
            return df

    def get_risk_level(self, risk_score: float) -> str:
        """Convert risk score to risk level category."""
        if risk_score >= 0.8:
            return "Very High"
        elif risk_score >= 0.6:
            return "High"
        elif risk_score >= 0.4:
            return "Medium"
        elif risk_score >= 0.2:
            return "Low"
        else:
            return "Very Low"

    def generate_mock_explanation(self, row) -> str:
        """Generate mock explanation for risk score."""
        reasons = []
        if row['amount'] > 1000:
            reasons.append("high transaction amount")
        if row['merchant_category'] in ['Luxury Goods', 'Wire Transfer']:
            reasons.append("high-risk merchant category")
        if len(reasons) == 0:
            reasons.append("unusual transaction pattern")

        return f"Risk due to: {', '.join(reasons)}"

    def get_system_health(self) -> Dict:
        """Get current system health metrics."""
        health = {
            'model_status': 'Operational' if self.model_loaded else 'Offline',
            'last_update': st.session_state.last_update,
            'uptime': '99.9%',
            'latency': '<50ms' if self.model_loaded else 'N/A',
            'accuracy': '94%' if self.model_loaded else 'N/A'
        }

        # Color coding for health status
        if self.model_loaded:
            health['status_color'] = 'system-health-good'
        else:
            health['status_color'] = 'system-health-critical'

        return health

# Initialize the application
@st.cache_resource
def get_app():
    return RiskCommandCenter()

app = get_app()

def main():
    """Main Streamlit application."""

    # Header
    st.markdown('<h1 class="main-header">🛡️ Fintech Risk Command Center</h1>', unsafe_allow_html=True)
    st.markdown("---")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Control Panel")

        # System Health
        health = app.get_system_health()
        st.subheader("🔍 System Health")
        st.markdown(f"<span class='{health['status_color']}'>● {health['model_status']}</span>", unsafe_allow_html=True)
        st.caption(f"Last Update: {health['last_update'].strftime('%H:%M:%S')}")
        st.caption(f"Uptime: {health['uptime']}")
        st.caption(f"Latency: {health['latency']}")

        st.markdown("---")

        # Simulation Controls
        st.subheader("🎮 Simulation")
        if st.button("🚀 Run Detection Pipeline", type="primary", use_container_width=True):
            with st.spinner("Processing new transactions..."):
                time.sleep(2)  # Simulate processing time
                new_transactions = app.simulate_incoming_transactions(50)
                scored_transactions = app.score_transactions(new_transactions)
                st.session_state.simulation_data = scored_transactions
                st.session_state.last_update = datetime.now()
                st.success("✅ Pipeline executed successfully!")
                st.rerun()

        # Refresh Data
        if st.button("🔄 Refresh Dashboard", use_container_width=True):
            st.session_state.last_update = datetime.now()
            st.rerun()

    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["📊 Risk Dashboard", "🔍 Transaction Explorer", "📈 Analytics Dashboard"])

    # Tab 1: Risk Dashboard
    with tab1:
        st.header("📊 Risk Dashboard")
        st.markdown("Real-time monitoring of transaction volume, fraud detection, and system performance.")

        # Generate or use simulation data
        if st.session_state.simulation_data is None:
            dashboard_data = app.generate_sample_data(1000)
            dashboard_data = app.score_transactions(dashboard_data)
        else:
            dashboard_data = st.session_state.simulation_data

        # Key Metrics Row
        col1, col2, col3, col4 = st.columns(4)

        total_transactions = len(dashboard_data)
        fraud_cases = dashboard_data['fraud_flag'].sum()
        fraud_rate = (fraud_cases / total_transactions) * 100
        avg_risk_score = dashboard_data['risk_score'].mean()

        with col1:
            st.metric("Total Transactions", f"{total_transactions:,}", "↗️ +12%")

        with col2:
            st.metric("Fraud Cases Detected", f"{fraud_cases:,}", f"⚠️ {fraud_rate:.1f}% rate")

        with col3:
            st.metric("Average Risk Score", f"{avg_risk_score:.2f}", "📈 +0.05")

        with col4:
            health_status = "🟢 Good" if app.model_loaded else "🔴 Offline"
            st.metric("System Health", health_status)

        st.markdown("---")

        # Risk Distribution
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🎯 Risk Score Distribution")
            fig_risk = px.histogram(
                dashboard_data,
                x='risk_score',
                nbins=20,
                title="Risk Score Distribution",
                color_discrete_sequence=['#1f77b4']
            )
            fig_risk.update_layout(height=300)
            st.plotly_chart(fig_risk, use_container_width=True)

        with col2:
            st.subheader("⚠️ Fraud Cases by Risk Level")
            risk_counts = dashboard_data['risk_level'].value_counts()
            fig_pie = px.pie(
                values=risk_counts.values,
                names=risk_counts.index,
                title="Risk Level Distribution",
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            fig_pie.update_layout(height=300)
            st.plotly_chart(fig_pie, use_container_width=True)

        # Recent Transactions Table
        st.subheader("🕒 Recent High-Risk Transactions")
        high_risk = dashboard_data[dashboard_data['risk_score'] > 0.6].head(10)
        if len(high_risk) > 0:
            st.dataframe(
                high_risk[['timestamp', 'amount', 'merchant_category', 'risk_score', 'risk_level', 'explanation']],
                use_container_width=True,
                column_config={
                    'timestamp': st.column_config.DatetimeColumn('Time'),
                    'amount': st.column_config.NumberColumn('Amount', format="$%.2f"),
                    'risk_score': st.column_config.NumberColumn('Risk Score', format="%.2f"),
                }
            )
        else:
            st.info("No high-risk transactions detected in recent data.")

    # Tab 2: Transaction Explorer
    with tab2:
        st.header("🔍 Transaction Explorer")
        st.markdown("Filter and analyze transactions to reduce manual review time.")

        # Generate sample data if needed
        if st.session_state.simulation_data is None:
            explorer_data = app.generate_sample_data(500)
            explorer_data = app.score_transactions(explorer_data)
        else:
            explorer_data = st.session_state.simulation_data.copy()

        # Filters
        col1, col2, col3 = st.columns(3)

        with col1:
            risk_filter = st.selectbox(
                "Filter by Risk Level",
                ["All", "Very High", "High", "Medium", "Low", "Very Low"],
                index=0
            )

        with col2:
            amount_range = st.slider(
                "Transaction Amount Range",
                min_value=float(explorer_data['amount'].min()),
                max_value=float(explorer_data['amount'].max()),
                value=(float(explorer_data['amount'].min()), float(explorer_data['amount'].max()))
            )

        with col3:
            merchant_filter = st.multiselect(
                "Merchant Categories",
                options=sorted(explorer_data['merchant_category'].unique()),
                default=sorted(explorer_data['merchant_category'].unique())[:3]
            )

        # Apply filters
        filtered_data = explorer_data.copy()

        if risk_filter != "All":
            filtered_data = filtered_data[filtered_data['risk_level'] == risk_filter]

        filtered_data = filtered_data[
            (filtered_data['amount'] >= amount_range[0]) &
            (filtered_data['amount'] <= amount_range[1])
        ]

        if merchant_filter:
            filtered_data = filtered_data[filtered_data['merchant_category'].isin(merchant_filter)]

        # Results summary
        st.subheader(f"📋 Filtered Results ({len(filtered_data)} transactions)")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Amount", f"${filtered_data['amount'].sum():,.2f}")
        with col2:
            fraud_count = filtered_data['fraud_flag'].sum()
            st.metric("Fraud Cases", f"{fraud_count}")
        with col3:
            avg_risk = filtered_data['risk_score'].mean()
            st.metric("Avg Risk Score", f"{avg_risk:.2f}")

        # Data table with expandable details
        st.subheader("🔍 Transaction Details")

        # Format data for display
        display_data = filtered_data[[
            'timestamp', 'amount', 'merchant_category', 'risk_score',
            'risk_level', 'fraud_flag', 'explanation'
        ]].copy()

        # Color coding for risk levels
        def color_risk_level(val):
            colors = {
                'Very High': 'background-color: #ffcccc',
                'High': 'background-color: #ffe6cc',
                'Medium': 'background-color: #ffffcc',
                'Low': 'background-color: #e6ffcc',
                'Very Low': 'background-color: #ccffcc'
            }
            return colors.get(val, '')

        styled_df = display_data.style.applymap(color_risk_level, subset=['risk_level'])

        st.dataframe(
            styled_df,
            use_container_width=True,
            column_config={
                'timestamp': st.column_config.DatetimeColumn('Time'),
                'amount': st.column_config.NumberColumn('Amount', format="$%.2f"),
                'risk_score': st.column_config.NumberColumn('Risk Score', format="%.3f"),
                'fraud_flag': st.column_config.NumberColumn('Fraud Flag', format="%d"),
            }
        )

        # Export functionality
        if st.button("📥 Export Filtered Results"):
            csv = filtered_data.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"fraud_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

    # Tab 3: Analytics Dashboard
    with tab3:
        st.header("📈 Analytics Dashboard")
        st.markdown("Advanced visualizations for fraud pattern analysis.")

        # Generate analytics data
        analytics_data = app.generate_sample_data(2000)
        analytics_data = app.score_transactions(analytics_data)

        # Add geographical data (mock)
        countries = ['USA', 'Canada', 'UK', 'Germany', 'France', 'Australia', 'Japan', 'Brazil']
        analytics_data['country'] = np.random.choice(countries, len(analytics_data))
        analytics_data['latitude'] = np.random.uniform(-90, 90, len(analytics_data))
        analytics_data['longitude'] = np.random.uniform(-180, 180, len(analytics_data))

        # Row 1: Geographical Fraud Heatmap
        st.subheader("🌍 Geographical Fraud Distribution")

        fraud_data = analytics_data[analytics_data['fraud_flag'] == 1]

        if len(fraud_data) > 0:
            fig_map = px.scatter_mapbox(
                fraud_data,
                lat='latitude',
                lon='longitude',
                color='risk_score',
                size='amount',
                hover_name='country',
                hover_data=['amount', 'merchant_category', 'risk_level'],
                color_continuous_scale="RdYlGn_r",
                zoom=1,
                title="Fraud Cases by Location"
            )
            fig_map.update_layout(
                mapbox_style="carto-positron",
                height=400
            )
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.info("No fraud cases detected for geographical analysis.")

        # Row 2: Hourly Transaction Patterns
        st.subheader("⏰ Hourly Transaction Patterns")

        # Add hour column
        analytics_data['hour'] = analytics_data['timestamp'].dt.hour

        # Create subplot
        fig_hourly = make_subplots(
            rows=2, cols=2,
            subplot_titles=("Transaction Volume by Hour", "Fraud Cases by Hour",
                          "Average Risk Score by Hour", "High-Risk Transactions by Hour"),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )

        # Transaction volume by hour
        hourly_volume = analytics_data.groupby('hour').size()
        fig_hourly.add_trace(
            go.Bar(x=hourly_volume.index, y=hourly_volume.values, name="Volume"),
            row=1, col=1
        )

        # Fraud cases by hour
        hourly_fraud = analytics_data[analytics_data['fraud_flag'] == 1].groupby('hour').size()
        fig_hourly.add_trace(
            go.Bar(x=hourly_fraud.index, y=hourly_fraud.values, name="Fraud Cases",
                  marker_color='red'),
            row=1, col=2
        )

        # Average risk score by hour
        hourly_risk = analytics_data.groupby('hour')['risk_score'].mean()
        fig_hourly.add_trace(
            go.Scatter(x=hourly_risk.index, y=hourly_risk.values, mode='lines+markers',
                      name="Avg Risk Score", line=dict(color='orange')),
            row=2, col=1
        )

        # High-risk transactions by hour
        hourly_high_risk = analytics_data[analytics_data['risk_score'] > 0.6].groupby('hour').size()
        fig_hourly.add_trace(
            go.Bar(x=hourly_high_risk.index, y=hourly_high_risk.values, name="High Risk",
                  marker_color='darkred'),
            row=2, col=2
        )

        fig_hourly.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig_hourly, use_container_width=True)

        # Row 3: Merchant Category Analysis
        st.subheader("🏪 Merchant Category Risk Analysis")

        col1, col2 = st.columns(2)

        with col1:
            # Fraud rate by merchant
            merchant_fraud = analytics_data.groupby('merchant_category').agg({
                'fraud_flag': ['count', 'sum', 'mean']
            }).round(3)
            merchant_fraud.columns = ['total', 'fraud_cases', 'fraud_rate']
            merchant_fraud = merchant_fraud.sort_values('fraud_rate', ascending=False)

            fig_merchant = px.bar(
                merchant_fraud,
                x=merchant_fraud.index,
                y='fraud_rate',
                title="Fraud Rate by Merchant Category",
                color='fraud_rate',
                color_continuous_scale='Reds'
            )
            fig_merchant.update_layout(height=300)
            st.plotly_chart(fig_merchant, use_container_width=True)

        with col2:
            # Risk score distribution by merchant
            fig_box = px.box(
                analytics_data,
                x='merchant_category',
                y='risk_score',
                title="Risk Score Distribution by Merchant",
                color='merchant_category'
            )
            fig_box.update_layout(height=300, showlegend=False)
            st.plotly_chart(fig_box, use_container_width=True)

if __name__ == "__main__":
    main()