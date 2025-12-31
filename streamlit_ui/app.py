"""
Streamlit UI for Churn Prediction Service.
"""
import os
import json
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import streamlit as st
from sqlalchemy import create_engine, text

# Configuration
API_URL = os.getenv("API_URL", "http://ml_service:8000")
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://churn_user:churn_password@postgres:5432/churn_db"
)

# Page configuration
st.set_page_config(
    page_title="🔮 Churn Prediction Service",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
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
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .risk-high { color: #ff4b4b; font-weight: bold; }
    .risk-medium { color: #ffa500; font-weight: bold; }
    .risk-low { color: #00cc00; font-weight: bold; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
</style>
""", unsafe_allow_html=True)


def get_db_connection():
    """Get database connection."""
    try:
        engine = create_engine(DATABASE_URL)
        return engine
    except Exception as e:
        st.error(f"Database connection error: {e}")
        return None


def fetch_predictions_history(limit=100):
    """Fetch predictions from database."""
    engine = get_db_connection()
    if engine is None:
        return pd.DataFrame()
    
    try:
        query = f"""
            SELECT 
                prediction_id,
                customer_id,
                churn_probability,
                churn_prediction,
                risk_level,
                model_version,
                source,
                created_at
            FROM predictions
            ORDER BY created_at DESC
            LIMIT {limit}
        """
        df = pd.read_sql(query, engine)
        return df
    except Exception as e:
        st.error(f"Error fetching predictions: {e}")
        return pd.DataFrame()


def fetch_stats():
    """Fetch prediction statistics."""
    engine = get_db_connection()
    if engine is None:
        return {}
    
    try:
        with engine.connect() as conn:
            # Total predictions
            total = conn.execute(text("SELECT COUNT(*) FROM predictions")).scalar() or 0
            
            # Risk distribution
            risk_query = text("""
                SELECT risk_level, COUNT(*) as count 
                FROM predictions 
                GROUP BY risk_level
            """)
            risk_data = conn.execute(risk_query).fetchall()
            risk_dist = {row[0]: row[1] for row in risk_data}
            
            # Average probability
            avg_prob = conn.execute(
                text("SELECT AVG(churn_probability) FROM predictions")
            ).scalar() or 0
            
            # Predictions today
            today = datetime.now().date()
            today_count = conn.execute(
                text(f"SELECT COUNT(*) FROM predictions WHERE DATE(created_at) = '{today}'")
            ).scalar() or 0
            
            return {
                "total": total,
                "risk_distribution": risk_dist,
                "avg_probability": avg_prob,
                "today_count": today_count
            }
    except Exception as e:
        st.error(f"Error fetching stats: {e}")
        return {}


def make_prediction(customer_data):
    """Make prediction via API."""
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=customer_data,
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API error: {e}")
        return None


def check_api_health():
    """Check API health."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.json()
    except:
        return None


# Main app
def main():
    # Header
    st.markdown('<h1 class="main-header">🔮 Churn Prediction Service</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/150x50?text=ChurnML", width=150)
        st.markdown("---")
        
        # API Health
        health = check_api_health()
        if health:
            st.success("✅ API Connected")
            st.caption(f"Model: v{health.get('version', 'N/A')}")
        else:
            st.error("❌ API Unavailable")
        
        st.markdown("---")
        st.markdown("### 📊 Quick Stats")
        
        stats = fetch_stats()
        if stats:
            st.metric("Total Predictions", stats.get("total", 0))
            st.metric("Today's Predictions", stats.get("today_count", 0))
            st.metric("Avg Churn Prob", f"{stats.get('avg_probability', 0):.1%}")
        
        st.markdown("---")
        st.markdown("### 🔗 Links")
        st.markdown("- [API Docs](/docs)")
        st.markdown("- [Grafana](/grafana)")
        st.markdown("- [Airflow](/airflow)")
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["🎯 Predict", "📈 Analytics", "📋 History"])
    
    # Tab 1: Prediction
    with tab1:
        st.markdown("### Make a Churn Prediction")
        st.markdown("Enter customer information to predict churn probability.")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Customer Info**")
            customer_id = st.text_input("Customer ID", value="CUST-001")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
        
        with col2:
            st.markdown("**Services**")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        
        with col3:
            st.markdown("**Billing**")
            tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
            total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 500.0)
        
        st.markdown("---")
        
        if st.button("🔮 Predict Churn", type="primary", use_container_width=True):
            customer_data = {
                "customer_id": customer_id,
                "gender": gender,
                "SeniorCitizen": senior_citizen,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges
            }
            
            with st.spinner("Making prediction..."):
                result = make_prediction(customer_data)
            
            if result:
                st.markdown("### Prediction Result")
                
                col1, col2, col3, col4 = st.columns(4)
                
                risk_color = {
                    "low": "🟢",
                    "medium": "🟡",
                    "high": "🔴"
                }
                
                with col1:
                    st.metric(
                        "Churn Probability",
                        f"{result['churn_probability']:.1%}"
                    )
                
                with col2:
                    risk = result['risk_level']
                    st.metric(
                        "Risk Level",
                        f"{risk_color.get(risk, '⚪')} {risk.upper()}"
                    )
                
                with col3:
                    st.metric(
                        "Prediction",
                        "CHURN" if result['churn_prediction'] else "RETAIN"
                    )
                
                with col4:
                    st.metric("Model Version", result['model_version'])
                
                # Gauge chart
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=result['churn_probability'] * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Churn Probability (%)"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 30], 'color': "lightgreen"},
                            {'range': [30, 70], 'color': "yellow"},
                            {'range': [70, 100], 'color': "salmon"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                # Recommendations
                st.markdown("### 💡 Recommendations")
                if result['risk_level'] == "high":
                    st.error("""
                    **High Risk Customer** - Immediate action required:
                    - Reach out with retention offer (discount/upgrade)
                    - Schedule a customer success call
                    - Review recent support tickets
                    """)
                elif result['risk_level'] == "medium":
                    st.warning("""
                    **Medium Risk Customer** - Monitor closely:
                    - Send engagement email with value proposition
                    - Offer loyalty rewards
                    - Survey for satisfaction feedback
                    """)
                else:
                    st.success("""
                    **Low Risk Customer** - Healthy engagement:
                    - Continue standard engagement
                    - Consider for upsell opportunities
                    - Use as reference for testimonials
                    """)
    
    # Tab 2: Analytics
    with tab2:
        st.markdown("### 📈 Prediction Analytics")
        
        # Fetch data
        df = fetch_predictions_history(500)
        
        if df.empty:
            st.info("No predictions yet. Make some predictions first!")
        else:
            # KPIs
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Predictions", len(df))
            
            with col2:
                high_risk = len(df[df['risk_level'] == 'high'])
                st.metric("High Risk", high_risk)
            
            with col3:
                avg_prob = df['churn_probability'].mean()
                st.metric("Avg Probability", f"{avg_prob:.1%}")
            
            with col4:
                churn_rate = df['churn_prediction'].mean()
                st.metric("Predicted Churn Rate", f"{churn_rate:.1%}")
            
            st.markdown("---")
            
            # Charts
            col1, col2 = st.columns(2)
            
            with col1:
                # Risk distribution pie
                risk_counts = df['risk_level'].value_counts()
                fig = px.pie(
                    values=risk_counts.values,
                    names=risk_counts.index,
                    title="Risk Level Distribution",
                    color=risk_counts.index,
                    color_discrete_map={
                        'low': '#00cc00',
                        'medium': '#ffa500',
                        'high': '#ff4b4b'
                    }
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Probability histogram
                fig = px.histogram(
                    df,
                    x='churn_probability',
                    nbins=20,
                    title="Churn Probability Distribution",
                    labels={'churn_probability': 'Churn Probability'}
                )
                fig.add_vline(x=0.5, line_dash="dash", line_color="red")
                st.plotly_chart(fig, use_container_width=True)
            
            # Time series
            if 'created_at' in df.columns:
                df['created_at'] = pd.to_datetime(df['created_at'])
                df['date'] = df['created_at'].dt.date
                
                daily_stats = df.groupby('date').agg({
                    'prediction_id': 'count',
                    'churn_probability': 'mean'
                }).reset_index()
                daily_stats.columns = ['date', 'predictions', 'avg_probability']
                
                fig = px.line(
                    daily_stats,
                    x='date',
                    y='predictions',
                    title="Daily Prediction Volume",
                    markers=True
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Source distribution
            col1, col2 = st.columns(2)
            
            with col1:
                source_counts = df['source'].value_counts()
                fig = px.bar(
                    x=source_counts.index,
                    y=source_counts.values,
                    title="Predictions by Source",
                    labels={'x': 'Source', 'y': 'Count'}
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Model version distribution
                version_counts = df['model_version'].value_counts()
                fig = px.bar(
                    x=version_counts.index,
                    y=version_counts.values,
                    title="Predictions by Model Version",
                    labels={'x': 'Model Version', 'y': 'Count'}
                )
                st.plotly_chart(fig, use_container_width=True)
    
    # Tab 3: History
    with tab3:
        st.markdown("### 📋 Prediction History")
        
        # Filters
        col1, col2, col3 = st.columns(3)
        
        with col1:
            filter_risk = st.multiselect(
                "Filter by Risk Level",
                ["low", "medium", "high"],
                default=["low", "medium", "high"]
            )
        
        with col2:
            filter_source = st.multiselect(
                "Filter by Source",
                ["api", "kafka", "batch"],
                default=["api", "kafka", "batch"]
            )
        
        with col3:
            limit = st.selectbox("Limit", [50, 100, 200, 500], index=1)
        
        # Fetch and filter data
        df = fetch_predictions_history(limit)
        
        if not df.empty:
            df_filtered = df[
                (df['risk_level'].isin(filter_risk)) &
                (df['source'].isin(filter_source))
            ]
            
            # Add color coding
            def color_risk(val):
                colors = {
                    'low': 'background-color: #90EE90',
                    'medium': 'background-color: #FFD700',
                    'high': 'background-color: #FF6B6B'
                }
                return colors.get(val, '')
            
            st.dataframe(
                df_filtered.style.applymap(color_risk, subset=['risk_level']),
                use_container_width=True,
                height=400
            )
            
            # Download button
            csv = df_filtered.to_csv(index=False)
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        else:
            st.info("No predictions found.")


if __name__ == "__main__":
    main()
