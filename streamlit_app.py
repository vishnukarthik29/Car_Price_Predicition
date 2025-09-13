import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from tensorflow import keras
import plotly.express as px
import plotly.graph_objects as go
import os

# Page configuration
st.set_page_config(
    page_title="Car Purchase Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model and scalers
@st.cache_resource
def load_model_and_scalers():
    """Load the trained model and scalers"""
    try:
        # Try loading the new format first (.keras)
        if os.path.exists('car_purchase_model.keras'):
            model = keras.models.load_model('car_purchase_model.keras')
            model_path_used = 'car_purchase_model.keras'
        elif os.path.exists('car_purchase_model.h5'):
            model = keras.models.load_model('car_purchase_model.h5')
            model_path_used = 'car_purchase_model.h5'
        else:
            st.error("No model file found. Please run the training script first.")
            return None, None, None, None
        
        # Load scalers (new format with separate scalers)
        if os.path.exists('feature_scaler.pkl') and os.path.exists('target_scaler.pkl'):
            feature_scaler = joblib.load('feature_scaler.pkl')
            target_scaler = joblib.load('target_scaler.pkl')
            scalers_used = "feature_scaler.pkl & target_scaler.pkl"
        elif os.path.exists('scaler.pkl'):
            # Fallback to old format
            feature_scaler = joblib.load('scaler.pkl')
            target_scaler = None  # Old format didn't have target scaler
            scalers_used = "scaler.pkl (legacy)"
        else:
            st.error("No scaler files found. Please run the training script first.")
            return None, None, None, None
            
        return model, feature_scaler, target_scaler, f"Model: {model_path_used}, Scalers: {scalers_used}"
        
    except Exception as e:
        st.error(f"Error loading model and scalers: {str(e)}")
        return None, None, None, None

# Prediction function
def predict_car_purchase(model, feature_scaler, target_scaler, features):
    """Make prediction using the trained model"""
    try:
        # Scale the features
        features_scaled = feature_scaler.transform([features])
        
        # Make prediction
        prediction_scaled = model.predict(features_scaled, verbose=0)
        
        # If we have a target scaler, inverse transform the prediction
        if target_scaler is not None:
            prediction = target_scaler.inverse_transform(prediction_scaled.reshape(-1, 1))[0][0]
        else:
            prediction = prediction_scaled[0][0]
            
        return prediction
        
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None

# Main app
def main():
    st.title("🚗 Car Purchase Amount Prediction")
    st.markdown("---")
    
    # Load model and scalers
    model, feature_scaler, target_scaler, load_info = load_model_and_scalers()
    
    if model is None or feature_scaler is None:
        st.error("Please make sure the model files are in the same directory as this app.")
        st.info("Run the training script first to generate these files:")
        st.code("python train_model.py")
        st.info("The training script will create:")
        st.markdown("""
        - `car_purchase_model.keras` (recommended format)
        - `feature_scaler.pkl` (feature scaler)
        - `target_scaler.pkl` (target scaler)
        """)
        return
    
    # Display loading info
    with st.expander("📁 Loaded Files Info", expanded=False):
        st.info(load_info)
        st.success("✅ Model and scalers loaded successfully!")
        if target_scaler is not None:
            st.info("🎯 Using target scaling for improved predictions")
        else:
            st.warning("⚠️ Legacy mode: No target scaler found")
    
    # Sidebar for input features
    st.sidebar.header("Customer Information")
    
    # Input fields based on your dataset
    gender = st.sidebar.selectbox("Gender", ["Female (0)", "Male (1)"])
    gender_value = 0 if "Female" in gender else 1
    
    age = st.sidebar.slider("Age", min_value=18, max_value=80, value=35, step=1)
    
    annual_salary = st.sidebar.number_input(
        "Annual Salary ($)", 
        min_value=20000, 
        max_value=200000, 
        value=50000, 
        step=1000,
        format="%d"
    )
    
    credit_card_debt = st.sidebar.number_input(
        "Credit Card Debt ($)", 
        min_value=0, 
        max_value=50000, 
        value=5000, 
        step=500,
        format="%d"
    )
    
    net_worth = st.sidebar.number_input(
        "Net Worth ($)", 
        min_value=-100000, 
        max_value=1000000, 
        value=100000, 
        step=5000,
        format="%d"
    )
    
    # Create feature array
    features = [gender_value, age, annual_salary, credit_card_debt, net_worth]
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Customer Profile")
        
        # Display customer information
        profile_data = {
            "Feature": ["Gender", "Age", "Annual Salary", "Credit Card Debt", "Net Worth"],
            "Value": [
                "Female" if gender_value == 0 else "Male",
                f"{age} years",
                f"${annual_salary:,}",
                f"${credit_card_debt:,}",
                f"${net_worth:,}"
            ]
        }
        
        profile_df = pd.DataFrame(profile_data)
        st.table(profile_df)
        
        # Make prediction button
        if st.button("🔮 Predict Car Purchase Amount", type="primary"):
            with st.spinner("Making prediction..."):
                prediction = predict_car_purchase(model, feature_scaler, target_scaler, features)
                
                if prediction is not None:
                    st.success(f"Predicted Car Purchase Amount: **${prediction:,.2f}**")
                    
                    # Create a gauge chart for the prediction
                    max_gauge_value = max(80000, prediction * 1.2)  # Dynamic max value
                    
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number+delta",
                        value = prediction,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Predicted Purchase Amount ($)"},
                        delta = {'reference': annual_salary * 0.5, 'relative': True},
                        gauge = {
                            'axis': {'range': [None, max_gauge_value]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, max_gauge_value*0.33], 'color': "lightgray"},
                                {'range': [max_gauge_value*0.33, max_gauge_value*0.66], 'color': "gray"},
                                {'range': [max_gauge_value*0.66, max_gauge_value], 'color': "lightgreen"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': prediction
                            }
                        }
                    ))
                    
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Financial analysis
                    st.subheader("📊 Financial Analysis")
                    
                    purchase_to_salary_ratio = (prediction / annual_salary) * 100
                    purchase_to_networth_ratio = (prediction / max(abs(net_worth), 1)) * 100
                    
                    col_a, col_b, col_c = st.columns(3)
                    
                    with col_a:
                        st.metric(
                            "Purchase/Salary Ratio", 
                            f"{purchase_to_salary_ratio:.1f}%",
                            help="Percentage of annual salary"
                        )
                    
                    with col_b:
                        st.metric(
                            "Purchase/Net Worth Ratio", 
                            f"{purchase_to_networth_ratio:.1f}%",
                            help="Percentage of net worth"
                        )
                    
                    with col_c:
                        if purchase_to_salary_ratio < 30:
                            affordability = "High 🟢"
                        elif purchase_to_salary_ratio < 60:
                            affordability = "Medium 🟡"
                        else:
                            affordability = "Low 🔴"
                        st.metric("Affordability", affordability)
                    
                    # Additional insights
                    with st.expander("💡 Financial Insights", expanded=False):
                        st.write("**Recommendation Analysis:**")
                        
                        if purchase_to_salary_ratio < 30:
                            st.success("✅ This purchase appears very affordable relative to income.")
                        elif purchase_to_salary_ratio < 60:
                            st.warning("⚠️ This purchase is moderately expensive relative to income.")
                        else:
                            st.error("🚨 This purchase may strain the customer's finances.")
                        
                        if credit_card_debt > annual_salary * 0.2:
                            st.warning("⚠️ High credit card debt may affect purchasing power.")
                        
                        if net_worth < 0:
                            st.error("🚨 Negative net worth indicates financial risk.")
    
    with col2:
        st.subheader("📈 Feature Impact")
        
        # Create a simple feature importance visualization
        feature_names = ["Gender", "Age", "Annual Salary", "Credit Card Debt", "Net Worth"]
        # Normalize features for visualization
        normalized_values = [
            gender_value,
            age / 80,  # Normalize by max age
            min(annual_salary / 200000, 1.0),  # Normalize by max salary, cap at 1
            min(credit_card_debt / 50000, 1.0),  # Normalize by max debt, cap at 1
            max(min(net_worth / 500000, 1.0), -0.2)  # Normalize by 500k, allow negative but cap
        ]
        
        fig_features = px.bar(
            x=normalized_values,
            y=feature_names,
            orientation='h',
            title="Normalized Feature Values (0-1 scale)",
            color=normalized_values,
            color_continuous_scale="viridis",
            text=[f"{val:.2f}" for val in normalized_values]
        )
        fig_features.update_layout(height=400, showlegend=False)
        fig_features.update_traces(textposition='inside')
        st.plotly_chart(fig_features, use_container_width=True)
        
        # Model information
        st.subheader("🤖 Model Info")
        st.info(f"""
        **Model Type:** Artificial Neural Network (ANN)
        
        **Features Used:**
        - Gender (0: Female, 1: Male)
        - Age (years)
        - Annual Salary ($)
        - Credit Card Debt ($)
        - Net Worth ($)
        
        **Architecture:**
        - Input Layer
        - Hidden Layer 1: 128 neurons + ReLU + BatchNorm
        - Hidden Layer 2: 64 neurons + ReLU + BatchNorm
        - Hidden Layer 3: 32 neurons + ReLU + BatchNorm
        - Hidden Layer 4: 16 neurons + ReLU
        - Output Layer: 1 neuron (Regression)
        
        **Preprocessing:**
        - Feature scaling (StandardScaler)
        {"- Target scaling (StandardScaler)" if target_scaler else "- No target scaling (legacy mode)"}
        """)
    
    # Batch prediction section
    st.markdown("---")
    st.subheader("📋 Batch Prediction")
    
    uploaded_file = st.file_uploader("Upload CSV file for batch predictions", type=['csv'])
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write("**Uploaded data preview:**")
            st.dataframe(batch_df.head())
            
            if st.button("🔄 Generate Batch Predictions", type="secondary"):
                with st.spinner("Processing batch predictions..."):
                    # Make a copy to avoid modifying the original
                    working_df = batch_df.copy()
                    
                    # Clean and standardize column names
                    working_df.columns = working_df.columns.str.strip().str.lower().str.replace(' ', '_')
                    
                    # Define expected columns and their variations
                    column_mappings = {
                        'gender': ['gender', 'sex'],
                        'age': ['age'],
                        'annual_salary': ['annual_salary', 'salary', 'income', 'annual_income'],
                        'credit_card_debt': ['credit_card_debt', 'cc_debt', 'debt', 'credit_debt'],
                        'net_worth': ['net_worth', 'networth', 'worth']
                    }
                    
                    # Try to map columns
                    mapped_columns = {}
                    available_cols = list(working_df.columns)
                    
                    for target_col, variations in column_mappings.items():
                        found = False
                        for variation in variations:
                            if variation in available_cols:
                                mapped_columns[target_col] = variation
                                found = True
                                break
                        if not found:
                            # Try partial matching
                            for available_col in available_cols:
                                if any(var in available_col for var in variations):
                                    mapped_columns[target_col] = available_col
                                    found = True
                                    break
                    
                    st.write(f"**Column mapping:**")
                    for target, mapped in mapped_columns.items():
                        st.write(f"- {target} → {mapped}")
                    
                    missing_cols = [col for col in column_mappings.keys() if col not in mapped_columns]
                    
                    if missing_cols:
                        st.error(f"❌ Missing required columns: {missing_cols}")
                        st.info("**Required columns (with accepted variations):**")
                        for col, variations in column_mappings.items():
                            st.write(f"- **{col}**: {', '.join(variations)}")
                    else:
                        # Extract features in the correct order
                        feature_columns = [mapped_columns[col] for col in ['gender', 'age', 'annual_salary', 'credit_card_debt', 'net_worth']]
                        batch_features = working_df[feature_columns].values
                        
                        # Handle any missing values
                        if pd.isna(batch_features).any():
                            st.warning("⚠️ Found missing values, filling with column medians...")
                            batch_features = pd.DataFrame(batch_features).fillna(pd.DataFrame(batch_features).median()).values
                        
                        # Make predictions
                        try:
                            batch_features_scaled = feature_scaler.transform(batch_features)
                            batch_predictions_scaled = model.predict(batch_features_scaled, verbose=0)
                            
                            # Apply target scaler if available
                            if target_scaler is not None:
                                batch_predictions = target_scaler.inverse_transform(batch_predictions_scaled)
                            else:
                                batch_predictions = batch_predictions_scaled
                            
                            # Add predictions to original dataframe
                            result_df = batch_df.copy()
                            result_df['Predicted_Car_Purchase_Amount'] = batch_predictions.flatten()
                            
                            st.success("✅ Batch predictions completed!")
                            st.write("**Results preview:**")
                            st.dataframe(result_df.head(10))
                            
                            # Summary statistics
                            predictions = result_df['Predicted_Car_Purchase_Amount']
                            col_stats1, col_stats2, col_stats3 = st.columns(3)
                            
                            with col_stats1:
                                st.metric("Average Prediction", f"${predictions.mean():,.2f}")
                            with col_stats2:
                                st.metric("Min Prediction", f"${predictions.min():,.2f}")
                            with col_stats3:
                                st.metric("Max Prediction", f"${predictions.max():,.2f}")
                            
                            # Distribution plot
                            fig_dist = px.histogram(
                                result_df, 
                                x='Predicted_Car_Purchase_Amount',
                                title="Distribution of Predicted Car Purchase Amounts",
                                nbins=30
                            )
                            fig_dist.update_xaxis(title="Predicted Amount ($)")
                            fig_dist.update_yaxis(title="Count")
                            st.plotly_chart(fig_dist, use_container_width=True)
                            
                            # Download button for results
                            csv_result = result_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Complete Results",
                                data=csv_result,
                                file_name="car_purchase_predictions.csv",
                                mime="text/csv",
                                type="primary"
                            )
                            
                        except Exception as pred_error:
                            st.error(f"❌ Error during prediction: {str(pred_error)}")
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            st.info("Please ensure your CSV file is properly formatted and contains the required columns.")

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        🚗 Car Purchase Prediction App | Powered by TensorFlow & Streamlit
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()