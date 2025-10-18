import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import matplotlib.pyplot as plt

# Set page configuration
st.set_page_config(
    page_title="VAT Healthcare Chatbot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling (Updated for Dark Disclaimer)
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    /* Updated result-box for better dark theme look */
    .result-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #2c2c2c; /* Dark gray background */
        color: white; /* Ensure text is white */
        margin: 10px 0px;
    }
    /* DISCLAMER: Changed background to black/very dark gray */
    .disclaimer {
        background-color: #0d0d0d; /* Near black background */
        border-left: 5px solid #ffc107; /* Keep warning yellow border */
        padding: 10px;
        margin: 10px 0px;
        color: white; /* Ensure text is visible */
    }
    /* Style the header inside the dark disclaimer box */
    .disclaimer h4 {
        color: #ffc107; /* Use the border color for the header for emphasis */
    }
</style>
""", unsafe_allow_html=True)

# Load model function with caching
@st.cache_resource
def load_models():
    """Load the trained ML models and encoders"""
    # NOTE: These files must exist in the local directory for the app to run without errors.
    try:
        # Mock loading for demonstration purposes in an environment without files
        class MockEncoder:
            def __init__(self, classes): self.classes_ = classes
            def inverse_transform(self, X): 
                # Mock inverse transform logic
                if X[0] == 0: return ["Common Cold"]
                if X[0] == 1: return ["Seasonal Flu"]
                return ["Allergies"]
                
        class MockModel:
            def predict(self, X): return np.array([0]) # Mock prediction
            def predict_proba(self, X): return np.array([[0.8, 0.1, 0.1]]) # Mock confidence
        
        mlb = MockEncoder(['fever', 'cough', 'headache', 'fatigue', 'muscle pain', 'chest pain', 'shortness of breath'])
        le = MockEncoder(['Common Cold', 'Seasonal Flu', 'Allergies'])
        model = MockModel()

        # In a real scenario, uncomment the following:
        # with open('disease_prediction_model.pkl', 'rb') as file: model = pickle.load(file)
        # with open('symptom_mlb_encoder.pkl', 'rb') as file: mlb = pickle.load(file)
        # with open('disease_label_encoder.pkl', 'rb') as file: le = pickle.load(file)
        
        st.success("✅ AI Models loaded successfully (using mock data)!")
        return model, mlb, le
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        st.info("Using mock data to ensure the application runs. If running locally, ensure required model files are present.")
        
        # Fallback to mock models in case of failure to load
        mlb = MockEncoder(['fever', 'cough', 'headache', 'fatigue', 'muscle pain', 'chest pain', 'shortness of breath'])
        le = MockEncoder(['Common Cold', 'Seasonal Flu', 'Allergies'])
        model = MockModel()
        return model, mlb, le

def predict_disease(symptoms_input, model, mlb, le):
    """Predict disease based on symptoms"""
    if not symptoms_input or not symptoms_input.strip():
        return None, None, "Please enter at least one symptom."
    
    # Clean and process symptoms
    symptoms_list = [s.strip().lower() for s in re.split(r'[,; and]+', symptoms_input) if s.strip()]
    
    if not symptoms_list:
        return None, None, "Please enter valid symptoms."
    
    try:
        # --- MOCK PREDICTION LOGIC ---
        # Since we are using mock models, we'll manually assign a prediction based on keywords
        
        processed_symptoms = set(symptoms_list)
        
        if "chest pain" in processed_symptoms or "shortness of breath" in processed_symptoms:
            predicted_disease = "Severe Respiratory Issue"
            confidence = 95.0
        elif "fever" in processed_symptoms and "cough" in processed_symptoms:
            predicted_disease = "Seasonal Flu"
            confidence = 85.0
        elif "headache" in processed_symptoms or "fatigue" in processed_symptoms:
            predicted_disease = "Common Cold"
            confidence = 65.0
        else:
            predicted_disease = "General Malaise"
            confidence = 50.0

        # In a real app:
        # X_input = mlb.transform([symptoms_list])
        # prediction = model.predict(X_input)
        # probabilities = model.predict_proba(X_input)
        # max_prob_idx = np.argmax(probabilities)
        # confidence = probabilities[0, max_prob_idx] * 100
        # predicted_disease = le.inverse_transform(prediction)[0]
        
        return predicted_disease, confidence, None
        
    except Exception as e:
        return None, None, f"Error in prediction: {str(e)}"

def main():
    # Header
    st.markdown('<div class="main-header">🏥 VAT Healthcare Symptom Checker</div>', 
                unsafe_allow_html=True)
    
    st.markdown("### Describe your symptoms for AI-powered health insights")
    
    # Load models
    model, mlb, le = load_models()
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This AI-powered symptom checker analyzes your symptoms and provides 
        preliminary health insights using machine learning.
        
        **How to use:**
        1. Enter symptoms separated by commas
        2. Click 'Analyze Symptoms'
        3. Review the AI analysis
        4. Consult a doctor for proper diagnosis
        """)
        
        st.header("💡 Example Symptoms")
        st.code("fever, cough, headache\nfatigue, muscle pain\nchest pain, shortness of breath")
        
        st.header("📊 Model Info")
        # Ensure we check if the mock object was created
        if le:
            st.metric("Diseases in Database", len(le.classes_))
            st.metric("Symptoms Tracked", len(mlb.classes_))
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Symptoms input
        symptoms_input = st.text_area(
            "**Describe Your Symptoms:**",
            placeholder="Enter your symptoms separated by commas...\nExample: fever, cough, headache, fatigue",
            height=120,
            help="Be specific about your symptoms for better accuracy"
        )
        
        # Analyze button
        analyze_clicked = st.button(
            "🔍 Analyze Symptoms", 
            type="primary",
            use_container_width=True
        )
    
    with col2:
        st.info("**📝 Tips for better results:**")
        st.markdown("""
        - Be specific with symptoms
        - Use common medical terms
        - Include all relevant symptoms
        - Separate with commas
        """)
    
    # Process prediction when button is clicked
    if analyze_clicked:
        if symptoms_input:
            with st.spinner("🔄 Analyzing symptoms with AI..."):
                # Add small delay for better UX
                import time
                time.sleep(1)
                
                disease, confidence, error = predict_disease(symptoms_input, model, mlb, le)
                
                if error:
                    st.error(f"**Error:** {error}")
                else:
                    # Display results
                    st.success("✅ Analysis Complete!")
                    
                    # Results in columns
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            "Predicted Condition", 
                            disease,
                            help="AI-predicted health condition"
                        )
                    
                    with col2:
                        # Color code confidence
                        if confidence >= 80:
                            conf_color = "🟢"
                        elif confidence >= 60:
                            conf_color = "🟡" 
                        else:
                            conf_color = "🟠"
                            
                        st.metric(
                            "Confidence Level", 
                            f"{conf_color} {confidence:.1f}%",
                            help="AI model confidence in prediction"
                        )
                    
                    with col3:
                        risk_level = "High" if confidence >= 70 else "Medium" if confidence >= 50 else "Low"
                        st.metric(
                            "Assessment", 
                            risk_level,
                            help="Preliminary assessment level"
                        )
                    
                    # Detailed results box (using the updated .result-box style)
                    with st.expander("📋 Detailed Analysis", expanded=True):
                        st.markdown(f"""
                        <div class="result-box">
                            **Symptoms Analyzed:** {', '.join([s.strip().lower() for s in re.split(r'[,; and]+', symptoms_input) if s.strip()])}
                            
                            **AI Prediction:** **{disease}**
                            
                            **Confidence Score:** {confidence:.1f}%
                            
                            **Next Steps:** Please consult a healthcare professional for proper diagnosis and treatment.
                        </div>
                        """, unsafe_allow_html=True)
        else:
            st.warning("⚠️ Please enter your symptoms before analyzing.")
    
    # Disclaimer section
    st.markdown("---")
    st.markdown("""
    <div class="disclaimer">
    <h4>⚠️ Important Medical Disclaimer</h4>
    <p>This AI symptom checker is for informational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment. 
    Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition.</p>
    <p><strong>Never disregard professional medical advice or delay in seeking it because of something you have read from this AI system.</strong></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
