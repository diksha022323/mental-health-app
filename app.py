from flask import Flask, render_template, request, jsonify, url_for
import joblib
import numpy as np
import os
import uuid
import database
import multimodal
import xai

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Ensure directories exist
os.makedirs('static', exist_ok=True)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize Database
database.init_db()

# Load the trained model and scaler
try:
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
except FileNotFoundError:
    print("Warning: Model or scaler not found. Please run model.py to train the model first.")
    model = None
    scaler = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return render_template('result.html', risk_level="Error", explanation="Model not trained.", suggestion="Please run model.py.", probability=0)
    
    try:
        # User Session Tracking
        # Normally tracking is via login, we'll simulate a persistent session via form hidden input or generate one
        user_id = request.form.get('user_id', str(uuid.uuid4()))
        
        # 1. Survey Modality Collection
        stress_level = int(request.form.get('stress_level', 0))
        sleep_quality = int(request.form.get('sleep_quality', 0))
        anxiety_level = int(request.form.get('anxiety_level', 0))
        mood_fluctuations = int(request.form.get('mood_fluctuations', 0))
        social_interaction = int(request.form.get('social_interaction', 0))
        energy_level = int(request.form.get('energy_level', 0))
        appetite_changes = int(request.form.get('appetite_changes', 0))
        focus_concentration = int(request.form.get('focus_concentration', 0))
        feeling_overwhelmed = int(request.form.get('feeling_overwhelmed', 0))
        physical_health = int(request.form.get('physical_health', 0))

        features = [
            stress_level, sleep_quality, anxiety_level, mood_fluctuations, social_interaction,
            energy_level, appetite_changes, focus_concentration, feeling_overwhelmed, physical_health
        ]
        
        # Convert to numpy array and scale
        features_arr = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features_arr)
        
        # Predict survey risk level and base prob
        probabilities = model.predict_proba(features_scaled)[0]
        # Assuming index 1 implies "High/Medium Risk" - need to map safely dependent on model classes
        # Random Forest model output in current db likely trained linearly or 3 classes.
        # We will use the highest severity class probability as 'survey_risk' (0-100)
        try:
            high_index = list(model.classes_).index("high")
            survey_prob = probabilities[high_index] * 100.0
        except ValueError:
            survey_prob = max(probabilities) * 100.0 # fallback

        # 2. Text Modality Processing
        journal_text = request.form.get('journal_text', '')
        text_risk = multimodal.process_text_modality(journal_text) if journal_text else 0.0

        # 3. Audio Modality Processing
        audio_risk = 0.0
        if 'audio_file' in request.files:
            file = request.files['audio_file']
            if file.filename != '':
                filename = f"{uuid.uuid4()}_{file.filename}"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                audio_risk = multimodal.process_audio_modality(filepath)

        # 4. Fusion Layer
        fusion_result = multimodal.fusion_layer(survey_prob, text_risk, audio_risk)
        final_score = fusion_result['final_score']
        risk_category = fusion_result['risk_category']
        fusion_anxiety_level = fusion_result['anxiety_level']

        # 5. Explainable AI (XAI) — pass RAW (unscaled) features to SHAP TreeExplainer
        shap_plot_name = f"shap_plot_{user_id}.png"
        shap_plot_path = os.path.join('static', shap_plot_name)
        xai_success = xai.generate_shap_plot(model, features_arr, shap_plot_path)

        # 6. Database Logging
        database.log_prediction(
            user_id=user_id,
            depression_score=final_score,
            anxiety_level=fusion_anxiety_level,
            risk_category=risk_category,
            survey_score=survey_prob,
            text_sentiment=text_risk,
            audio_stress=audio_risk
        )

        # 7. Behavioral Tracking Analysis
        behavior_trend = database.analyze_behavior(user_id)

        # Legacy Recommendation Engine Lists
        meditation_routines = []
        sleep_improvements = []
        professional_help_suggestions = []

        if stress_level >= 2 or anxiety_level >= 2 or feeling_overwhelmed >= 2 or mood_fluctuations >= 2:
            meditation_routines.extend([
                "Try a 10-minute daily Mindfulness Meditation to center your thoughts.",
                "Practice the 4-7-8 breathing technique to quickly lower anxiety.",
                "Consider a Body Scan Meditation before bed to release physical tension."
            ])
            
        if sleep_quality >= 2 or energy_level >= 2:
            sleep_improvements.extend([
                "Maintain a consistent sleep schedule, even on weekends.",
                "Create a wind-down routine 1 hour before bed, free from screens."
            ])

        if risk_category == "Critical" or feeling_overwhelmed == 3:
            professional_help_suggestions.extend([
                "Consider reaching out to a licensed therapist or counselor. They are trained to navigate difficult feelings.",
                "Connect with a local mental health helpline/hotline for immediate emotional support."
            ])

        explanation = ""
        suggestion = ""
        section_title = "Recommendations"
        tips = []
        
        if risk_category == "Normal":
            explanation = "Your multimodal responses indicate steady mental wellbeing."
            suggestion = "Keep maintaining these positive habits!"
        elif risk_category == "Warning":
            explanation = "We detected elevated stress indicators across your assessment."
            suggestion = "Consider reviewing your behavior trends and integrating self-care routines."
        elif risk_category == "Critical":
            explanation = "High risk markers detected across modalities (Survey/Text/Audio)."
            suggestion = "We strongly advise connecting with a mental health professional."

        return render_template('result.html', 
                               risk_level=risk_category, 
                               explanation=explanation, 
                               suggestion=suggestion, 
                               section_title=section_title,
                               tips=tips,
                               meditation_routines=meditation_routines,
                               sleep_improvements=sleep_improvements,
                               professional_help_suggestions=professional_help_suggestions,
                               probability=final_score,
                               components=fusion_result['components'],
                               behavior_trend=behavior_trend,
                               has_xai=xai_success,
                               shap_plot=shap_plot_name,
                               user_id=user_id)
                               
    except Exception as e:
        print(f"Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return render_template('result.html',
                               risk_level="Error",
                               explanation=f"System error: {str(e)}",
                               suggestion="Please ensure all data formats are correct.",
                               section_title="",
                               tips=[],
                               meditation_routines=[],
                               sleep_improvements=[],
                               professional_help_suggestions=[],
                               probability=0,
                               components={'survey': 0, 'text': 0, 'audio': 0},
                               behavior_trend="Unable to fetch trend.",
                               has_xai=False,
                               shap_plot="",
                               user_id="")

@app.route('/history/<user_id>')
def history(user_id):
    history_data = database.get_user_history(user_id)
    return jsonify(history_data)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
