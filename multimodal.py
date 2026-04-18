import os
from textblob import TextBlob
import numpy as np

def process_text_modality(text):
    """
    Simulates a transformer model (like DistilBERT) using TextBlob for rapid synchronous response.
    Returns a 'depression/stress' equivalent score (0.0 to 100.0) based on polarity.
    Negative polarity (<-0.1) raises risk. Positive lowers it.
    """
    if not text or len(text.strip()) == 0:
        return 0.0 # Neural baseline
        
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    
    # Scale polarity (-1 to 1) to a risk score (0 to 100)
    # -1 polarity = 100 risk
    # 1 polarity = 0 risk
    # 0 polarity = 30 risk
    
    if polarity < 0:
        risk = 50 + (abs(polarity) * 50)
    else:
        risk = 30 - (polarity * 30)
        
    return min(max(risk, 0.0), 100.0)

def process_audio_modality(audio_path):
    """
    Simulates a CNN on audio MFCC. Due to lack of heavy environment, utilizes file byte-size
    as a proxy structure to return an arbitrary score for UI demonstration.
    In production, this would use librosa.feature.mfcc -> pytorch CNN model.
    """
    if not audio_path or not os.path.exists(audio_path):
        return 0.0
        
    # Dummy processing
    size = os.path.getsize(audio_path)
    # Arbitrary hashing logic to generate a consistent sub-score for a file
    score = (size % 100)
    # Add a baseline stress of 20
    return min(score + 20, 100.0)

def fusion_layer(survey_prob, text_risk, audio_risk):
    """
    Aggregates multimodal scores into a unified mental health profile.
    survey_prob: 0-100 float (RandomForest Output)
    text_risk: 0-100 float (Text Sentiment output)
    audio_risk: 0-100 float (Audio CNN output)
    """
    # Weights for the modalities
    w_survey = 0.5
    w_text = 0.3
    w_audio = 0.2
    
    has_text = text_risk > 0
    has_audio = audio_risk > 0
    
    # Dynamic weighting if inputs are missing
    if not has_text and not has_audio:
        w_survey = 1.0
        w_text = 0.0
        w_audio = 0.0
    elif has_text and not has_audio:
        w_survey = 0.6
        w_text = 0.4
        w_audio = 0.0
    elif not has_text and has_audio:
        w_survey = 0.7
        w_text = 0.0
        w_audio = 0.3

    final_depression_score = (survey_prob * w_survey) + (text_risk * w_text) + (audio_risk * w_audio)
    
    if final_depression_score >= 70:
        risk_category = "Critical"
        anxiety_level = "High"
    elif final_depression_score >= 40:
        risk_category = "Warning"
        anxiety_level = "Medium"
    else:
        risk_category = "Normal"
        anxiety_level = "Low"
        
    return {
        "final_score": round(final_depression_score, 2),
        "risk_category": risk_category,
        "anxiety_level": anxiety_level,
        "components": {
            "survey": round(survey_prob, 2),
            "text": round(text_risk, 2),
            "audio": round(audio_risk, 2)
        }
    }
