import pandas as pd
import joblib
import numpy as np
import sys
from werkzeug.utils import secure_filename
import os
from flask import Flask, render_template, request, redirect, url_for, flash , jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import pandas as pd
from datetime import datetime, timedelta
import google.generativeai as genai
import io
import json
import requests
from gtts import gTTS

# Gemini API configuration
GEMINI_API_KEY_VALUE = "AIzaSyAMYBfhw23Pm9P7mQIH0-UHwQpJIAh4Aa0"
try:
    genai.configure(api_key=GEMINI_API_KEY_VALUE)
    print("Gemini API configured successfully.")
except Exception as e:
    print(f"Error configuring Gemini API: {e}. Please check your hardcoded API key and internet connection.")
    sys.exit(1)

gemini_model = genai.GenerativeModel('gemini-2.0-flash')
print("Gemini GenerativeModel initialized.")

app = Flask(__name__)


DATASET_PATH = 'crop_yield.csv'
MODEL_FILENAME = 'random_forest_crop_yield_model.pkl'
COLUMNS_FILENAME = 'model_training_columns.pkl'
CATEGORICAL_COLS = ['Crop', 'Season', 'State']
YIELD_ASSESSMENT_TOLERANCE_FACTOR = 0.1

rf_model = None
training_columns = None
crop_avg_yield = None
unique_crops = []
unique_seasons = []
unique_states = []
feature_importances_df = None


OPENWEATHERMAP_API_KEY = "7f12c9c38cb47c512947caef037df406"
OPENWEATHERMAP_API_URL = "https://api.openweathermap.org/data/2.5/weather"

def load_resources():
    global rf_model, training_columns, crop_avg_yield, unique_crops, unique_seasons, unique_states, feature_importances_df

    print("Loading ML model resources...")
    try:
        rf_model = joblib.load(MODEL_FILENAME)
        training_columns = joblib.load(COLUMNS_FILENAME)
        print(f"ML Model and training columns loaded successfully from {MODEL_FILENAME} and {COLUMNS_FILENAME}.")

        if rf_model and training_columns:
            feature_importances = rf_model.feature_importances_
            feature_importances_df = pd.DataFrame({
                'Feature': training_columns,
                'Importance': feature_importances
            }).sort_values(by='Importance', ascending=False)
            print("ML Model feature importances calculated.")

    except FileNotFoundError:
        print(f"Error: ML Model or columns file not found. Ensure '{MODEL_FILENAME}' and '{COLUMNS_FILENAME}' are in the same directory.")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading ML model resources: {e}")
        sys.exit(1)

    print("Loading dataset for averages and unique options...")
    try:
        df = pd.read_csv(DATASET_PATH)
        # clean categorical columns by stripping whitespace
        for col in CATEGORICAL_COLS:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip()

        crop_avg_yield = df.groupby('Crop')['Yield'].mean().to_dict()
        unique_crops = sorted(df['Crop'].unique().tolist())
        unique_seasons = sorted(df['Season'].unique().tolist())
        unique_states = sorted(df['State'].unique().tolist())
        print("Dataset loaded and categorical columns cleaned for unique options and average yield calculation.")
    except FileNotFoundError:
        print(f"Warning: Dataset '{DATASET_PATH}' not found. Cannot calculate historical averages or provide unique options. Prediction will still work but assessment and suggestions might be limited.")
    except Exception as e:
        print(f"Error loading dataset for averages/options: {e}")


# Call load_resources when the app starts
with app.app_context():
    load_resources()

# --- Prediction Function with Qualitative Assessment and Gemini Suggestions ---

def get_gemini_suggestions(predicted_yield, assessment, input_data, top_features_info=None):
    """
    Calls the Gemini API to get intelligent suggestions based on prediction results and input.
    The prompt is now in Telugu to ensure the output is in Telugu.
    """
    prompt = f"""
    మీరు రైతులకు సంక్షిప్తమైన, ఆచరణాత్మకమైన సలహాలను అందించే ఒక AI వ్యవసాయ నిపుణుడు.
    పంట దిగుబడి అంచనా మోడల్ ఫలితాన్ని అందించింది. దయచేసి క్రింది సమాచారం ఆధారంగా తెలుగులో సూచనలు అందించండి.

    పంట యొక్క స్థితి:
    - అంచనా వేసిన దిగుబడి: {predicted_yield:.2f}
    - అంచనా: {assessment}

    ఈ అంచనా కోసం రైతు యొక్క ఇన్‌పుట్‌లు:
    - పంట: {input_data.get('Crop', 'N/A')}
    - పంట సంవత్సరం: {input_data.get('Crop_Year', 'N/A')}
    - రుతువు: {input_data.get('Season', 'N/A')}
    - రాష్ట్రం: {input_data.get('State', 'N/A')}
    - సాగు విస్తీర్ణం: {input_data.get('Area', 'N/A')}
    - వార్షిక వర్షపాతం: {input_data.get('Annual_Rainfall', 'N/A')}
    - వాడిన ఎరువులు: {input_data.get('Fertilizer', 'N/A')}
    - వాడిన పురుగుమందులు: {input_data.get('Pesticide', 'N/A')}
    """
    if input_data.get('soil_type'):
        prompt += f"- మట్టి రకం: {input_data['soil_type']}\n"
    sowing_date_val = input_data.get('sowing_date')
    if sowing_date_val:
        prompt += f"- విత్తే తేదీ: {sowing_date_val} (ఈ తేదీలో లోపం ఉంటే, సాధారణ సరైన విత్తే సమయం గురించి సలహా ఇవ్వండి.)\n"
    if input_data.get('growth_status'):
        prompt += f"- ప్రస్తుత పెరుగుదల దశ: {input_data['growth_status']}\n"
    if input_data.get('visual_observation'):
        prompt += f"- రైతు యొక్క దృశ్య పరిశీలన: {input_data['visual_observation']}\n"
    if input_data.get('rainfall_last_24h'):
        prompt += f"- వర్షపాతం (గత 24 గంటలు): {input_data['rainfall_last_24h']} మి.మీ\n"
    if input_data.get('soil_moisture'):
        prompt += f"- ప్రస్తుత మట్టి తేమ: {input_data['soil_moisture']}%\n"
    if input_data.get('maturity_sign'):
        prompt += f"- పరిపక్వత సంకేతాలు: {input_data['maturity_sign']}\n"
    if top_features_info:
        prompt += "\nసాధారణ మోడల్ అంతర్దృష్టులు (అత్యంత ప్రభావవంతమైన అంశాలు):"
        for feature_dict in top_features_info:
            prompt += f"\n- {feature_dict['Feature'].replace('_', ' ').title()}: {feature_dict['Importance']*100:.1f}% ప్రాముఖ్యత"

    prompt += f"""

    దయచేసి, పైన పేర్కొన్న సమాచారం ఆధారంగా, రైతులకు ఉపయోగపడే సంక్షిప్తమైన మరియు ఆచరణాత్మకమైన సూచనలను తెలుగులో అందించండి.
    """
    print("Sending prompt to Gemini API...")
    try:
        response = gemini_model.generate_content(prompt)
        suggestions_list = [s.strip() for s in response.text.split('\n') if s.strip()]

        suggestions_list = [s.lstrip('*- ').strip() for s in suggestions_list]
        #filtering any empty suggestions
        suggestions_list = [s for s in suggestions_list if s]

        print("Gemini API call successful.")
        return suggestions_list
    except Exception as e:
        print(f"Error calling Gemini API: {e}")
        return ["Could not generate specific suggestions at this time. Please try again later.", f"API Error: {e}"]

def perform_prediction_and_assessment(model, columns, new_data_dict, avg_yields_dict, tolerance_factor):
    """
    Performs the ML model prediction and initial qualitative assessment.
    """
    # Prepare data for ML model prediction (only the 8 core features)
    ml_input_data = {
        'Crop': new_data_dict.get('Crop', 'Unknown'),
        'Crop_Year': new_data_dict.get('Crop_Year', 2023),
        'Season': new_data_dict.get('Season', 'Unknown'),
        'State': new_data_dict.get('State', 'Unknown'),
        'Area': new_data_dict.get('Area', 0.0),
        'Annual_Rainfall': new_data_dict.get('Annual_Rainfall', 0.0),
        'Fertilizer': new_data_dict.get('Fertilizer', 0.0),
        'Pesticide': new_data_dict.get('Pesticide', 0.0)
    }

    # Clean up categorical inputs by stripping spaces before one-hot encoding
    for col in ['Crop', 'Season', 'State']:
        if ml_input_data[col] is not None:
            ml_input_data[col] = str(ml_input_data[col]).strip()


    new_input_df = pd.DataFrame([ml_input_data])
    new_input_encoded = pd.get_dummies(new_input_df, columns=CATEGORICAL_COLS, drop_first=True)
    new_input_aligned = new_input_encoded.reindex(columns=columns, fill_value=0)

    #checking all columns are numeric or not
    for col in new_input_aligned.columns:
        new_input_aligned[col] = pd.to_numeric(new_input_aligned[col], errors='coerce').fillna(0) # Handle potential non-numeric after encoding

    predicted_yield = model.predict(new_input_aligned)[0]

    assessment = "Assessment not available."
    crop_name = ml_input_data['Crop'] # Use cleaned crop name for lookup

    if avg_yields_dict and crop_name in avg_yields_dict:
        historical_avg_yield = avg_yields_dict.get(crop_name)
        if predicted_yield > historical_avg_yield * (1 + tolerance_factor):
            assessment = f"Excellent! Predicted yield ({predicted_yield:.2f}) is significantly above the historical average ({historical_avg_yield:.2f})."
        elif predicted_yield < historical_avg_yield * (1 - tolerance_factor):
            assessment = f"Below Average. Predicted yield ({predicted_yield:.2f}) is significantly below the historical average ({historical_avg_yield:.2f})."
        else:
            assessment = f"Around Average. Predicted yield ({predicted_yield:.2f}) is close to the historical average ({historical_avg_yield:.2f})."
    else:
        assessment = f"Could not compare to historical average for '{crop_name}' (it might not be in the training data's average calculations or averages not loaded)."

    return predicted_yield, assessment

@app.route('/')
def dashboard():
    return render_template('dashboard.html')

@app.route('/s')
def new_crop_cycle():
    return render_template('s.html')

@app.route('/index')
def view_cycles():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if not rf_model or not training_columns:
        return jsonify({"error": "ML Model not loaded. Please check server logs."}), 500
    # Get ALL data from frontend
    data = request.get_json(force=True)

    # --- Validate core ML model inputs ---
    required_ml_fields = ['Crop', 'Crop_Year', 'Season', 'State', 'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']
    for field in required_ml_fields:
        if field not in data or data[field] is None:
            # Provide default values if not present or None to avoid breaking ML model input
            if field in ['Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']:
                data[field] = 0.0
            elif field == 'Crop_Year':
                data[field] = 2023
            else: # Categorical
                data[field] = 'Unknown'
            print(f"Warning: Missing or None value for ML field '{field}'. Using default: {data[field]}")

    # Convert ML numeric fields to appropriate types
    try:
        data['Crop_Year'] = int(data['Crop_Year'])
        data['Area'] = float(data['Area'])
        data['Annual_Rainfall'] = float(data['Annual_Rainfall'])
        data['Fertilizer'] = float(data['Fertilizer'])
        data['Pesticide'] = float(data['Pesticide'])
    except ValueError as e:
        return jsonify({"error": f"Invalid data type for numeric field: {e}"}), 400
    except Exception as e:
        return jsonify({"error": f"An unexpected error occurred during data parsing for ML model: {e}"}), 400

    try:
        # Perform ML model prediction and initial assessment
        predicted_yield, assessment = perform_prediction_and_assessment(
            rf_model, training_columns, data, crop_avg_yield, YIELD_ASSESSMENT_TOLERANCE_FACTOR
        )

        # Get Gemini-powered suggestions
        top_features_for_gemini = feature_importances_df.head(5).to_dict(orient='records') if feature_importances_df is not None else None
        suggestions = get_gemini_suggestions(predicted_yield, assessment, data, top_features_for_gemini)

        return jsonify({
            'predicted_yield': f"{predicted_yield:.2f}",
            'assessment': assessment,
            'suggestions': suggestions
        })
    except Exception as e:
        print(f"Major error during prediction or suggestion generation: {e}")
        return jsonify({"error": f"An unexpected error occurred: {e}"}), 500



try:
    soil_model = load_model("soil_classifier.h5")
    print("Soil classifier model loaded successfully.")
except Exception as e:
    print(f"Error loading soil classifier model: {e}")
    soil_model = None

# Placeholder for crop yield model
def predict_crop_yield_dummy(data):
    """
    A dummy function to simulate crop yield prediction.
    In a real application, this would be your trained ML model.
    """
    base_yield = 50.0

    # Adjust based on inputs
    if data['Crop'] == 'Rice':
        base_yield *= 1.2
    elif data['Crop'] == 'Wheat':
        base_yield *= 1.1
    elif data['Crop'] == 'Maize':
        base_yield *= 1.05

    base_yield += data['Annual_Rainfall'] * 0.01
    base_yield += data['Fertilizer'] * 0.1
    base_yield -= data['Pesticide'] * 0.5

    # if data['soil_quality_assessment'] == 'Excellent':
    #     base_yield *= 1.15
    # elif data['soil_quality_assessment'] == 'Good':
    #     base_yield *= 1.05
    # elif data['soil_quality_assessment'] == 'Moderate':
    #     pass
    # elif data['soil_quality_assessment'] == 'Poor':
    #     base_yield *= 0.8
    # else:
    #     base_yield *= 0.9

    return round(base_yield, 2) * data['Area']


FORM_OPTIONS = {
    "crops": ["Rice", "Wheat", "Maize", "Sugarcane", "Cotton", "Groundnut", "Pulses", "Vegetables"],
    "seasons": ["Kharif", "Rabi", "Zaid"],
    "states": ["Andhra Pradesh", "Telangana", "Karnataka", "Maharashtra", "Uttar Pradesh", "Punjab", "Haryana", "Madhya Pradesh", "Rajasthan", "Bihar", "West Bengal", "Gujarat", "Tamil Nadu", "Odisha"]
}



@app.route('/api/form_options', methods=['GET'])
def get_form_options():
    return jsonify(FORM_OPTIONS)

# --- NEW: Endpoint to get weather data ---
@app.route('/api/get_weather', methods=['GET'])
def get_weather():
    lat = request.args.get('lat')
    lon = request.args.get('lon')

    if not lat or not lon:
        return jsonify({'error': 'Latitude and longitude are required.'}), 400

    # Your OpenWeatherMap API Key.
    api_key = "7f12c9c38cb47c512947caef037df406"
    base_url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        'lat': lat,
        'lon': lon,
        'appid': api_key,
        'units': 'metric'
    }

    try:
        response = requests.get(base_url, params=params)
        
        # Check for non-200 status codes more explicitly
        if response.status_code == 401:
            print("ERROR: Unauthorized API key. Please check your OpenWeatherMap API key.")
            return jsonify({'error': 'Unauthorized API key. Please check your OpenWeatherMap API key.'}), 401
        
        response.raise_for_status() # Raise an exception for other bad status codes
        
        weather_data = response.json()

        # Extract relevant information
        location_name = weather_data['name']
        temperature = weather_data['main']['temp']
        main_condition = weather_data['weather'][0]['main']
        description = weather_data['weather'][0]['description']

        return jsonify({
            'location_name': location_name,
            'temperature': temperature,
            'main_condition': main_condition,
            'description': description
        })

    except requests.exceptions.RequestException as e:
        print(f"RequestException: {e}")
        return jsonify({'error': f'Failed to connect to weather service: {e}'}), 500
    except KeyError:
        print("KeyError: Could not parse weather data.")
        return jsonify({'error': 'Failed to parse weather data from the service.'}), 500


@app.route('/api/soil_analysis', methods=['POST'])
def soil_analysis():
    if 'soilImage' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400

    file = request.files['soilImage']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if soil_model is None:
        return jsonify({'error': 'Soil classification model not loaded. Cannot perform analysis.'}), 500

    try:
        img_bytes = file.read()
        img = image.load_img(io.BytesIO(img_bytes), target_size=(150, 150))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict using the loaded Keras model
        prediction = soil_model.predict(img_array)[0][0]

        if prediction > 0.85:
            quality_type = "Fertile Loam"
            quality_assessment = "Excellent"
        elif prediction > 0.6:
            quality_type = "Clay Loam"
            quality_assessment = "Good"
        elif prediction > 0.3:
            quality_type = "Sandy Loam"
            quality_assessment = "Moderate"
        else:
            quality_type = "Poor Clay"
            quality_assessment = "Poor"

        return jsonify({
            'quality_type': quality_type,
            'quality_assessment': quality_assessment,
            'prediction_score': float(prediction)
        })

    except Exception as e:
        app.logger.error(f"Error during soil analysis: {e}")
        return jsonify({'error': f'Failed to process image for soil analysis: {str(e)}'}), 500


@app.route('/api/predict', methods=['POST'])
def predict_yield_and_plan():
    data = request.json
    print("Received data for prediction:", json.dumps(data, indent=2))
    required_fields = ["Crop", "Crop_Year", "Season", "State", "Area",
                       "Annual_Rainfall", "Fertilizer", "Pesticide",
                       "planting_date", "planting_time",
                       "soil_quality_type", "soil_quality_assessment"]
    for field in required_fields:
        if field not in data or data[field] is None:
            return jsonify({'error': f'Missing required field: {field}'}), 400

    try:

        predicted_yield = predict_crop_yield_dummy(data)
        assessment_message = ""
        if predicted_yield > 150:
            assessment_message = "Excellent Yield Potential!"
        elif predicted_yield > 80:
            assessment_message = "Good Yield Expected."
        else:
            assessment_message = "Moderate to Low Yield Potential. Consider improvements."

        #2.Calculate Estimated Harvest Date and Growth Duration
        planting_datetime_str = f"{data['planting_date']} {data['planting_time']}"
        planting_datetime = datetime.strptime(planting_datetime_str, '%Y-%m-%d %H:%M')

        growth_durations_map = {
            "Rice": 120, "Wheat": 150, "Maize": 100, "Sugarcane": 365,
            "Cotton": 180, "Groundnut": 100, "Pulses": 90, "Vegetables": 70
        }
        #Default if crop not in map, or fetch from a more robust source
        growth_duration_days = growth_durations_map.get(data['Crop'], 120)

        estimated_harvest_datetime = planting_datetime + timedelta(days=growth_duration_days)
        estimated_harvest_date_str = estimated_harvest_datetime.strftime('%Y-%m-%d')
        growth_duration_str = f"{growth_duration_days} days"


        gemini_prompt = f"""
        మీరు ఒక నిపుణుల వ్యవసాయ AIగా, క్రింది వ్యవసాయ పరిస్థితులకు అనుగుణంగా ప్రతి దశకు అనువైన, అమలులోకి తీసుకురాగల, వినూత్నమైన వ్యవసాయ సూచనలు తెలుగులో ఇవ్వండి. సూచనలు పంట, మట్టి, వాతావరణ పరిస్థితులను దృష్టిలో ఉంచుకొని, నాటడం నుండి పంట కోత ముందు దశ వరకు ఇవ్వాలి. స్థిరమైన వ్యవసాయ పద్ధతులు మరియు అధిక దిగుబడి లక్ష్యంగా ఉండాలి.

**వ్యవసాయ పరిస్థితి:**
- **పంట:** {data['Crop']}
- **పంట సంవత్సరం:** {data['Crop_Year']}
- **రుతువు:** {data['Season']}
- **రాష్ట్రం:** {data['State']}
- **కృషి చేయబడిన విస్తీర్ణం:** {data['Area']} హెక్టార్లు
- **వార్షిక వర్షపాతం:** {data['Annual_Rainfall']} మిల్లీమీటర్లు
- **వాడిన ఎరువులు:** {data['Fertilizer']} కిలోలు
- **వాడిన పురుగుమందులు:** {data['Pesticide']} కిలోలు
- **కావలసిన నాటే తేది:** {data['planting_date']} (సమయం: {data['planting_time']})
- **మట్టి రకం:** {data['soil_quality_type']}
- **మట్టికి సంబంధించిన నాణ్యత నివేదిక:** {data['soil_quality_assessment']}
- **అంచనా దిగుబడి (ఈ విస్తీర్ణానికి):** {predicted_yield} క్వింటాళ్లు/హెక్టారుకు
- **అంచనా కోత తేదీ:** {estimated_harvest_date_str}
- **సగటు పెరుగుదల వ్యవధి:** {growth_duration_str}

**ఈ సూచనల్లో ఉండవలసిన ముఖ్య అంశాలు:**
1. **మట్టి నిర్వహణ:** మట్టి రకం మరియు నాణ్యత ఆధారంగా ప్రత్యేక సలహాలు.
2. **నీటి నిర్వహణ:** నీటిపారుదల విధానాలు మరియు నీటి పరిరక్షణ చిట్కాలు.
3. **పోషక పదార్థాల నిర్వహణ:** ఎరువుల వాడకం సమయం, పరిమాణం మరియు సేంద్రీయ ప్రత్యామ్నాయాలు.
4. **పురుగులు మరియు వ్యాధుల నిర్వహణ:** నివారణ, తొందరగా గుర్తింపు మరియు సమగ్ర పురుగుమందుల నిర్వహణ (IPM) పద్ధతులు.
5. **మందపువారాల నియంత్రణ:** సమర్థవంతమైన నియంత్రణ పద్ధతులు.
6. **వాతావరణానికి అనుగుణంగా వ్యవహరించడం:** రాష్ట్రానికి సంబంధించిన వర్షపాతం మరియు రుతువును దృష్టిలో ఉంచుకొని చిట్కాలు.
7. **కోత సూచనలు:** సరైన సమయంపై కోత మరియు పద్ధతులు.
8. **కోత అనంతరం:** నిల్వ చేసే విధానాలు మరియు తదుపరి చర్యలపై సూచనలు.

ఇవన్నీ సంక్షిప్తమైన, అమలుకాగల సూచనలుగా సంఖ్యలతో ఇవ్వండి.
సూచనలు నేరుగా సంఖ్యలతో ప్రారంభించండి.
        """

        model = genai.GenerativeModel('gemini-1.5-flash')
        gemini_response = model.generate_content(gemini_prompt)
        suggestions_raw = gemini_response.text
        suggestions = []

        tts = gTTS(text=suggestions_raw, lang='te')
        tts.save("static/suggestion_audio.mp3")

        #removing unwanted data from suggestions
        for line in suggestions_raw.split('\n'):
            line = line.strip()
            if line:
                if line and (line[0].isdigit() and (line[1] == '.' or line[1] == ')')):
                    line = line.split(' ', 1)[1] if ' ' in line else ''
                elif line and line[0] == '-':
                    line = line[1:].strip()
                if line:
                    suggestions.append(line)


        return jsonify({
            'predicted_yield': predicted_yield,
            'assessment': assessment_message,
            'estimated_harvest_date': estimated_harvest_date_str,
            'growth_duration': growth_duration_str,
            'suggestions': suggestions
        })

    except Exception as e:
        app.logger.error(f"Error during prediction and plan generation: {e}")
        return jsonify({'error': f'An error occurred during prediction: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True)
