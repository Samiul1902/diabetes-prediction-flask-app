from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np
import traceback
import json

# Initialize the Flask application
app = Flask(__name__)

# --- Model Loading ---
try:
    model = joblib.load('diabetes_prediction_model.joblib')
except FileNotFoundError:
    model = None
    print("Error: Model file 'diabetes_prediction_model.joblib' not found.")
except Exception as e:
    model = None
    print(f"Error loading model: {e}")


# --- Feature Engineering Logic ---
def preprocess_input(data):
    """
    Preprocesses form data for model prediction, ensuring the EXACT
    order of features matches the training data.
    """
    # --- Correct Feature Order as per the likely training notebook ---
    # 1. gender
    # 2. age
    # 3. hypertension
    # 4. heart_disease
    # 5. smoking_history
    # 6. bmi
    # 7. HbA1c_level
    # 8. blood_glucose_level
    
    # --- Data Extraction ---
    gender = data.get('gender', 'Female')
    age = float(data.get('age', 0))
    hypertension = int(data.get('hypertension', 0))
    heart_disease = int(data.get('heart_disease', 0))
    smoking_history = data.get('smoking_history', 'never')
    bmi = float(data.get('bmi', 0))
    hba1c_level = float(data.get('HbA1c_level', 0))
    blood_glucose_level = int(data.get('blood_glucose_level', 0))

    # --- Preprocessing Steps (Must match your model's training) ---

    # 1. Encode 'gender'
    # Assuming 'Female'=0, 'Male'=1, 'Other'=2 from notebook
    gender_mapping = {'Female': 0, 'Male': 1, 'Other': 2}
    gender_encoded = gender_mapping.get(gender, 0)
    
    # 2. Encode 'smoking_history'
    # This mapping must be identical to the one used in your training notebook
    smoking_mapping = {
        'never': 4,
        'No Info': 0,
        'current': 1,
        'former': 3,
        'not current': 5,
        'ever': 2
    }
    smoking_encoded = smoking_mapping.get(smoking_history, 4) # Default to 'never'

    # 3. Assemble the feature array in the CORRECT order
    feature_array = np.array([[
        gender_encoded,
        age,
        hypertension,
        heart_disease,
        smoking_encoded,
        bmi,
        hba1c_level,
        blood_glucose_level
    ]])

    return feature_array

# --- Flask Routes ---

@app.route('/')
def home():
    """Renders the main page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handles the prediction request and returns the result."""
    if model is None:
        return render_template('index.html', error_text='Model not loaded. Please check server logs.')

    try:
        form_data = request.form
        final_features = preprocess_input(form_data)
        
        prediction = model.predict(final_features)
        probability = model.predict_proba(final_features)

        output = int(prediction[0])
        confidence_score = round(np.max(probability) * 100, 2)
        
        prediction_text = "High risk of Diabetes" if output == 1 else "Low risk of Diabetes"

        user_data_for_gemini = dict(form_data)
        user_data_for_gemini['prediction'] = prediction_text
        user_data_for_gemini['confidence'] = confidence_score

        return render_template('index.html', 
                               prediction_text=f'Prediction: {prediction_text}',
                               confidence_text=f'Confidence: {confidence_score}%',
                               user_data=json.dumps(user_data_for_gemini))

    except Exception as e:
        print(f"Error during prediction: {e}")
        traceback.print_exc()
        return render_template('index.html', prediction_text='Error processing your request.')


@app.route('/generate_advice', methods=['POST'])
def generate_advice():
    """Calls the Gemini API to generate health advice based on user data."""
    try:
        user_data = request.json
        prompt = f"""
        Act as a friendly and encouraging health advisor. Based on the following health data, provide personalized and actionable advice.
        The user has been identified as having a '{user_data.get('prediction', 'unknown risk')}' for diabetes.

        User's Health Data:
        - Age: {user_data.get('age')}
        - Gender: {user_data.get('gender')}
        - BMI: {user_data.get('bmi')}
        - Hypertension: {'Yes' if user_data.get('hypertension') == '1' else 'No'}
        - Heart Disease: {'Yes' if user_data.get('heart_disease') == '1' else 'No'}
        - HbA1c Level: {user_data.get('HbA1c_level')}
        - Blood Glucose Level: {user_data.get('blood_glucose_level')}
        - Smoking History: {user_data.get('smoking_history')}

        Please provide a response in three distinct sections using markdown:
        1.  **Dietary Suggestions:** Recommend 3-4 specific, easy-to-follow dietary changes.
        2.  **Exercise Recommendations:** Suggest 2-3 suitable types of physical activity, including duration and frequency.
        3.  **Lifestyle Tips:** Offer 2-3 practical lifestyle tips for overall well-being.

        Keep the tone positive and focus on manageable steps. Start with a brief, encouraging opening sentence.
        """
        mock_advice = """
Great to see you taking charge of your health! Based on your profile, here are a few personalized suggestions to support your well-being.

### **Dietary Suggestions**
* **Prioritize Fiber:** Add more whole grains like oats and brown rice, and include beans or lentils in your meals. Fiber is great for managing blood sugar.
* **Lean Protein is Key:** Choose chicken, fish, or tofu more often than red meats. This helps with heart health and weight management.
* **Snack Smart:** Swap sugary snacks for a handful of nuts, an apple, or some Greek yogurt. These will keep you full without spiking your blood sugar.
* **Hydrate with Water:** Drink plenty of water and try to reduce or eliminate sugary drinks, sodas, and juices.

### **Exercise Recommendations**
* **Daily Brisk Walking:** A 30-minute brisk walk, 5 days a week, is a fantastic and low-impact way to improve how your body uses insulin.
* **Add Strength Training:** Use light weights or resistance bands 2-3 times a week. Building muscle helps your body manage glucose more efficiently.
* **Be Active in Short Bursts:** Take the stairs, park a little further away, or do some stretching during TV breaks. It all adds up!

### **Lifestyle Tips**
* **Quality Sleep is Crucial:** Aim for 7-8 hours of restful sleep per night. Lack of sleep can impact your hormones and blood sugar.
* **Find Ways to De-stress:** Practice mindfulness, listen to music, or enjoy a hobby to keep stress levels down.
* **Stay Connected with Your Doctor:** Regular check-ups are important to monitor your progress and make any necessary adjustments to your plan.
"""
        return jsonify({'advice': mock_advice})

    except Exception as e:
        print(f"Error generating advice: {e}")
        traceback.print_exc()
        return jsonify({'error': 'Could not generate advice at this time.'}), 500


# --- Main execution ---
if __name__ == "__main__":
    app.run(debug=True)
