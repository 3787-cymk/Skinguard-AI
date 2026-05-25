import os
import time
import json
import base64
import mimetypes
from urllib import request as urllib_request, error as urllib_error
from werkzeug.utils import secure_filename
from flask import Flask, request, jsonify, render_template, redirect, url_for, send_from_directory
from flask_cors import CORS  # Add CORS support
from dotenv import load_dotenv
from flask_pymongo import PyMongo
from twilio.rest import Client  # Twilio SMS Integration

load_dotenv()

app = Flask(__name__, static_folder="static")
CORS(app)  # Enable CORS for all routes

# MongoDB Configuration
app.config["MONGO_URI"] = os.getenv("MONGO_URI", "mongodb://localhost:27017/contactDB")
mongo = PyMongo(app)

# Twilio Configuration - UPDATE WITH YOUR REAL CREDENTIALS
TWILIO_SID = os.getenv("TWILIO_SID", "AC327d16ccdb54d5d440cda64e5f11b9d5")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "bec9b2280d18d832d47a624037350545")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER", "+18143343736")
YOUR_PHONE_NUMBER = os.getenv("YOUR_PHONE_NUMBER", "+918302725007")

client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip()


def _extract_json_from_text(text):
    """Try to parse a JSON object from a model text response."""
    if not text:
        return None

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    candidate = cleaned[start:end + 1]
    try:
        return json.loads(candidate)
    except Exception:
        return None


def build_default_doctor_advice(disease_details, questionnaire):
    """Create a reliable fallback guidance block for result UI."""
    trigger_hint = questionnaire.get("possible_triggers", "I don't know")
    started_when = questionnaire.get("started_when", "I don't know")

    return {
        "summary": disease_details.get(
            "description",
            "Skin condition detected. Please follow hygiene and monitor symptoms closely."
        ),
        "possible_cause": disease_details.get("cause", "Unknown"),
        "prevention_tips": [
            "Keep the affected area clean and dry.",
            "Avoid scratching or rubbing the skin.",
            "Use mild soap and avoid harsh cosmetic products.",
            "Do not share towels or personal skin items.",
            f"Watch for known trigger patterns: {trigger_hint}."
        ],
        "self_care_tips": [
            disease_details.get("treatment", "Follow prescribed topical care and hydration."),
            f"Track symptom progress since: {started_when}.",
            "Take clear follow-up photos every 2-3 days for monitoring."
        ],
        "what_to_avoid": [
            "Avoid self-prescribing strong steroid creams.",
            "Avoid very hot water over affected skin.",
            "Avoid unknown home remedies that can irritate skin."
        ],
        "when_to_see_doctor": "See a dermatologist urgently if pain, pus, fever, rapid spread, bleeding, or non-healing lesions occur."
    }


def predict_with_gemini(filepath, questionnaire):
    """Analyze the skin image and patient questionnaire using the Gemini multimodal API."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not configured in the environment variables.")

    # 1. Read and encode the image as Base64
    try:
        with open(filepath, "rb") as image_file:
            encoded_image = base64.b64encode(image_file.read()).decode("utf-8")
    except Exception as e:
        raise RuntimeError(f"Failed to read/encode image: {str(e)}")

    # 2. Get mime type
    mime_type, _ = mimetypes.guess_type(filepath)
    if not mime_type:
        mime_type = "image/jpeg"

    # 3. Construct prompt
    prompt = f"""
You are a world-class dermatologist and triage assistant. 
Analyze the uploaded skin image along with the patient's symptoms questionnaire and identify the most likely skin condition or disease.

Patient history & questionnaire context:
- Symptom onset: {questionnaire.get('started_when', "I don't know")}
- Possible triggers/patterns: {questionnaire.get('possible_triggers', "I don't know")}
- Known causes/family history: {questionnaire.get('known_causes', "I don't know")}
- Symptoms in patient's own words: {questionnaire.get('symptoms', "I don't know")}

CRITICAL INSTRUCTION: Since this is an AI tool, your assessment is for educational purposes only. Avoid definitive diagnoses, use words like "suggests", "indicates", or "most consistent with", and state that it must be verified by a licensed physician.

You must return your response in the following exact JSON format, containing no other text or explanation outside the JSON:
{{
  "disease": "Name of the predicted skin disease or condition (e.g., Acne Vulgaris, Atopic Dermatitis, Psoriasis, Seborrheic Keratoses, etc.)",
  "confidence": 85.0, 
  "description": "A clear, professional, medical description of the disease/condition",
  "cause": "Underlying cause, triggers, and environmental factors contributing to the condition",
  "treatment": "Typical general treatments and management protocols (over-the-counter and professional options)",
  "doctor_advice": {{
    "summary": "A concise, merged explanation for the patient combining the visual analysis and their questionnaire history",
    "possible_cause": "A friendly explanation of what likely caused this, in simple words",
    "prevention_tips": ["item1", "item2", "item3"],
    "self_care_tips": ["item1", "item2", "item3"],
    "what_to_avoid": ["item1", "item2", "item3"],
    "when_to_see_doctor": "Specific warning signs that require an urgent visit to a dermatologist (e.g. bleeding, rapid spread, fever, severe pain)"
  }}
}}
""".strip()

    # 4. Try models in order
    candidate_models = []
    if GEMINI_MODEL:
        candidate_models.append(GEMINI_MODEL)
    candidate_models.extend([
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-flash"
    ])

    # Remove duplicates
    deduped_models = []
    seen = set()
    for model_name in candidate_models:
        if model_name and model_name not in seen:
            deduped_models.append(model_name)
            seen.add(model_name)

    payload = {
        "contents": [{
            "parts": [
                {
                    "inlineData": {
                        "mimeType": mime_type,
                        "data": encoded_image
                    }
                },
                {
                    "text": prompt
                }
            ]
        }],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 1200,
            "responseMimeType": "application/json"
        }
    }

    last_error = None
    for model_name in deduped_models:
        for api_version in ["v1beta", "v1"]:
            endpoint = f"https://generativelanguage.googleapis.com/{api_version}/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
            try:
                req = urllib_request.Request(
                    endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST"
                )

                with urllib_request.urlopen(req, timeout=45) as response:
                    response_body = response.read().decode("utf-8")

                model_response = json.loads(response_body)
                candidates = model_response.get("candidates", [])
                if not candidates:
                    raise ValueError("Gemini response has no candidates")

                content = candidates[0].get("content", {})
                parts = content.get("parts", [])
                response_text = "\n".join(
                    part.get("text", "") for part in parts if isinstance(part, dict)
                ).strip()

                parsed = _extract_json_from_text(response_text)
                if parsed and "disease" in parsed:
                    # Successfully parsed valid response!
                    return parsed
                else:
                    raise ValueError("Could not parse valid JSON from Gemini response")

            except urllib_error.HTTPError as http_error:
                error_text = http_error.read().decode("utf-8", errors="ignore")
                last_error = f"model={model_name}, api={api_version}, code={http_error.code}, response={error_text}"
                if http_error.code in [400, 404]:
                    continue
                print(f"Gemini HTTP error for {model_name} ({api_version}): {http_error.code} - {error_text[:220]}")
                continue
            except Exception as e:
                last_error = f"model={model_name}, api={api_version}, error={str(e)}"
                continue

    raise RuntimeError(f"All Gemini models/endpoints failed. Last error: {last_error}")

def send_sms(message_body, to_phone=None):
    """Sends an SMS using Twilio API"""
    try:
        if not to_phone:
            to_phone = YOUR_PHONE_NUMBER
        
        # Clean and format phone number
        to_phone = to_phone.replace(" ", "").replace("-", "").replace("(", "").replace(")", "")
        
        # Add country code if not present
        if not to_phone.startswith("+"):
            if to_phone.startswith("91") and len(to_phone) == 12:
                to_phone = "+" + to_phone
            elif len(to_phone) == 10:
                to_phone = "+91" + to_phone
            else:
                to_phone = "+91" + to_phone
        
        print(f"📤 Sending SMS to {to_phone}")
        print(f"📝 Message content: {message_body[:100]}...")
        
        # Check if using demo credentials
        if TWILIO_SID.startswith("YOUR_ACTUAL"):
            print("🧪 DEMO MODE: SMS would be sent with real Twilio credentials")
            return "DEMO_SMS_SUCCESS"
        
        print(f"📱 Attempting to send SMS from {TWILIO_PHONE_NUMBER} to {to_phone}")
        
        message = client.messages.create(
            body=message_body,
            from_=TWILIO_PHONE_NUMBER,
            to=to_phone
        )
        return message.sid
    except Exception as e:
        error_msg = str(e)
        print(f"SMS sending failed: {error_msg}")
        
        # Check for specific Twilio errors
        if "unverified" in error_msg.lower():
            print("🔍 Issue: Phone number not verified. Please verify the number in Twilio Console.")
            return "UNVERIFIED_NUMBER"
        elif "authenticate" in error_msg.lower():
            print("🔍 Issue: Invalid Twilio credentials.")
            return "INVALID_CREDENTIALS"
        else:
            return "SMS_FAILED"

# Create upload directory
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# tensorflow/keras model loading and hardcoded disease_info database removed.
# Gemini Multimodal API is now used for dynamic skin condition predictions.

# Home route
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

# Route to serve uploaded images
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# Contact page route
@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "GET":
        return send_from_directory("contact-us", "public/index.html")
    
    elif request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        message = request.form.get("message")

        if not name or not email or not message:
            return jsonify({"error": "All fields are required"}), 400

        # Insert into MongoDB with safe fallback
        try:
            mongo.db.contacts.insert_one({"name": name, "email": email, "message": message, "timestamp": time.time()})
        except Exception as db_err:
            print(f"MongoDB connection failed. Writing message to fallback JSON: {db_err}")
            fallback_file = "contacts_fallback.json"
            contacts = []
            if os.path.exists(fallback_file):
                try:
                    with open(fallback_file, "r") as f:
                        contacts = json.load(f)
                except Exception:
                    pass
            contacts.append({"name": name, "email": email, "message": message, "timestamp": time.time()})
            try:
                with open(fallback_file, "w") as f:
                    json.dump(contacts, f, indent=4)
            except Exception as write_err:
                print(f"Failed to write contact message to fallback JSON: {write_err}")

        return jsonify({"message": "Message sent successfully!"}), 201

# Fetch messages from MongoDB with fallback
@app.route("/messages", methods=["GET"])
def get_messages():
    try:
        contacts = list(mongo.db.contacts.find({}, {"_id": 0}))
        return jsonify(contacts), 200
    except Exception as db_err:
        print(f"MongoDB offline. Reading contact messages from fallback JSON: {db_err}")
        fallback_file = "contacts_fallback.json"
        if os.path.exists(fallback_file):
            try:
                with open(fallback_file, "r") as f:
                    contacts = json.load(f)
                return jsonify(contacts), 200
            except Exception:
                pass
        return jsonify([]), 200

# Location page route
@app.route("/location", methods=["GET"])
def location():
    return render_template("location.html")

# SMS route
@app.route("/send_sms", methods=["POST"])
def send_sms_route():
    """Send SMS with disease prediction results"""
    print("🚨 SMS route called!")
    print(f"📥 Request data: {request.json}")
    try:
        data = request.json
        if not data:
            print("❌ No JSON data received")
            return jsonify({"status": "error", "message": "No data received"}), 400
            
        phone = data.get('phone')
        disease = data.get('disease')
        description = data.get('description', '')
        treatment = data.get('treatment', '')
        
        print(f"📞 Phone: {phone}")
        print(f"🦠 Disease: {disease}")
        print(f"📝 Description: {description[:50]}...")
        print(f"💊 Treatment: {treatment[:50]}...")
        
        # Validate phone number
        if not phone or len(phone) < 10:
            return jsonify({"status": "error", "message": "Valid phone number is required"})
        
        print(f"📱 Attempting to send SMS to: {phone}")
        print(f"🦠 Disease: {disease}")
        print(f"📝 Description length: {len(description)}")
        print(f"💊 Treatment length: {len(treatment)}")
        
        # Create message (without emojis for Twilio compatibility)
        message_body = f"""DermaSense.ai Skin Analysis Report

Disease Detected: {disease}

Description: {description[:150]}{'...' if len(description) > 150 else ''}

Treatment: {treatment[:150]}{'...' if len(treatment) > 150 else ''}

WARNING: This is an AI prediction. Please consult a dermatologist for accurate diagnosis.

Stay healthy!"""
        
        print(f"📤 Message to send: {message_body[:100]}...")
        
        # Send SMS
        sms_sid = send_sms(message_body, phone)
        
        if sms_sid == "DEMO_SMS_SUCCESS":
            print(f"🧪 SMS simulation successful!")
            return jsonify({"status": "success", "message": "SMS sent successfully (Demo Mode)", "sid": sms_sid})
        elif sms_sid == "UNVERIFIED_NUMBER":
            return jsonify({"status": "error", "message": "Phone number not verified. Please verify it in Twilio Console or try a different number."})
        elif sms_sid == "INVALID_CREDENTIALS":
            return jsonify({"status": "error", "message": "Invalid Twilio credentials. Please check your Account SID and Auth Token."})
        elif sms_sid and sms_sid not in ["SMS_FAILED", "UNVERIFIED_NUMBER", "INVALID_CREDENTIALS"]:
            print(f"✅ SMS sent successfully! SID: {sms_sid}")
            return jsonify({"status": "success", "message": "SMS sent successfully", "sid": sms_sid})
        else:
            return jsonify({"status": "error", "message": "Failed to send SMS - Unknown error"})
            
    except Exception as e:
        print(f"❌ SMS sending error: {str(e)}")
        return jsonify({"status": "error", "message": str(e)})

# Debug route to test if Flask is working
@app.route("/debug", methods=["GET"])
def debug():
    return jsonify({"status": "Flask server is working!", "routes": ["/", "/send_sms", "/test_sms", "/debug"]})

# Test SMS route
@app.route("/test_sms", methods=["GET", "POST"])
def test_sms():
    """Test SMS functionality"""
    try:
        if request.method == "GET":
            return """
            <!DOCTYPE html>
            <html>
            <head><title>Test SMS - DermaSense.ai</title></head>
            <body style="font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px;">
                <h2>🧪 Test SMS Functionality</h2>
                <p><strong>Note:</strong> This is a Twilio Trial Account. SMS can only be sent to verified phone numbers.</p>
                <form method="POST">
                    <input type="tel" name="phone" placeholder="Enter phone number (+919876543210)" required style="padding: 10px; width: 300px; margin: 10px 0;">
                    <br>
                    <button type="submit" style="padding: 10px 20px; background: #007bff; color: white; border: none; cursor: pointer;">Test SMS</button>
                </form>
                <hr>
                <h3>📋 Instructions:</h3>
                <ol>
                    <li>Visit <a href="https://console.twilio.com/us1/develop/phone-numbers/manage/verified" target="_blank">Twilio Console - Verified Numbers</a></li>
                    <li>Click "Add a new number"</li>
                    <li>Enter and verify your phone number</li>
                    <li>Then test SMS here</li>
                </ol>
            </body>
            </html>
            """
        
        phone = request.form.get('phone')
        if not phone:
            return "Phone number required"
        
        message = "🧪 Test SMS from DermaSense.ai - Twilio is working! Your phone number can now receive disease analysis reports."
        sms_sid = send_sms(message, phone)
        
        if sms_sid == "UNVERIFIED_NUMBER":
            return f"""
            <!DOCTYPE html>
            <html>
            <body style="font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px;">
                <h2>⚠️ Phone Number Not Verified</h2>
                <p><strong>Phone Number:</strong> {phone}</p>
                <p>This number is not verified with Twilio. Trial accounts can only send SMS to verified numbers.</p>
                <h3>To verify your number:</h3>
                <ol>
                    <li><a href="https://console.twilio.com/us1/develop/phone-numbers/manage/verified" target="_blank">Go to Twilio Console</a></li>
                    <li>Click "Add a new number"</li>
                    <li>Enter: <strong>{phone}</strong></li>
                    <li>Complete the verification process</li>
                    <li>Come back and test again</li>
                </ol>
                <a href="/test_sms" style="color: #007bff;">← Back to Test</a>
            </body>
            </html>
            """
        elif sms_sid and sms_sid not in ["SMS_FAILED", "INVALID_CREDENTIALS"]:
            return f"""
            <!DOCTYPE html>
            <html>
            <body style="font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px;">
                <h2>✅ SMS Sent Successfully!</h2>
                <p><strong>Phone Number:</strong> {phone}</p>
                <p><strong>Message SID:</strong> {sms_sid}</p>
                <p>Check your phone for the test message. This number can now receive disease analysis reports from DermaSense.ai!</p>
                <a href="/test_sms" style="color: #007bff;">← Test Another Number</a>
            </body>
            </html>
            """
        else:
            return f"""
            <!DOCTYPE html>
            <html>
            <body style="font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px;">
                <h2>❌ SMS Failed</h2>
                <p><strong>Phone Number:</strong> {phone}</p>
                <p>Failed to send SMS. Please check Twilio credentials or try again.</p>
                <a href="/test_sms" style="color: #007bff;">← Try Again</a>
            </body>
            </html>
            """
            
    except Exception as e:
        return f"❌ Error: {str(e)}"

# Predict route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        print("🔍 Dynamic Prediction request received (Gemini API)")
        if "file" not in request.files:
            print("❌ No file in request")
            return jsonify({"error": "No file uploaded!"}), 400
        
        file = request.files["file"]
        print(f"📁 File received: {file.filename}")
        if file.filename == "":
            print("❌ Empty filename")
            return jsonify({"error": "No selected file!"}), 400
        
        # Validate file type
        if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
            return jsonify({"error": "Invalid file type. Please upload an image."}), 400
        
        # Create secure filename with timestamp
        filename = secure_filename(file.filename)
        timestamp = str(int(time.time()))
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        
        # Ensure upload directory exists
        os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
        
        # Save the file
        file.save(filepath)
        print(f"💾 File saved to: {filepath}")
        
        # Verify file was saved correctly
        if not os.path.exists(filepath):
            return jsonify({"error": "Failed to save uploaded file"}), 500

        # Symptom questionnaire values from the frontend popup
        questionnaire = {
            "started_when": request.form.get("started_when", "I don't know").strip() or "I don't know",
            "possible_triggers": request.form.get("possible_triggers", "I don't know").strip() or "I don't know",
            "known_causes": request.form.get("known_causes", "I don't know").strip() or "I don't know",
            "symptoms": request.form.get("symptoms", "I don't know").strip() or "I don't know"
        }

        # Predict dynamically using Gemini API
        print("🔄 Starting dynamic Gemini prediction...")
        prediction_result = predict_with_gemini(filepath, questionnaire)
        
        predicted_disease = prediction_result.get("disease", "Unknown Skin Condition")
        confidence = prediction_result.get("confidence", 80.0)
        description = prediction_result.get("description", "No information available.")
        cause = prediction_result.get("cause", "Unknown.")
        treatment = prediction_result.get("treatment", "Consult a dermatologist for evaluation.")
        doctor_advice = prediction_result.get("doctor_advice", {})

        # Create URL for the uploaded image
        image_url = f"/uploads/{filename}"

        result = {
            "disease": predicted_disease,
            "confidence": confidence,
            "description": description,
            "cause": cause,
            "treatment": treatment,
            "image_path": image_url,
            "questionnaire": questionnaire,
            "doctor_advice": {
                "status": "ok",
                "model_used": GEMINI_MODEL or "gemini-2.5-flash",
                **doctor_advice
            }
        }

        print(f"✅ Prediction complete: {predicted_disease} ({confidence:.2f}%)")
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ Prediction error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
