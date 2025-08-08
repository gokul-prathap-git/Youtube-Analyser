import os
import json
import pickle
import requests
import numpy as np
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from urllib.parse import quote_plus
from flask import Flask, request, jsonify, render_template

# --- 1. SETUP & CONFIGURATION ---
load_dotenv()
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

app = Flask(__name__)

# --- 2. EMBEDDED PROMPTS ---
PROMPTS = {
    "analyze": """
    You are a world-class YouTube strategy consultant... (Full prompt content)
    """,
    "chat": """
    You are "YouTube Idea Bot," a friendly and encouraging conversational AI...
    ...**You MUST include the special tag `[GENERATE_PROFILE]` at the very end of your response.**
    ...
    **Conversation History:**
    {conversation_history}
    Now, continue the conversation...
    """,
    "generate_from_chat": """
    You are a YouTube channel development assistant...
    ...
    **Conversation History to Synthesize:**
    {conversation_history}
    ...
    """
} 

# --- 3. MACHINE LEARNING MODEL LOADING ---
MODEL = None
SCALER = None
try:
    with open('youtube_popularity_model.pkl', 'rb') as f: artifacts = pickle.load(f)
    MODEL = artifacts['model']
    SCALER = artifacts['scaler']
    print("✅ Machine Learning model and scaler loaded.")
except FileNotFoundError:
    print("❌ ERROR: 'youtube_popularity_model.pkl' not found. Run training script.")

# --- 4. HELPER FUNCTIONS ---
def call_gemini_api(prompt):
    if not GEMINI_API_KEY: raise Exception("Gemini API key not set.")
    payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"responseMimeType": "application/json"}}
    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}"
    res = requests.post(api_url, headers={"Content-Type": "application/json"}, data=json.dumps(payload), timeout=90)
    res.raise_for_status()
    result = res.json()
    content_text = result['candidates'][0]['content']['parts'][0]['text']
    clean_text = content_text.strip().replace("```json", "").replace("```", "").strip()
    return json.loads(clean_text)

def call_gemini_api_text(prompt):
    if not GEMINI_API_KEY: raise Exception("Gemini API key not set.")
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}"
    res = requests.post(api_url, headers={"Content-Type": "application/json"}, data=json.dumps(payload), timeout=60)
    res.raise_for_status()
    return res.json()['candidates'][0]['content']['parts'][0]['text']

def resolve_channel_id(identifier):
    if not YOUTUBE_API_KEY: raise Exception("YouTube API key not configured.")
    clean_id = identifier.strip()
    if "youtube.com/channel/" in clean_id: return clean_id.split("/channel/")[1].split("/")[0]
    if clean_id.startswith("UC") and len(clean_id) == 24: return clean_id
    if "youtube.com/@" in clean_id or clean_id.startswith("@"):
        handle = clean_id.split('/@')[-1].split('/')[0] if "youtube.com/@" in clean_id else clean_id.lstrip('@')
        search_url = f"https://www.googleapis.com/youtube/v3/channels?part=id&forHandle={handle}&key={YOUTUBE_API_KEY}"
    else:
        safe_query = quote_plus(clean_id)
        search_url = f"https://www.googleapis.com/youtube/v3/search?part=snippet&q={safe_query}&type=channel&maxResults=1&key={YOUTUBE_API_KEY}"
    res = requests.get(search_url, timeout=10)
    res.raise_for_status()
    res_json = res.json()
    if not res_json.get('items'): raise Exception(f"Channel '{identifier}' not found.")
    return res_json['items'][0]['id'] if 'forHandle' in search_url else res_json['items'][0]['id']['channelId']

def get_popular_videos(channel_id):
    if not YOUTUBE_API_KEY: return []
    url = f"https://www.googleapis.com/youtube/v3/search?part=snippet&channelId={channel_id}&order=viewCount&maxResults=4&type=video&key={YOUTUBE_API_KEY}"
    res = requests.get(url, timeout=10)
    res.raise_for_status()
    return [{"id": i['id']['videoId'], "title": i['snippet']['title'], "thumbnailUrl": i['snippet']['thumbnails']['high']['url']} for i in res.json().get('items', [])]

def predict_subscribers_and_score(channel_stats, snippet):
    if not MODEL or not SCALER: return 0, 0
    views = float(channel_stats.get('viewCount', 0)); total_videos = float(channel_stats.get('videoCount', 0))
    subscribers = float(channel_stats.get('subscriberCount', 1)); total_likes = views * 0.02
    engagement_rate = (total_likes / subscribers) if subscribers > 0 else 0
    published_at_str = snippet.get('publishedAt', datetime.now().isoformat() + "Z")
    published_at = datetime.strptime(published_at_str, "%Y-%m-%dT%H:%M:%SZ")
    months_active = (datetime.now() - published_at).days / 30.44
    posting_frequency = (total_videos / months_active) if months_active > 1 else total_videos
    feature_data = pd.DataFrame([{'views': views, 'total_videos': total_videos, 'total_likes': total_likes, 'posting_frequency': posting_frequency, 'engagement_rate': engagement_rate}])
    features_scaled = SCALER.transform(feature_data)
    predicted_log_subs = MODEL.predict(features_scaled)
    predicted_subs = np.expm1(predicted_log_subs)[0]
    growth_ratio = (predicted_subs / subscribers) if subscribers > 0 else 1.0
    score = min(max(int(growth_ratio * 50), 5), 99)
    return int(predicted_subs), score


# --- 5. FLASK ROUTES ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_channel():
    # This route is already complete and correct
    try:
        data = request.get_json()
        channel_identifier = data.get('channel_identifier')
        if not channel_identifier: return jsonify({'message': 'Channel identifier cannot be empty'}), 400
        
        channel_id = resolve_channel_id(channel_identifier)
        channel_url = f"https://www.googleapis.com/youtube/v3/channels?part=snippet,statistics&id={channel_id}&key={YOUTUBE_API_KEY}"
        channel_response = requests.get(channel_url, timeout=10)
        channel_response.raise_for_status()
        channel_data = channel_response.json()
        if not channel_data.get('items'): return jsonify({'message': 'Channel not found on YouTube.'}), 404
        channel_item = channel_data['items'][0]
        
        predicted_subs, popularity_score = predict_subscribers_and_score(channel_item.get('statistics', {}), channel_item.get('snippet', {}))
        popular_videos = get_popular_videos(channel_id)
        
        prompt = PROMPTS["analyze"].format(
            channel_title=channel_item['snippet']['title'],
            channel_description=channel_item['snippet'].get('description', 'N/A'),
            subscriber_count=channel_item['statistics'].get('subscriberCount', 0),
            view_count=channel_item['statistics'].get('viewCount', 0),
            video_title_1=popular_videos[0]['title'] if popular_videos else "N/A",
            video_title_2=popular_videos[1]['title'] if len(popular_videos) > 1 else "N/A",
            video_title_3=popular_videos[2]['title'] if len(popular_videos) > 2 else "N/A",
            video_title_4=popular_videos[3]['title'] if len(popular_videos) > 3 else "N/A"
        )
        full_analysis = call_gemini_api(prompt)
        if not full_analysis: raise Exception("Failed to get analysis from GenAI model.")
        
        return jsonify({
            "channelData": channel_item, "popularityScore": popularity_score, "popularVideos": popular_videos,
            "predictedCategory": full_analysis.get('predictedCategory'),
            "llmAnalysis": f"Model-Predicted Subscribers: {predicted_subs:,.0f}. {full_analysis.get('llmAnalysis')}",
            "recommendations": full_analysis.get('recommendations')
        })
    except Exception as e:
        print(f"!!!!!!!!!! ❌ An error occurred in /analyze route: {e} !!!!!!!!!!!")
        return jsonify({'message': str(e)}), 500

@app.route('/chat', methods=['POST'])
def chat():
    """Handles the conversational chatbot for generating channel ideas."""
    try:
        data = request.get_json()
        history = data.get('history', [])
        
        formatted_history = "\n".join([f"{item['role'].title()}: {item['parts'][0]['text']}" for item in history])
        
        chat_prompt = PROMPTS["chat"].format(conversation_history=formatted_history)
        bot_reply_text = call_gemini_api_text(chat_prompt)
        if not bot_reply_text: raise Exception("Chatbot failed to reply.")

        if "[GENERATE_PROFILE]" in bot_reply_text:
            final_message_to_user = bot_reply_text.replace("[GENERATE_PROFILE]", "").strip()
            history.append({"role": "model", "parts": [{"text": final_message_to_user}]})
            final_formatted_history = "\n".join([f"{item['role'].title()}: {item['parts'][0]['text']}" for item in history])
            
            generation_prompt = PROMPTS["generate_from_chat"].format(conversation_history=final_formatted_history)
            profile_data = call_gemini_api(generation_prompt)
            if not profile_data: raise Exception("Failed to generate final profile data from conversation.")
            
            return jsonify({ "reply": final_message_to_user, "history": history, "is_final": True, "profile_data": profile_data })
        else:
            history.append({"role": "model", "parts": [{"text": bot_reply_text}]})
            return jsonify({ "reply": bot_reply_text, "history": history, "is_final": False, "profile_data": None })
            
    except Exception as e:
        print(f"!!!!!!!!!! ❌ An error occurred in /chat route: {e} !!!!!!!!!!!")
        return jsonify({'message': str(e)}), 500

# --- 6. APP STARTUP ---
if __name__ == '__main__':
    if not all([YOUTUBE_API_KEY, GEMINI_API_KEY]):
        print("❌ FATAL: API keys are not set. Check your .env file.")
    elif MODEL and SCALER:
        app.run(debug=True)
    else:
        print("Flask app not started due to model loading failure.")