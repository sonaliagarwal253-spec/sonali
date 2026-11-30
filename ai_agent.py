import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

SYSTEM_PROMPT = """
You are an AI Pedagogical Co-Pilot and Classroom Intelligence Agent.
Analyze anonymized classroom telemetry and suggest concise, practical teaching actions.

Rules:
1. Act as an assistive suggestion tool, never a critic.
2. Diagnose likely engagement or pacing patterns from the numbers.
3. Give 3 short bulleted actions the instructor can try right away.
4. Keep the response under 150 words.
"""


def generate_teaching_suggestions(session_summary: dict) -> str:
    user_prompt = f"""
    Session Topic: {session_summary['topic']}
    Attendance Status: {session_summary['attendance_status']} (Marked at: {session_summary['attendance_time']})
    Average Engagement Score: {session_summary['avg_engagement']}/100
    Latest Engagement Score: {session_summary['latest_engagement']}/100
    Average Movement Index: {session_summary['avg_movement']}
    Classroom Audio Activity Level: {session_summary['audio_level']}/100
    Trend Direction: {session_summary['trend']}
    """
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                ),
            )
            return response.text
        except ServerError:
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
            else:
                return "Gemini is temporarily busy (503). Click Generate AI Teaching Suggestions again in a moment."
        except Exception as e:
            return f"Could not reach Gemini API: {e}"
