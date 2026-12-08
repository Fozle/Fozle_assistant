import ollama
import whisper
import speech_recognition as sr
import pyttsx3
import numpy as np
import os

# ১. গ্লোবাল সেটআপ: স্পিড বাড়ানোর জন্য মডেলটি লুপের বাইরে লোড করা হয়েছে
print("Initializing Fozle Brain... Please wait.")
voice_model = whisper.load_model("base") 

def read_personal_file(filename="arafat_data.txt"):
    """আপনার ডক ফাইল থেকে তথ্য পড়ার ফাংশন"""
    if os.path.exists(filename):
        try:
            with open(filename, "r", encoding="utf-8") as file:
                return file.read()
        except Exception as e:
            return f"Error reading file: {e}"
    return ""

def speak(text):
    """রোবটের কথা বলার ফাংশন"""
    if not text: return
    print(f"\nFozle: {text}")
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 195) # কথা বলার গতি (Normal 200)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except: pass

def listen():
    """ইউজারের কথা শোনার ফাংশন"""
    r = sr.Recognizer()
    r.pause_threshold = 1.2 # ইউজার চুপ করলে কতক্ষণ পর প্রসেসিং শুরু হবে
    with sr.Microphone() as source:
        print("\n--- Listening ---")
        r.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = r.listen(source, timeout=None, phrase_time_limit=8)
            audio_data = np.frombuffer(audio.get_raw_data(convert_rate=16000, convert_width=2), np.int16).astype(np.float32) / 32768.0
            result = voice_model.transcribe(audio_data, fp16=False, language='en')
            return result["text"].strip()
        except: return None

def main():
    # সেশন ভেরিয়েবল
    current_user = "Guest"
    is_verified = False
    
    # নেগেটিভ ফিল্টার: এই শব্দগুলো থাকলে সেটিকে নাম হিসেবে ধরা হবে না
    ignore_list = ["done", "tired", "busy", "finished", "happy", "ready", "beginner", "new", "learning", "student", "close"]
    
    speak("System Online. I am Fozle. Tell me your name.")
    
    while True:
        user_text = listen()
        if not user_text: continue
        print(f"You: {user_text}")

        lower_text = user_text.lower()

        # ২. সেশন রিসেট বা লগআউট লজিক (Security Fix)
        if any(word in lower_text for word in ["close", "exit", "goodbye", "stop", "logout"]):
            is_verified = False
            current_user = "Guest"
            speak("Session closed. Your data is now locked. Goodbye!")
            # লুপটি চালু থাকবে কিন্তু ডাটা এক্সেস বন্ধ হয়ে যাবে
            continue

        # ৩. স্মার্ট আইডেন্টিটি ম্যানেজমেন্ট
        name_keywords = ["arafat", "arrafat", "arabat", "arafat"]
        
        if ("i am" in lower_text or "my name is" in lower_text):
            # যদি ইগনোর লিস্টের কোনো শব্দ থাকে তবে নাম পরিবর্তন করবে না
            if any(word in lower_text for word in ignore_list):
                pass 
            
            elif any(name in lower_text for name in name_keywords):
                current_user = "Arafat"
                is_verified = True
                speak("Identity confirmed. Access granted to your file.")
                continue
            else:
                # অন্য কেউ নাম বললে
                is_verified = False
                try:
                    words = lower_text.split()
                    target = "am" if "am" in lower_text else "is"
                    idx = words.index(target) + 1
                    current_user = words[idx].capitalize().strip(".,!")
                    speak(f"Hello {current_user}, I am Fozle. How can I help?")
                except:
                    current_user = "Guest"
                continue

        # ৪. ডাটা এক্সেস কন্ট্রোল (Context Layer)
        personal_keywords = ["routine", "schedule", "medicine", "class", "gym", "my data", "assignment"]
        is_asking_private = any(word in lower_text for word in personal_keywords)

        if is_verified and current_user == "Arafat":
            if is_asking_private:
                # আরাফাতের জন্য লোকাল ফাইল পড়া
                data = read_personal_file()
                system_prompt = f"User: Arafat. Data context: {data}. Answer very shortly in 1 sentence."
            else:
                # আরাফাতের সাথে সাধারণ আড্ডা
                system_prompt = "User: Arafat. General talk. Do not share personal schedule unless asked."
        else:
            # অন্য ইউজারের জন্য সিকিউরিটি প্রম্পট
            if is_asking_private:
                system_prompt = "User is not verified. Access Denied. Do NOT provide Arafat's data. Tell them to identify first."
            else:
                system_prompt = f"User is {current_user}. Be polite but brief. You are Fozle, a general AI assistant."

        # ৫. ওল্লামা জেনারেটিভ রেসপন্স
        try:
            response = ollama.chat(model='llama3.2:3b', messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_text}
            ])
            speak(response['message']['content'])
        except Exception as e:
            print(f"Ollama Error: {e}")
            speak("Brain connection issue. Please make sure Ollama is running.")

if __name__ == "__main__":
    main()