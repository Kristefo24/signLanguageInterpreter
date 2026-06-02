import argparse
import os
import time
import threading
import pickle
from collections import Counter
from difflib import get_close_matches

import cv2
import mediapipe as mp
import pyttsx3
import wordninja

# ================= UI SETTINGS =================
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)
CYAN = (255, 255, 0)
BLACK = (0, 0, 0)
RED = (0, 0, 255)

# ================= PARAMETERS =================
MODEL_PATH = "gesture_model.pkl"
VOCABULARY_FILE = "vocabulary.txt"
WORD_GAP = 2.0        # seconds of pause to separate words
SENTENCE_GAP = 3.0    # seconds of no hand detection to finalize sentence
STABLE_THRESHOLD = 5  # consecutive matching frames required to accept a gesture
MIN_CONFIDENCE = 0.55
CORRECTION_THRESHOLD = 0.85  # Auto-accept corrections above this similarity
SENTENCES_LOG = "sentences_log.txt"

# ================= SPEECH =================
engine = pyttsx3.init()
engine.setProperty("rate", 150)


def speak_async(text):
    text = text.strip()
    if not text:
        return

    def run():
        engine.say(text)
        engine.runAndWait()

    threading.Thread(target=run, daemon=True).start()


# ================= UTILITIES =================
def smart_format(words):
    result = []

    for w in words:
        if not w:
            continue

        if len(w) > 3:
            split_words = wordninja.split(w.lower())
            result.extend(split_words)
        else:
            result.append(w.lower())

    text = " ".join(result).strip().capitalize()
    text = text.replace(" i ", " I ")
    return text


def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")

    with open(path, "rb") as f:
        return pickle.load(f)


def finalize_token(sentence, current_token):
    if current_token:
        sentence.append("".join(current_token))
        current_token.clear()


def finalize_sentence(sentence):
    if not sentence:
        return ""

    formatted = smart_format(sentence)
    speak_async(formatted)
    return formatted


def finalize_sentence_with_correction(sentence, vocabulary):
    if not sentence:
        return ""

    formatted = smart_format(sentence)
    words = formatted.split()
    
    corrected_words = []
    for word in words:
        corrected, confidence = correct_word(word, vocabulary)
        corrected_words.append(corrected)
    
    final_text = " ".join(corrected_words)
    speak_async(final_text)
    return final_text


def clear_state(sentence, current_token):
    sentence.clear()
    current_token.clear()


def save_sentences(sentences, log_file=SENTENCES_LOG):
    if not sentences:
        return
    with open(log_file, "a", encoding="utf-8") as f:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        formatted = smart_format(sentences)
        f.write(f"[{timestamp}] {formatted}\n")


def load_vocabulary(vocab_file=VOCABULARY_FILE):
    if not os.path.exists(vocab_file):
        return []
    with open(vocab_file, "r", encoding="utf-8") as f:
        return [line.strip().upper() for line in f if line.strip()]


def correct_word(word, vocabulary, threshold=CORRECTION_THRESHOLD):
    word_upper = word.upper()
    if word_upper in vocabulary:
        return word_upper, 1.0  # Perfect match
    
    matches = get_close_matches(word_upper, vocabulary, n=1, cutoff=threshold)
    if matches:
        return matches[0], threshold  # Auto-accept
    
    return word_upper, 0.0  # No match


# ================= MAIN =================
def main(model_path):
    model = load_model(model_path)
    vocabulary = load_vocabulary()
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam")

    current_token = []
    sentence = []
    last_prediction = None
    stable_count = 0
    locked_gesture = None
    sentence_spoken = False

    last_time = time.time()
    last_detection_time = time.time()

    prediction_text = "N/A"
    confidence_value = 0.0
    gesture_counts = Counter()

    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    ) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            current_time = time.time()
            detected = False
            predicted_label = None
            num_hands = 0

            if results.multi_hand_landmarks:
                detected = True
                last_detection_time = current_time

                num_hands = len(results.multi_hand_landmarks)
                data = []

                for hand_landmarks in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    base = hand_landmarks.landmark[0]
                    hand_data = []
                    for lm in hand_landmarks.landmark:
                        hand_data.extend([lm.x - base.x, lm.y - base.y, lm.z - base.z])
                    data.extend(hand_data)

                # Pad to 126 features if only one hand
                while len(data) < 126:
                    data.append(0.0)

                prediction = model.predict([data])[0]
                confidence = max(model.predict_proba([data])[0])
                confidence_value = confidence

                if confidence >= MIN_CONFIDENCE:
                    predicted_label = str(prediction)
                    gesture_counts[predicted_label] += 1
                else:
                    predicted_label = "Low confidence"

                if predicted_label != "Low confidence":
                    if prediction == last_prediction:
                        stable_count += 1
                    else:
                        stable_count = 1

                    last_prediction = prediction

                    if stable_count >= STABLE_THRESHOLD and prediction != locked_gesture:
                        locked_gesture = prediction

                        if current_time - last_time > WORD_GAP and current_token:
                            finalize_token(sentence, current_token)

                        normalized_label = str(prediction).strip()
                        normalized_lower = normalized_label.lower()

                        if normalized_lower in {"space", "pause"}:
                            finalize_token(sentence, current_token)
                        elif normalized_lower in {"stop", "end", "period"}:
                            finalize_token(sentence, current_token)
                            if sentence:
                                finalize_sentence_with_correction(sentence, vocabulary)
                                sentence.clear()
                                sentence_spoken = True
                                locked_gesture = None
                                last_prediction = None
                                stable_count = 0
                        elif normalized_lower in {"clear", "delete"}:
                            clear_state(sentence, current_token)
                        elif normalized_lower == "backspace":
                            if current_token:
                                current_token.pop()
                            elif sentence:
                                sentence.pop()
                        else:
                            current_token.append(normalized_label)

                        last_time = current_time
                        if normalized_lower not in {"stop", "end", "period"}:
                            sentence_spoken = False

                        last_time = current_time
                        if normalized_lower not in {"stop", "end", "period"}:
                            sentence_spoken = False
                else:
                    stable_count = 0
                    last_prediction = None

            else:
                if current_time - last_detection_time > SENTENCE_GAP:
                    finalize_token(sentence, current_token)
                    if sentence:
                        finalize_sentence_with_correction(sentence, vocabulary)
                        sentence.clear()
                        sentence_spoken = True
                        last_time = current_time  # Reset timing for next sentence
                    locked_gesture = None
                    last_prediction = None
                    stable_count = 0

                last_prediction = None
                stable_count = 0
                locked_gesture = None

            cv2.rectangle(frame, (0, 0), (880, 180), BLACK, -1)

            status_text = "HAND DETECTED" if detected else "NO HAND DETECTED"
            status_color = GREEN if detected else RED
            cv2.putText(frame, status_text, (10, 25), FONT, 0.7, status_color, 2)

            cv2.putText(frame, f"Prediction: {predicted_label}", (10, 55), FONT, 0.7, WHITE, 2)
            cv2.putText(frame, f"Confidence: {confidence_value:.2f}", (10, 85), FONT, 0.7, CYAN, 2)
            cv2.putText(frame, f"Hands: {num_hands}", (10, 105), FONT, 0.7, GREEN, 2)
            cv2.putText(frame, f"Current Word: {''.join(current_token)}", (10, 125), FONT, 0.7, GREEN, 2)

            display_text = smart_format(sentence + current_token)
            cv2.putText(frame, f"Sentence: {display_text}", (10, 155), FONT, 0.7, WHITE, 2)

            cv2.putText(frame, "Controls: C=Clear | S=Speak | W=Save | Q/ESC=Exit", (10, 175), FONT, 0.6, CYAN, 1)

            cv2.imshow("Sign Language Interpreter", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
            if key == ord("c"):
                clear_state(sentence, current_token)
                sentence_spoken = False
                sentence_started = False
                last_time = current_time
            if key == ord("s") and sentence:
                finalize_sentence_with_correction(sentence, vocabulary)
                sentence_spoken = True
                sentence.clear()
                sentence_started = False
            if key == ord("w") and (sentence or current_token):
                save_sentences(sentence + current_token)
                print("Sentence saved to log.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the sign language interpreter.")
    parser.add_argument("--model", "-m", default=MODEL_PATH, help="Path to the trained gesture model file.")
    args = parser.parse_args()
    main(args.model)
