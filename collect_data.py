import argparse
import csv
import os

import cv2
import mediapipe as mp

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)
CYAN = (255, 255, 0)
BLACK = (0, 0, 0)


def parse_args():
    parser = argparse.ArgumentParser(description="Collect labeled gesture data for model training.")
    parser.add_argument("--label", "-l", help="Gesture label to record.")
    parser.add_argument("--output", "-o", default="gesture_data.csv", help="Output CSV file for gesture data.")
    parser.add_argument("--two-hands", action="store_true", help="Collect data for two-hand gestures (concatenates features from both hands).")
    return parser.parse_args()


def main():
    args = parse_args()
    label = args.label or input("Enter gesture label: ").strip()
    if not label:
        raise ValueError("A gesture label is required.")

    output_file = args.output
    if not os.path.exists(output_file):
        with open(output_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["label"] + [f"f{i}" for i in range(126)])

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Unable to access the webcam.")

    sample_count = 0

    with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                num_hands = len(results.multi_hand_landmarks)
                if args.two_hands and num_hands != 2:
                    continue  # Skip if not exactly two hands

                data = []
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    base_x = hand_landmarks.landmark[0].x
                    base_y = hand_landmarks.landmark[0].y
                    base_z = hand_landmarks.landmark[0].z

                    for lm in hand_landmarks.landmark:
                        data.extend([lm.x - base_x, lm.y - base_y, lm.z - base_z])

                # Pad to 126 features
                while len(data) < 126:
                    data.append(0.0)

                with open(output_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([label] + data)
                    sample_count += 1

            cv2.rectangle(frame, (0, 0), (600, 120), BLACK, -1)
            cv2.putText(frame, f"Label: {label}", (10, 25), FONT, 0.8, GREEN, 2)
            cv2.putText(frame, f"Samples: {sample_count}", (10, 55), FONT, 0.8, WHITE, 2)
            cv2.putText(frame, f"Hands: {len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0}", (10, 85), FONT, 0.7, CYAN, 1)
            cv2.putText(frame, "ESC = Exit", (10, 110), FONT, 0.7, CYAN, 1)

            cv2.imshow("Collect Data", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()