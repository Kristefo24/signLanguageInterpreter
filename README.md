# Final Project - Sign Language Interpreter

This project is a real-time sign language interpretation system built with Python.
It uses webcam input, MediaPipe hand landmarks, a machine learning classifier, and speech synthesis to convert hand gestures into spoken text.

## Project Structure

- `collect_data.py` — collect labeled hand gesture data from the webcam and save it to `gesture_data.csv`.
- `train_model.py` — train a gesture recognition model on the collected dataset and save it to `gesture_model.pkl`.
- `predict.py` — run the live sign language interpreter with webcam input and speak detected sentences.
- `gesture_data.csv` — current gesture dataset.
- `gesture_model.pkl` — saved trained model.
- `hand_detection.txt` — legacy/alternative data collection draft.

## Setup

1. Activate the project virtual environment:
   - `c:/Users/chris/Documents/TechIT/Final_Project/.venv/Scripts/activate`
2. Install dependencies:
   - `pip install -r requirements.txt`

## Usage

### Collect gesture data

```bash
# Single-hand gesture
python collect_data.py --label A

# Two-hand gesture
python collect_data.py --label H --two-hands
```

### Train the model

```bash
python train_model.py --data gesture_data.csv --model gesture_model.pkl --report training_report.txt
```

### Run the interpreter

```bash
python predict.py --model gesture_model.pkl
```

## Controls in `predict.py`

- `C` — clear the current sentence state
- `S` — speak the current sentence immediately
- `W` — save the current sentence to `sentences_log.txt`
- `Q` or `ESC` — exit the application

## Special Gestures

The system recognizes special gesture labels for control:
- `space` or `pause` — insert a word break
- `stop`, `end`, or `period` — finalize and speak the sentence
- `clear` or `delete` — clear the current state
- `backspace` — remove the last letter or word

## Notes

- The system supports up to 2 hands; features are always 126 (63 per hand, padded with zeros if fewer).
- For two-hand gestures, use `--two-hands` in `collect_data.py` to ensure exactly 2 hands are required for collection.
- The model distinguishes gestures based on feature patterns (e.g., zeros indicate single-hand).
- `smart_format()` converts gesture sequences into readable text and applies basic capitalization.
- Model training now saves an evaluation report with accuracy, classification metrics, and confusion matrix.
- Sentences can be saved to a log file for review.

## Next Improvements

- Add more gesture classes and special gestures such as `SPACE`, `CLEAR`, and `STOP`.
- Add a confusion matrix and metrics visualization.
- Improve dataset balance and collect more varied samples.
- Create a user-facing presentation and report with before/after results.
