# Final Project Progress

## Current milestone

- Built a real-time sign language interpreter using webcam input.
- Upgraded core scripts for better stability, usability, and reporting.

## Completed upgrades

1. `predict.py`
   - Added model file path argument.
   - Added gesture stability filtering and confidence thresholding.
   - Added keyboard controls: `C` clear, `S` speak, `Q`/`ESC` exit.
   - Added improved UI overlay with prediction, confidence, and sentence state.

2. `train_model.py`
   - Added CLI argument support for dataset, model, and report paths.
   - Added stratified train/test splitting.
   - Added classification report and confusion matrix output.
   - Added saving of an evaluation report file.

3. `collect_data.py`
   - Added CLI label argument.
   - Added sample count display.
   - Added dataset header creation when the CSV file does not exist.

4. Documentation
   - Added `README.md` for usage and project overview.
   - Added `requirements.txt` for dependency management.
   - Added `project_progress.md` for tracking development and report planning.

## Next recommended tasks

- Collect more gesture samples for each class.
- Add special gesture labels for word breaks and sentence control.
- Add model comparison and visualization (confusion matrix heatmap, accuracy curves).
- Create a report section with project goals, dataset details, results, and next steps.
- Prepare presentation slides with architecture, demo, and metrics.

## Notes for the report

- Record each step: data collection, model training, prediction results.
- Capture screenshots or short demo video of `predict.py` running.
- Compare before/after behavior as improvements are added.
