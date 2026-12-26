# Farming Advice for Beginners Using AI

A Karnataka-focused Flask application for beginner farmers. It includes AI crop recommendations, a crop calendar, farming guidance and a farm expense tracker.

## Main features

- Farmer registration in two steps: email first, then name, mobile number and password.
- Email/password login, secure password hashing, logout and protected farmer pages.
- Individual farmer dashboard with four feature cards.
- Random Forest crop recommendation using the existing district-and-season model. Soil and water suitability remain additional rule-based adjustments.
- Farmer-friendly season labels: Kharif is shown as Rainy Season, Rabi as Winter Season, Summer as Summer Season, and Whole Year remains Whole Year. Original model values are preserved internally.
- Per-farmer recommendation history stored in SQLite, with downloadable PDF reports.
- Crop Calendar and Farming Guidance for 40 crops, with locally stored crop illustrations and English/Kannada interface support.
- Expense and income records, monthly totals, and profit/loss summaries separated by farmer account.

## Run on Windows / VS Code

1. Extract the ZIP file.
2. Open the `farm_advisor` folder (the folder containing `app.py`) in VS Code.
3. Open the VS Code terminal (PowerShell) and run:

   ```powershell
   python -m venv venv
   venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   python train_model.py
   python app.py
   ```

4. Open `http://127.0.0.1:5000` in Chrome.
5. Register with an email address, then enter your farmer details and create a password. Existing farmers can use Login.
6. Use the English | ಕನ್ನಡ switch in the navigation bar.

The included `model.joblib` was trained with scikit-learn 1.8.0, which is pinned in `requirements.txt` for compatibility. The setup command also retrains the model from the included Karnataka dataset. Do not delete `model.joblib` after training. If the model file is missing, train it again.

## Database and account security

- SQLite database: `farm.db` (created automatically on first run).
- Farmer passwords are stored as Werkzeug password hashes, never as plain text.
- Recommendation history and expense records are associated with the logged-in farmer.
- The app automatically adds the `farmer_id` column to an older expense table if needed. Older expense rows created before accounts existed are retained in the database but are not automatically assigned to a new farmer, to avoid exposing one farmer's records to another.
- Set a private secret key before deploying beyond a local college demonstration. In PowerShell, for the current terminal session, use:

  ```powershell
  $env:FARM_ADVISOR_SECRET="replace-with-a-long-random-secret"
  ```

## Recommendation explanation

The Random Forest model uses district and season. Soil type and water availability are applied as rule-based suitability adjustments; they are not claimed to be trained model inputs. Recommendation match scores compare the returned crop options and are not probabilities of successful harvest or yield.

The farmer-facing season labels are translated for readability while the original internal values (`Kharif`, `Rabi`, `Summer`, `Whole Year`) remain unchanged for compatibility with the trained model and dataset.

## Crop Calendar and Farming Guidance

The application uses the included Karnataka crop knowledge base for 40 crops. Crop illustrations are stored locally under `static/crops/`. Calendar dates are estimates calculated from the selected planting date and crop-stage information. Weather, crop variety and field conditions can change the actual schedule.

Guidance is general educational information. Confirm crop-specific fertilizer quantities, pest diagnosis and pesticide decisions with the local Raitha Samparka Kendra / KVK or agriculture department.

## PDF reports

Recommendation PDF reports are generated using ReportLab. If a PDF cannot be generated, check that `reportlab` is installed by running `pip install -r requirements.txt`.
