# Nyaya AI — improved hackathon prototype

## Run locally
1. Install Python 3.10 or newer.
2. In this folder run: `python -m pip install -r requirements.txt`
3. Run tests: `python -m pytest -q`
4. Start app: `streamlit run app.py`

## What improved
- Extracted pure text/classification/validation logic into `nyaya_core.py`.
- Added input length and control-character validation.
- Kept SQL operations parameterized; added database indexes and SQLite busy timeout.
- Added Hindi and Hinglish sample keywords.
- Added automated unit tests for classification and validation.
- Added a prototype privacy warning.

## Important limitations — do not present as production-secure
This is a hackathon prototype, not an official government service. It does not yet provide user authentication, role-based access control, encryption at rest, a managed database, audit logging, backups, abuse/rate limiting, or a verified Hindi-language model. SQLite storage on a hosted demo may be ephemeral. Do not collect real citizen personal data until these controls and a privacy/legal review are implemented.

The classifier is a transparent keyword heuristic. Its displayed indicator is not a calibrated probability. Recurring complaint clusters are investigation signals, not proof of root cause. Officials must verify reports and recommendations.
