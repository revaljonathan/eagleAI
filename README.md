# Phishing URL Detection & Early Warning

A Streamlit app for URL-only phishing triage, model explanations, and a top-site allowlist guard.

## Requirements

- Python 3.10 or newer
- pip

## Run the app

### macOS / Linux

```bash
cd /path/to/this/project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Windows (PowerShell)

```powershell
cd C:\path\to\this\project
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks the activation script, allow it for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Windows (Command Prompt)

```bat
cd C:\path\to\this\project
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open <http://localhost:8501> after Streamlit starts. Stop the app with `Ctrl+C`.

## Dataset

The raw training data is **not included** in this repository. You must obtain it yourself.

To retrain or regenerate the reports, provide (look at dataset_source.txt):

- `PhiUSIIL_Phishing_URL_Dataset.csv` in the project root, from the original PhiUSIIL dataset distribution.
- `ealvaradob/urls.json` inside an `ealvaradob/` folder

You do **not** need the raw dataset just to run the app. The included `models/` and `outputs/` artifacts are enough for inference.

To retrain:

```bash
python -m pip install -r requirements-train.txt
python -m src.eda
python -m src.train_classical
```

## Optional

Set a password for the app:

```bash
# macOS / Linux
export APP_PASSWORD="your-password"

# PowerShell
$env:APP_PASSWORD="your-password"

# Command Prompt
set APP_PASSWORD=your-password
```

Refresh the top-site allowlist:

```bash
python scripts/fetch_top_sites.py --limit 10000
```
