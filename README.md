# Realtime Twitter Sentiment Analysis Dashboard (Modernized)

A modern take on the classic Twitter sentiment dashboard using:
- Streamlit for the dashboard UI
- Twitter API v2 (via tweepy) for fetching tweets
- Hugging Face Transformers with VADER fallback for sentiment analysis
- Plotly for charts

## What's new vs the older approach
- **Transformer model** with VADER fallback instead of classical ML (KMeans/TF-IDF/Word2Vec).
- **Twitter API v2** for reliable tweet fetching (requires API credentials).
- **Robust error handling** with automatic fallback to VADER sentiment analysis.
- **Simple, fast setup** with Streamlit and cached inference.

## Features
- **Search** by keyword or by username (e.g., `@jack`).
- **Filters** for date range, language, and max tweet count.
- **Visuals**: sentiment distribution, trend over time, tweet volume, top languages.
- **Table** of sample tweets with predicted sentiment and confidence.
- **Automatic fallback** from transformer to VADER if model fails.

## Requirements
- Python 3.10+
- Twitter API credentials (Bearer Token)
- Windows 10/11, macOS, or Linux

## Setup

### 1. Get Twitter API Credentials
1. Go to https://developer.twitter.com/en/portal/dashboard
2. Create a new app or use an existing one
3. Generate a Bearer Token
4. Create a `.env` file in the project root and add your token:

```bash
# Create .env file
echo "TWITTER_BEARER_TOKEN=your_actual_token_here" > .env
```

**Or manually create `.env` file with:**
```
TWITTER_BEARER_TOKEN=your_actual_token_here
```

**Alternative: Set environment variable directly:**
```powershell
# Windows PowerShell
$env:TWITTER_BEARER_TOKEN="your_token_here"

# Windows CMD
set TWITTER_BEARER_TOKEN=your_token_here

# Linux/Mac
export TWITTER_BEARER_TOKEN=your_token_here
```

### 2. Install Dependencies (Windows PowerShell shown)
```powershell
# 1) Create and activate a virtual environment
python -m venv .venv
. .venv\Scripts\Activate.ps1

# 2) Upgrade pip
python -m pip install --upgrade pip

# 3) Install dependencies
pip install -r requirements.txt

# If PyTorch install fails, install a matching build from: https://pytorch.org/get-started/locally/
# Example CPU-only (versions may change):
# pip install torch --index-url https://download.pytorch.org/whl/cpu

# 4) Run the app
streamlit run app.py
```

## Usage
1. Create a `.env` file with your Twitter API token (see setup above)
2. Run `streamlit run app.py`
3. Choose search mode: Keyword or Username
4. Enter a keyword (e.g., `openai`) or a handle (e.g., `@sundarpichai`)
5. Optionally set date range, language, and max tweets
6. Click "Fetch & Analyze" to see charts and the sample table

## Notes & Tips
- **API Limits**: Twitter API v2 has rate limits. The app handles this automatically.
- **Sentiment Analysis**: Uses transformer model first, falls back to VADER if needed.
- **Date Range**: Limited to last 7 days for recent tweets (Twitter API v2 limitation). The UI automatically constrains date selection.
- **Model Download**: First run downloads transformer weights (~hundreds of MB). Subsequent runs are cached.
- **Performance**: GPU (CUDA) speeds up transformer inference if available.
- **Time Constraints**: Twitter API requires at least 10 seconds between start/end times and current time.

## Troubleshooting
- **"Twitter API credentials not found"**: Set your `TWITTER_BEARER_TOKEN` environment variable.
- **"Rate limit exceeded"**: Wait a few minutes and try again.
- **"Transformer model failed"**: The app will automatically use VADER sentiment analysis.
- **PyTorch installation issues**: Follow the CPU-only installation link in setup instructions.

## Project Structure
```
.
├─ app.py                  # Streamlit app
├─ requirements.txt        # Dependencies
├─ src/
│  ├─ __init__.py
│  ├─ fetch.py             # Tweet fetching via Twitter API v2
│  └─ sentiment.py         # Transformer + VADER sentiment inference
└─ README.md
```

## License
MIT (replace as needed)
