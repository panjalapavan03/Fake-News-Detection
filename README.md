# NewsGuard AI: Evidence-Based Fake News Checker

Checks an English news claim against published fact-checks, Google News and Wikipedia.
An AI model (Groq gpt-oss or Gemini) judges the claim using only that evidence and cites its sources.
Verdicts: **TRUE, FALSE, MISLEADING, LIKELY TRUE, LIKELY FALSE, UNVERIFIED**.
"Likely" verdicts are the AI's judgement and are not confirmed by sources.

## Setup (Windows PowerShell)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml
streamlit run app.py
```

## API keys (in `.streamlit/secrets.toml`)
| Key | Needed? | Where to get it |
|---|---|---|
| `GROQ_API_KEY` | One AI key is needed | https://console.groq.com/keys |
| `GEMINI_API_KEY` | Alternative to Groq | https://aistudio.google.com/apikey |
| `GOOGLE_FACT_CHECK_API_KEY` | Optional | Google Cloud Console, enable "Fact Check Tools API" |

Free tiers have rate limits.
Do not enter private information.

## Optional: writing-style model
Put ISOT `Fake.csv` and `True.csv` in `dataset/`
(https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset), then run
`python train_model.py`. It is shown for text of 6 words or more and is not a fact check.

## Test
```powershell
pytest                                  # offline unit tests
$env:GROQ_API_KEY = "your_key"
python evaluate.py                      # real accuracy on eval_claims.csv
```

## Where it can be used
- Checking a forwarded social media or WhatsApp message before sharing it
- A first check by students, journalists or content moderators
- Media literacy demonstrations

## Questions it handles well
- Well reported public events: "India landed near the Moon's south pole in 2023."
- Widely debunked rumours: "5G towers spread COVID-19."
- Yes/no questions: "Is it true that Argentina won the 2022 World Cup?"
- Established facts covered by Wikipedia

## Questions it cannot reliably answer
- Very breaking news, small local events, private matters
- Predictions ("Who will win the next election?") and opinions ("Which party is best?")
- Images, video, audio, or non-English text

## Limitations
No checker is 100% correct. News search returns headlines only. Read the sources.
