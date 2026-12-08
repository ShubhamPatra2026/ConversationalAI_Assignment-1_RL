# Hosting ServiceMate for the examiner (Streamlit Community Cloud, free)

Goal: the examiner opens **one link** and uses the app with the real model – no clone, no install,
no API key. The key is stored in Streamlit's secret store, **never in the GitHub repository**.

## How the key stays safe
* The repository contains no key (`.env` and `.streamlit/secrets.toml` are in `.gitignore`).
* The key is pasted once into the hosted app's **Settings → Secrets**. Streamlit passes it to the app
  as an environment variable; it is not shown to visitors and not stored in git.
* `app.py` sends the stored key **only to the endpoint it was configured for** (Google AI Studio). If a
  visitor switches the sidebar to another provider or URL, they must type their own key – so nobody
  can redirect the app to their own server to capture the key. The key is never printed or logged.
* It is a free-tier key without billing: the worst case is that someone uses up the free daily quota,
  not a bill. You can delete or rotate it at aistudio.google.com at any time.

## One-time setup (about 10 minutes, done by the repository owner)
1. Go to **share.streamlit.io** and sign in with GitHub (ShubhamPatra2026). For a private repository,
   allow Streamlit to access private repositories when asked.
2. Click **Create app → Deploy a public app from GitHub** and choose
   * Repository: `ShubhamPatra2026/ConversationalAI_Assignment-1_RL`
   * Branch: `main` (or the `assignment-1` tag's commit once it exists)
   * Main file path: `app.py`
3. Open **Advanced settings**: Python version **3.12**, and paste this into **Secrets**
   (use your real key in the last line; keep the quotes):
   ```toml
   SM_PROVIDER = "openai_compat"
   SM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
   SM_MODEL = "gemma-4-26b-a4b-it"
   SM_MAXTOK_NLU = "4096"
   SM_MAXTOK_REACT = "4096"
   SM_MAXTOK_RESPOND = "4096"
   SM_MAX_RETRIES = "20"
   SM_API_KEY = "paste-your-Google-AI-Studio-key-here"
   ```
4. Click **Deploy**. After a few minutes the app runs at a URL like
   `https://<name>.streamlit.app`. Open it, click **Start session**, ask a question: there must be
   no red "Model endpoint is not working" banner.
5. Sharing (app → **Share**):
   * simplest for the examiner: keep the app **public** and put the link on page 1 of the report;
   * stricter: make it **private** and invite the examiner's e-mail (she then signs in once).
   The repository itself can stay private either way.

## Notes
* The hosted app starts from the seed data (`data/rules.json` and the built-in library database);
  demo changes (reservations, payments) are not permanent and reset when the app restarts.
  **Reset demo data** in the sidebar also restores the seed.
* Its conversations are logged to the hosted `logs/app_log.jsonl` – not to the experiment log in the
  repository; the report numbers come only from `logs/servicemate_log.jsonl` (final runs).
* The free endpoint sometimes answers "503 high demand"; the app retries automatically, so a reply
  can take up to a minute.
* Locally nothing changes: `.env` (or `python scripts/set_api_key.py`) for a key, or the offline mock.
