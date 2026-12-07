# Running ServiceMate on BITS VDI (Prayogshala)

The lab VDI image and its network rules can change between semesters, so the
steps below cover the common situations. Check your lab instructions for the
exact way to open a terminal and a browser inside the VDI.

## 1. Open the VDI and a terminal
Log in to the BITS Prayogshala / virtual lab portal, start your Linux VDI,
and open a **Terminal** inside it.

## 2. Check Python
```bash
python3 --version          # 3.10 or newer is recommended (3.9 also works)
python3 -m venv --help >/dev/null && echo "venv OK"
```
If `venv` is missing but Anaconda/Miniconda is installed, use conda instead:
```bash
conda create -y -n servicemate python=3.11
conda activate servicemate
```

## 3. Get the code
```bash
# Option A – the VDI can reach GitHub
git clone https://github.com/ShubhamPatra2026/ConversationalAI_Assignment-1_RL.git
cd ConversationalAI_Assignment-1_RL

# Option B – GitHub is blocked: upload the ZIP to the VDI, then
unzip ConversationalAI_Assignment-1_RL.zip && cd ConversationalAI_Assignment-1_RL
```

## 4. Install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
**If pip cannot reach the internet** (timeouts / proxy errors):

* If the lab gives you a proxy: `pip install --proxy http://<host>:<port> -r requirements.txt`
* Otherwise build a *wheelhouse* on your own laptop (same Python minor version
  as the VDI, Linux x86-64) and copy it over:
  ```bash
  # on your laptop
  pip download -r requirements.txt -d wheelhouse \
      --platform manylinux2014_x86_64 --python-version 3.11 --only-binary=:all:
  # copy the wheelhouse/ folder to the VDI, then on the VDI:
  pip install --no-index --find-links wheelhouse -r requirements.txt
  ```

## 5. Choose a model
```bash
cp .env.example .env
nano .env        # or any editor
```
* **No internet on the VDI?** keep `SM_PROVIDER=mock` – the whole app, tests and
  demo work offline (deterministic stand-in model; see README for what it is).
* **Internet allowed:** set `SM_PROVIDER=openai_compat` plus `SM_BASE_URL`,
  `SM_MODEL`, `SM_API_KEY` (e.g. Groq free tier).
* **Ollama installed on the VDI:** `ollama pull qwen2.5:3b`, then
  `SM_BASE_URL=http://localhost:11434/v1`, `SM_MODEL=qwen2.5:3b`, `SM_API_KEY=` (empty).

## 6. Run the app
```bash
./run_app.sh            # or: streamlit run app.py --server.port 8501 --server.headless true
```
Open the **browser inside the VDI** at <http://localhost:8501>.

* Port already used → `./run_app.sh 8502` and open <http://localhost:8502>.
* No usable browser in the VDI / port blocked → use the terminal chat instead:
  `python scripts/cli_chat.py --member M1001 --date 2026-12-15`
* `streamlit: command not found` → the venv is not active: `source .venv/bin/activate`.
* "inotify watch limit reached" → already handled by `.streamlit/config.toml`
  (`fileWatcherType = "none"`).

## 7. Run the tests and experiments (evidence for the report)
```bash
python -m pytest -q tests                  # unit tests
python eval/run_tests.py --tag vdi_check   # 52 end-to-end cases
./scripts/run_all_experiments.sh           # everything for the report (archives old log first)
```
Take screenshots of the VDI desktop showing the terminal + browser (the brief
asks for screenshots from BITS Prayogshala in the report).
