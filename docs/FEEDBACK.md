# Playground feedback

The form stays hidden until you set up storage. Only the rating is required.
Each row contains the submission time in UTC, rating, comments, feature requests,
SDK interest and optional contact. No playground inputs or results are attached.

## Local

Run once from the repo root before starting Streamlit.

```sh
mkdir -p -m 700 .private
python -c 'import csv; from deploy.streamlit.playground_feedback import HEADER, LOCAL_FILE; csv.writer(LOCAL_FILE.open("x", newline="")).writerow(HEADER)'
```

Open `.private/feedback.csv` to see responses. Keep it private and out of Git.

## Streamlit Cloud

1. In your private Google Sheet, name the tab **Feedback** and add the six headers above in order.
2. Open **Extensions → Apps Script**. Replace the starter code with [feedback.gs](../deploy/streamlit/feedback.gs). Save, select `setup` and click **Run**. Approve access using the sheet owner's account.
3. Open **Project Settings → Script Properties**. Copy `FEEDBACK_SECRET` directly to Streamlit secrets. Keep it out of chat, logs and Git.
4. Choose **Deploy → New deployment → Web app**. Execute as yourself and allow **Anyone** so Streamlit can submit without signing in. Keep the spreadsheet restricted. The endpoint is public and rejects submissions without the secret.
5. In the app's **Settings → Secrets**, add this block alongside any existing settings. Use the deployment URL ending in `/exec`.

```toml
[feedback]
url = "https://script.google.com/macros/s/DEPLOYMENT_ID/exec"
secret = "replace-with-FEEDBACK_SECRET"
```

After deploying the playground, submit a synthetic rating and verify one row appears in **Feedback**.
A timeout can cause duplicates on retry. Remove contact details after follow-up.

To rotate the secret, delete only `FEEDBACK_SECRET` in Script Properties, run `setup` again and update Streamlit.
Run `node --test tests/feedback.test.cjs` from the repo root to test the script offline.
