# Vein ID

A multi-layer login system built by DAOSTEM students.

| Layer | Question | How we check it |
| --- | --- | --- |
| Who you are | Is this your body? | Face recognition now, vein recognition next (850 nm infrared + NoIR camera) |
| What you have | Do you have your phone? | 6-digit code sent by SMS |
| Where you are | Is this a normal place for you? | Phone GPS compared with home. Far away = ask for more |

Biometric data stays on the Raspberry Pi. Nothing about your face or veins is uploaded.

## Folders

| Folder | What is inside |
| --- | --- |
| `server/` | Python server for the Pi: camera, face recognition, website, SMS codes |
| `vein/` | Infrared vein camera test |
| `app/` | MIT App Inventor app (`VeinID.aia`) |
| `lessons/` | Practice files: face recognition lab, QR code demo |

## Run the server on the Pi

```
cd server
python3 -m venv --system-site-packages venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then edit .env if you use Twilio
python app.py
```

Scan the QR code on the screen with the VeinID app, or open the address it shows in a browser.

## Run the vein test

```
cd vein
python3 vein_test.py
```

## Team rules for Git

1. **Pull before you start:** `git pull`
2. Work on your own file when you can, so two people don't change the same lines.
3. **Commit small and often:** `git add .` then `git commit -m "what you changed"`
4. **Push when it works:** `git push`
5. Never commit `.env`, `faces.json`, or photos of people.
