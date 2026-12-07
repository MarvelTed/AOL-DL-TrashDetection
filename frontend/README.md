# TrashSort

The Flutter app captures a still image and sends it to the TrashSort API for
material classification.

## Run in Chrome or Edge

Start the backend from the repository root after setting up the Python
environment and placing the model bundle in `deployment/model`:

```powershell
.\.venv\Scripts\python.exe scripts\serve_images.py --model .\deployment\model\model.keras --host 127.0.0.1 --port 8000
```

In a second PowerShell window, run this from the repository root:

```powershell
cd frontend
flutter pub get
flutter run -d web-server --web-hostname 127.0.0.1 --web-port 5173
```

Open <http://127.0.0.1:5173> and allow camera access. Flutter automatically
sends requests to `http://127.0.0.1:8000`. Use `--dart-define=TRASHVISION_API_BASE_URL=...`
when the backend runs at a different address.

See the [frontend handoff](../docs/frontend-contract.md) for the API contract
and instructions for other devices.
