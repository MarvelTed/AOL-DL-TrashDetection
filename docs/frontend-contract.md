# Frontend handoff: trash picture classification API

API contract version: 1.0.0. Updated: 2026-11-29.

The backend runs on **8000**. The backend owns the saved model, image preprocessing and inference. A frontend captures/selects a picture, uploads it, and displays the returned JSON. The browser examples below assume Vite on port **5173**.

This repository now includes a Flutter camera client in [frontend/](../frontend/). See [Flutter client](#flutter-client) below for its setup and platform-specific API URLs. The Vite examples below remain applicable to browser clients; native Flutter clients do not use browser CORS.

## Flutter client

The Flutter app captures one still image and sends it to `POST /predict`. Start
the API from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/serve_images.py --host 127.0.0.1 --port 8000
```

In another terminal, launch the app from `frontend/`. For an Android emulator,
point it at the host computer using `10.0.2.2`:

```powershell
Set-Location frontend
flutter pub get
flutter run --dart-define=TRASHVISION_API_BASE_URL=http://10.0.2.2:8000
```

The app's default API URL is `http://127.0.0.1:8000`, suitable when it runs
directly on the same computer. For a physical device, make the API reachable
on the trusted local network and provide the computer's LAN address:

```powershell
.\.venv\Scripts\python.exe scripts/serve_images.py --host 0.0.0.0 --port 8000
Set-Location frontend
flutter run --dart-define=TRASHVISION_API_BASE_URL=http://192.168.1.10:8000
```

Replace `192.168.1.10` with the computer's actual LAN address. The app reads
`TRASHVISION_API_BASE_URL` at build/run time. Do not expose the development API
to an untrusted network.

## Start the backend using the project environment

Open PowerShell in the repository root and run:

```powershell
.\.venv\Scripts\python.exe scripts/serve_images.py --host 127.0.0.1 --port 8000
```

- `.\.venv\Scripts\python.exe` is the Python interpreter with this project's installed dependencies (the command starts with `.` to refer to the current folder).
- `scripts/serve_images.py` starts the FastAPI server and loads the selected trained model once.
- The explicit host/port keep this example at `http://127.0.0.1:8000`, even if hosting environment variables were previously set.

Keep this terminal running while the frontend is being used. Stop the backend with **Ctrl+C**. Start the frontend separately from its own project folder using its normal development command, typically `npm run dev`.

After the backend finishes loading:

- **http://127.0.0.1:8000/health** reports ready status, model name and supported classes.
- **http://127.0.0.1:8000/docs** lets you test **POST /predict** by choosing an image.
- API base URL for the frontend: **http://127.0.0.1:8000**.

The startup script is [serve_images.py](../scripts/serve_images.py). The selected model is currently EfficientNetB0; it uses saved weights to analyze requests.

## Existing frontend helper

The reusable helper already exists in [frontend-client.ts](frontend-client.ts). It:

1. Accepts a browser `File` and the backend base URL.
2. Wraps the file in `FormData` under the required field name `file`.
3. Sends it to `POST /predict`.
4. Parses the JSON response.
5. Throws an error for failed HTTP responses, which the UI can display.

Basic usage:

```typescript
const result = await classifyPicture(
  capturedImageFile,
  "http://127.0.0.1:8000",
);

console.log(result.label);
console.log(result.score);
console.log(result.class_scores);
```

Here `capturedImageFile` is the JPEG/PNG/WebP `File` created by the frontend's capture or file-selection logic. The helper's optional third argument is an `AbortSignal` for cancellation.

### Configure the URL once and expose a one-file function

Suggested placement in the **frontend project**:

1. Copy this repository's `docs/frontend-client.ts` to the frontend's `src/api/frontend-client.ts`.
2. Create `src/api/trash.ts` with this small wrapper:

```typescript
import { classifyPicture } from "./frontend-client";

const API_BASE_URL = "http://127.0.0.1:8000";

export function analyzeImage(file: File) {
  return classifyPicture(file, API_BASE_URL);
}
```

UI components now only need:

```typescript
const result = await analyzeImage(capturedImageFile);
```

An optional Vite alternative is to read the URL from `import.meta.env.VITE_TRASH_API_BASE_URL`, with the value `http://127.0.0.1:8000` in the frontend's `.env.local`. Use one configuration location for the URL.

These frontend paths are suggested integration examples; this backend repository does not contain the team's actual frontend application.

## Example: Capture button to JSON result

Suppose the preview shows a plastic bottle and the user clicks **Capture**:

```text
Capture click
  -> browser copies one video frame into a JPEG File
  -> analyzeImage(file)
  -> classifyPicture(file, API_BASE_URL)
  -> POST http://127.0.0.1:8000/predict
  -> backend validates, prepares and classifies the image
  -> JSON response
  -> frontend displays the predicted material and model score
```

The frontend owns camera permission and the live preview. The backend receives **one still picture per request**. The following TypeScript example can go in the frontend's `src/capture.ts`, assuming the wrapper above is in `src/api/trash.ts`:

```typescript
import { analyzeImage } from "./api/trash";

export async function captureAndAnalyze(video: HTMLVideoElement) {
  if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
    throw new Error("Wait for the camera preview to be ready.");
  }

  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  const context = canvas.getContext("2d");
  if (!context) throw new Error("Could not create the captured image.");
  context.drawImage(video, 0, 0);

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (image) => image
        ? resolve(image)
        : reject(new Error("Could not capture the image.")),
      "image/jpeg",
      0.9,
    );
  });

  const file = new File([blob], "capture.jpg", { type: "image/jpeg" });
  return analyzeImage(file);
}
```

Bind `captureAndAnalyze(videoElement)` to the Capture button using the frontend framework. During that button handler:

1. Disable the button and show **Analyzing...**.
2. Await the returned prediction.
3. Display `result.label`, `result.score` and, optionally, `result.class_scores`.
4. On failure, show the error message.
5. Re-enable the button in a `finally` block.

For example, a `plastic` result with a model score of `0.91` can be displayed as **Predicted material: Plastic â€” Model score: 0.91**. These values are illustrative, not a measured prediction for a particular capture.

Inside the backend, [api.py](../trashvision/api.py) receives the file and calls [predict.py](../trashvision/predict.py). The predictor checks the image, honors orientation, converts to RGB, resizes using the model metadata (224 x 224 for the current EfficientNet), normalizes pixels, runs inference, chooses the highest-scoring class and builds the JSON response.

## Request contract

- Method/path: **POST /predict**
- Body: **multipart/form-data**
- File field name: **file**
- Supported pictures: JPEG, PNG, WebP; maximum 10 MiB and 25 megapixels.
- Picture content: one main item; one label is returned for the whole picture.
- No authentication header is currently configured.
- Let the browser generate the multipart Content-Type header and boundary.

For reference, this is the upload logic that the helper handles:

```javascript
const form = new FormData();
form.append("file", selectedFile);

const response = await fetch("http://127.0.0.1:8000/predict", {
  method: "POST",
  body: form,
});

const result = await response.json();
if (!response.ok) {
  throw new Error(
    typeof result.detail === "string" ? result.detail : "Classification failed",
  );
}
```

## Success: HTTP 200

Illustrative response values:

```json
{
  "label": "plastic",
  "score": 0.82,
  "class_scores": {
    "cardboard": 0.02,
    "glass": 0.03,
    "metal": 0.02,
    "paper": 0.06,
    "plastic": 0.82,
    "trash": 0.05
  },
  "model": "efficientnetb0",
  "elapsed_ms": 50.0,
  "score_note": "Model scores are not calibrated probabilities of correctness."
}
```

Labels are cardboard, glass, metal, paper, plastic, trash. Display score as a model score; it is not a guarantee of correctness. The classifier does not return object boxes, recycling instructions, multi-object results or reliable unknown/background rejection.

`elapsed_ms` measures backend picture processing after the file is received, not the browser/network round trip or server startup.

## Errors

| Status | Meaning | Typical detail |
| --- | --- | --- |
| 400 | Empty, unreadable, unsupported or excessively large-pixel image | String in detail |
| 413 | File exceeds 10 MiB | String in detail |
| 422 | Required file field missing or request validation failed | FastAPI validation detail array |
| 500 | Unexpected backend/model failure | Treat as a service error |

Handle network failures separately from HTTP responses. Show an error and allow another capture or file selection. A connection failure can mean the backend terminal is not running.

## Health, documentation and CORS

- **GET /health** reports ready status, model name and supported classes after model loading.
- **GET /docs** opens interactive API documentation.
- **GET /openapi.json** returns the current schema; [openapi.json](../deployment/openapi.json) is a handoff snapshot.
- Default allowed frontend origins are **http://localhost:5173** and **http://127.0.0.1:5173**.
- CORS is still relevant on the same computer because ports 5173 and 8000 are different origins.
- Browsers handle CORS OPTIONS automatically; the frontend does not need to send a manual OPTIONS call.
- If the frontend changes its port, configure its exact origin using `TRASHVISION_ALLOWED_ORIGINS` before starting the backend.

The frontend team handles capture/selection and UI state. The existing backend handles image preparation, model inference and the stable JSON response.
