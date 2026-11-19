# Frontend handoff: trash picture classification API

API contract version: 1.0.0. The backend owner supplies the deployed base URL. A local URL is useful only when the backend is reachable from the developer's computer; no public deployment URL has been created yet.

## Request

- Method/path: **POST /predict**
- Body: **multipart/form-data**
- File field name: **file**
- Supported pictures: JPEG, PNG, WebP; maximum 10 MiB and 25 megapixels.
- Picture content: one main item; one label is returned for the whole picture.
- No authentication header is currently configured.
- Let the browser generate the multipart Content-Type header and boundary.

```javascript
const form = new FormData();
form.append("file", selectedFile);

const response = await fetch(`${apiBaseUrl}/predict`, {
  method: "POST",
  body: form,
});
const result = await response.json();
if (!response.ok) throw new Error(result.detail ?? "Classification failed");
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

elapsed_ms measures backend picture processing after the file is received, not browser/network/cold-start time.

## Errors

| Status | Meaning | Typical detail |
| --- | --- | --- |
| 400 | Empty, unreadable, unsupported or excessively large-pixel image | String in detail |
| 413 | File exceeds 10 MiB | String in detail |
| 422 | Required file field missing or request validation failed | FastAPI validation detail array |
| 500 | Unexpected backend/model failure | Treat as a service error |

Handle network failures separately from HTTP responses. Show loading state and allow the user to choose another image.

## Health, documentation and CORS

- **GET /health** returns ready status, model name and supported class list after startup/model loading.
- **GET /docs** opens the backend's interactive API documentation.
- **GET /openapi.json** returns the current schema; a handoff snapshot is in deployment/openapi.json.
- Default browser origins: http://localhost:5173 and http://127.0.0.1:5173.
- Provide your production frontend origin to the backend owner so they can set TRASHVISION_ALLOWED_ORIGINS. No trailing path is needed.
- Browsers handle CORS OPTIONS automatically; do not add a manual OPTIONS call.

For Vite, use VITE_TRASH_API_BASE_URL for the provided backend URL. localhost on a colleague's machine is not the backend owner's laptop.

A framework-independent TypeScript helper is in [frontend-client.ts](frontend-client.ts).
