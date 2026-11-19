# Open the endpoint and deploy the picture backend

The backend and frontend are separate services. Your responsibility is to run this API and give the frontend developers its **base URL**, API contract, and supported origins. They send image files to POST /predict; they do not need the model weights or W&B credentials.

The current environment has no Docker installation or connected deployment account. The Dockerfile, Linux inference requirements and model bundle are prepared; a container build and public cloud deployment have not been verified here.

## 1. Try the endpoint locally

```powershell
.\.venv\Scripts\python.exe scripts/serve_images.py
```

Open http://127.0.0.1:8000/docs, expand POST /predict, select Try it out, choose a picture, and Execute. GET /health confirms that the model is loaded.

For a separate Vite frontend on your own computer, use API base URL http://127.0.0.1:8000. CORS allows http://localhost:5173 and http://127.0.0.1:5173 by default.

Localhost on a teammate's computer points to their computer. It cannot reach your laptop's localhost API.

For a same-network test, start:

```powershell
.\.venv\Scripts\python.exe scripts/serve_images.py --host 0.0.0.0 --port 8000
```

Give the teammate your computer's actual LAN IP, for example http://192.168.1.20:8000. Both computers need network reachability, and the OS firewall must permit that port. 0.0.0.0 is a listening address, not the URL to give them. Use a public HTTPS deployment for remote collaboration.

## 2. Package the selected model

The weights are ignored by Git, so publishing source code alone is insufficient. Create an explicit deployment bundle:

```powershell
.\.venv\Scripts\python.exe scripts/package_deployment.py
```

This copies model.keras, metadata.json and a checksum manifest into deployment/model/. If Docker is on another computer, copy that generated directory along with the source files; a Git clone alone does not contain the model weights. Use --model to choose another checkpoint. If intentionally rebuilding an existing bundle, pass --replace. There is no training or W&B dependency in the deployed inference process.

## 3. Build and test the Docker image

Install [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/) on a suitable computer, start its engine, then run:

```powershell
docker build --platform linux/amd64 -t trash-api:v1 .
docker run --rm -p 8000:8000 -e TRASHVISION_ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173 trash-api:v1
```

Open /health and /docs at http://127.0.0.1:8000 and submit a picture again. The image includes the packaged weights; raw training images, W&B credentials, local caches and the Windows virtual environment are excluded.

The container uses requirements-api.txt, resolved for Linux x86_64/Python 3.11. Do not substitute the Windows training lock. The server binds to 0.0.0.0 and reads PORT, defaulting to 8000. Run one server process initially so TensorFlow loads one model copy.

## 4. Publish the container image

Replace YOUR_DOCKERHUB_USER with your own registry username:

```powershell
docker login
docker tag trash-api:v1 YOUR_DOCKERHUB_USER/trash-api:v1
docker push YOUR_DOCKERHUB_USER/trash-api:v1
```

These are instructions for you to execute when ready. No image or Git branch has been published by this task. The registry receives the packaged model as part of the image; use the registry visibility appropriate for your project.

## 5. Deploy on Render

One documented route that does not require publishing this Git repository is a prebuilt container:

1. Sign in to Render and choose **New > Web Service > Existing Image**.
2. Enter docker.io/YOUR_DOCKERHUB_USER/trash-api:v1. Add registry credentials if the image is private.
3. Choose a region and compute plan. A 2 GB RAM instance is a reasonable starting estimate for TensorFlow inference; verify actual memory/startup logs and the current price in the dashboard.
4. Set the health check path to **/health**.
5. Set **TRASHVISION_ALLOWED_ORIGINS** to the frontend's exact origins, for example http://localhost:5173,https://frontend.example.com. Use the frontend origin here, not the backend's own URL.
6. Keep the Docker command unchanged. It binds to 0.0.0.0 and reads Render's PORT variable.
7. Create the web service, wait for the model to load and the health check to pass, then open the generated HTTPS /health and /docs URLs.
8. Submit a picture using that public URL before handing it over.

Render supplies a public onrender.com URL and HTTPS. Send the frontend team the actual URL, for example https://YOUR_SERVICE.onrender.com; the example is not a live deployment.

CORS controls which browser origins receive cross-origin permission; it is not authentication. The current API has no login/token requirement and is intended as a simple project service. Configure any later access policy on the server, not as a secret embedded in the frontend.

To release a new image version, build/tag/push v2 and update the service image in Render. Prebuilt images use manual deployment updates. Model selection should remain a validation-based decision; deploying a model does not constitute final test evaluation.

## 6. Hand over to frontend developers

Send [frontend-contract.md](frontend-contract.md), [frontend-client.ts](frontend-client.ts), and [openapi.json](../deployment/openapi.json), plus the real deployed base URL. Tell them which frontend origins are allowed. Their Vite environment can contain:

```text
VITE_TRASH_API_BASE_URL=https://YOUR_SERVICE.onrender.com
```

The frontend team can import the client helper and supply that URL. They own the UI; you own API availability, CORS configuration and the model.

Sources: [Render web services and port binding](https://render.com/docs/web-services), [Docker deployments](https://render.com/docs/docker), [FastAPI CORS](https://fastapi.tiangolo.com/tutorial/cors/).
