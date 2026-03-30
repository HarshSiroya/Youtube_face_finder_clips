# YouTube Face Finder

YouTube Face Finder is a highly efficient application that allows users to seamlessly scan through YouTube videos to find specific individuals simply by providing a reference photo. By leveraging the power of `yt-dlp` for video extraction and `insightface` paired with `onnxruntime` for facial detection logic, the application rapidly curates timestamps and screenshots showcasing the target!

## Features
- **Effortless Retrieval:** Simply provide a YouTube Link and a reference photo.
- **Background Processing:** Videos are processed in the background while you monitor progress in real-time.
- **Precise Timelines:** Calculates the total screen-time in seconds and isolates every interval where your subject was discovered.
- **Video Snipping:** Capable of producing a downloadable ZIP packed with snipped clips showcasing the matches.

## Prerequisites
Ensure you have Python 3.8+ installed on your relevant system. 

## Local Setup

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd youtube_finder
   ```

2. **Create a Python Virtual Environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```

3. **Install the Requirements:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables:**
   A `.env` config file is optionally loaded on runtime (ignored by version control to avoid inadvertently pushing secrets). If you wish to configure parameters, simply create a local `.env` and configure fields like `PORT` or `HOST` referencing the provided parameters during deployment.

## Running the Development Server
You can launch the web-app using the bundled script!

```bash
bash run.sh
```
Or directly via `uvicorn`:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## Accessing the Tool
Once the server spins up, visit `http://localhost:8000` via your standard browser. 
Upload a photo of the individual you're targeting, enter the target YouTube video url and click "Start Processing"!
# Youtube_face_finder_clips
