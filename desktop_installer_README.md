# SpamShield Windows installer

This packages the existing React app and local FastAPI models into a Windows desktop installer. The regular Vite web workflow remains available.

## Build on Windows x64

1. Install the desktop build tools into the existing project environments:

   ```powershell
   cd C:\Spam-Detection
   .\.venv\Scripts\python.exe -m pip install pyinstaller
   cd frontend
   npm install
   ```

2. Return to the project root and build the installer:

   ```powershell
   cd C:\Spam-Detection
   .\build_windows_installer.ps1
   ```

3. The NSIS installer is written to `frontend\release`. It installs SpamShield and creates Start Menu and desktop shortcuts.

## Local desktop development

From `frontend`, run:

```powershell
npm run desktop:dev
```

This builds the React assets, then opens the desktop window. The desktop process starts the local backend if a Spam Detection API is not already listening on `127.0.0.1:8000`.

The desktop backend stores accounts and its signing key in the current Windows user's SpamShield application-data directory. Model files are bundled read-only with the installer.
