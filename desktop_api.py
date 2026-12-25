import os
import uvicorn

from backend import app


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=int(os.environ.get("SPAMSHIELD_API_PORT", "8000")),
        log_level="error",
        access_log=False,
    )
