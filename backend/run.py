import uvicorn
import os

if __name__ == "__main__":
    # Ensure database table and cache are built on startup
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
