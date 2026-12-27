"""
DeepGuard — WSGI Entry Point
For production deployment (Railway, Render, Gunicorn)
"""

from app import create_app

app = create_app()
socketio = app._socketio

if __name__ == "__main__":
    socketio.run(app, host="0.0.0.0", port=5001)
