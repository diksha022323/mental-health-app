"""
Production server using Waitress.
Run this file to start the app on port 5000 without needing a terminal.
"""
from waitress import serve
from app import app

if __name__ == '__main__':
    print("Starting Mental Health App on http://127.0.0.1:5000 ...")
    serve(app, host='0.0.0.0', port=5000, threads=4)
