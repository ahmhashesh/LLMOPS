import os
import time

from flask import Flask, jsonify
import mysql.connector
from mysql.connector import Error


app = Flask(__name__)


def get_db_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "db"),
        port=int(os.getenv("DB_PORT", "3306")),
        database=os.getenv("DB_NAME", "appdb"),
        user=os.getenv("DB_USER", "appuser"),
        password=os.getenv("DB_PASSWORD", "apppassword"),
    )


def wait_for_database(retries=30, delay=2):
    for attempt in range(retries):
        try:
            connection = get_db_connection()
            connection.close()
            return
        except Error:
            if attempt == retries - 1:
                raise
            time.sleep(delay)


@app.get("/api/health")
def health():
    try:
        connection = get_db_connection()
        connection.close()
        return jsonify(status="ok")
    except Error as error:
        return jsonify(status="error", message=str(error)), 503


@app.get("/api/users")
def users():
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute("SELECT id, name, email FROM users ORDER BY id")
        result = cursor.fetchall()
        cursor.close()
        connection.close()
        return jsonify(users=result)
    except Error as error:
        return jsonify(error=str(error)), 503


@app.get("/")
def index():
    return jsonify(
        service="three-tier-app",
        endpoints=["GET /", "GET /api/health", "GET /api/users"],
    )


if __name__ == "__main__":
    wait_for_database()
    app.run(host="0.0.0.0", port=5000)
