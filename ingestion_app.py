# ingestion_app.py
from flask import Flask, request, jsonify
import os
import pg8000.dbapi as dbapi
from google.cloud import secretmanager, storage
from vertexai.preview.language_models import EmbeddingModel
from uuid import uuid4

app = Flask(__name__)

# --- Configuration ---
PROJECT_ID = os.environ.get('GOOGLE_CLOUD_PROJECT')
LOCATION = os.environ.get('GOOGLE_CLOUD_LOCATION', 'us-central1')
DB_SECRET_NAME = os.environ.get("DB_SECRET_NAME") # e.g., chatbot-ingestion-db-credentials
STORAGE_BUCKET_NAME = os.environ.get("STORAGE_BUCKET_NAME", "chatbot-raw-documents")

# Initialize Vertex AI Embedding model
try:
    embedding_model = EmbeddingModel.from_pretrained("textembedding-gecko@001")
except Exception as e:
    print(f"Warning: Could not initialize Embedding model. Ensure Vertex AI is configured. Error: {e}")
    embedding_model = None

# Initialize Cloud Storage client
storage_client = storage.Client(project=PROJECT_ID)

# --- Database Connection (using Secret Manager for credentials) ---
def get_db_credentials():
    client = secretmanager.SecretManagerServiceClient()
    response = client.access_secret_version(name=f"projects/{PROJECT_ID}/secrets/{DB_SECRET_NAME}/versions/latest")
    return response.payload.data.decode("UTF-8")

def get_db_connection():
    # Adjust this parsing based on your exact secret format and Cloud SQL connection method
    db_credentials_str = get_db_credentials()
    parts = db_credentials_str.split('@')
    user_pass = parts[0].split(':')
    db_info = parts[1]

    user = user_pass[0]
    password = user_pass[1] if len(user_pass) > 1 else None

    if 'unix_socket=' in db_info:
        db_path, unix_socket_path = db_info.split('?unix_socket=')
        db_name = db_path.split('/')[-1]
        return dbapi.connect(user=user, password=password, database=db_name, unix_socket=unix_socket_path)
    else:
        host_port_db = db_info.split('/')
        host_port = host_port_db[0].split(':')
        host = host_port[0]
        port = int(host_port[1]) if len(host_port) > 1 else 5432
        db_name = host_port_db[1] if len(host_port_db) > 1 else 'postgres'
        return dbapi.connect(user=user, password=password, host=host, port=port, database=db_name)


# --- Ingestion Functions ---
def get_embedding(text: str) -> list[float]:
    if not embedding_model:
        raise ValueError("Embedding model not initialized.")
    embeddings = embedding_model.get_embeddings([text])
    return embeddings[0].values

def process_document(bucket_name: str, file_name: str):
    print(f"Processing document: gs://{bucket_name}/{file_name}")
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(file_name)

    # Download content (assuming text-based documents for simplicity)
    content = blob.download_as_text()

    # Generate embedding
    document_embedding = get_embedding(content)

    # Store in PostgreSQL (knowledge base)
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Assumes a 'documents' table with 'id', 'content', and 'embedding' columns
        cursor.execute(
            "INSERT INTO documents (id, content, embedding) VALUES (%s, %s, %s)",
            (str(uuid4()), content, '[' + ','.join(map(str, document_embedding)) + ']')
        )
        conn.commit()
        print(f"Document '{file_name}' ingested successfully.")
    except Exception as e:
        print(f"Error storing document in DB: {e}")
        raise
    finally:
        if conn:
            conn.close()

@app.route('/', methods=['POST'])
def handle_pubsub_message():
    envelope = request.get_json()
    if not envelope:
        return jsonify({'error': 'No Pub/Sub message received'}), 400

    # Pub/Sub messages for GCS events typically contain a 'message' field with 'data'
    # The 'data' field is base64 encoded and needs to be decoded
    # The decoded data contains information about the GCS event
    message_data = envelope.get('message', {}).get('data')
    if not message_data:
        return jsonify({'error': 'Invalid Pub/Sub message format (missing data)'}), 400

    import base64
    import json
    decoded_data = json.loads(base64.b64decode(message_data).decode('utf-8'))

    # Extract information from the GCS event
    file_name = decoded_data.get('name')
    bucket_name = decoded_data.get('bucket')

    if not file_name or not bucket_name:
        return jsonify({'error': 'Missing file name or bucket name in GCS event'}), 400

    try:
        process_document(bucket_name, file_name)
        return jsonify({'status': 'Document processed successfully'}), 200
    except ValueError as e:
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        return jsonify({"error": f"Failed to process document: {e}"}), 500

if __name__ == '__main__':
    # This service will primarily be invoked by Pub/Sub, running as a service.
    # For local testing, you might need to simulate a Pub/Sub message.
    app.run(debug=True, host='0.0.0.0', port=int(os.environ.get('PORT', 8080)))

