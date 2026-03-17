import os
import glob
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from rag import RAGSystem

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'

# Configurable upload limit via env var (default 50MB)
_max_mb = int(os.environ.get('MAX_UPLOAD_MB', 50))
app.config['MAX_CONTENT_LENGTH'] = _max_mb * 1024 * 1024

ALLOWED_EXTENSIONS = {'pdf'}

rag = RAGSystem()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/status')
def status():
    return jsonify({
        'model_loaded': rag.is_model_loaded(),
        'has_documents': rag.has_documents()
    })

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Only PDF files allowed'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        chunk_count = rag.ingest_document(filepath, filename)
        return jsonify({
            'success': True,
            'message': f'Ingested {filename} into {chunk_count} chunks'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    question = data.get('question', '').strip()
    
    if not question:
        return jsonify({'error': 'No question provided'}), 400
    
    if not rag.has_documents():
        return jsonify({'error': 'No documents loaded. Please upload a PDF first.'}), 400

    try:
        answer, sources = rag.query(question)
        return jsonify({'answer': answer, 'sources': sources})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/clear', methods=['POST'])
def clear():
    rag.clear()
    # Also remove uploaded PDFs from disk so state is consistent
    for f in glob.glob(os.path.join(app.config['UPLOAD_FOLDER'], '*.pdf')):
        os.remove(f)
    return jsonify({'success': True, 'message': 'Vector store and uploads cleared'})

if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    # Re-ingest any PDFs left in uploads/ from a previous session
    for filepath in glob.glob(os.path.join(app.config['UPLOAD_FOLDER'], '*.pdf')):
        filename = os.path.basename(filepath)
        try:
            rag.ingest_document(filepath, filename)
            print(f'[startup] Re-ingested {filename}')
        except Exception as e:
            print(f'[startup] Failed to re-ingest {filename}: {e}')
    debug = os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'
    app.run(debug=debug, host='0.0.0.0', port=5000)
