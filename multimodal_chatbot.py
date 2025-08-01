from flask import Flask, request, jsonify
from transformers import pipeline, BlipProcessor, BlipForConditionalGeneration
import torch
from PIL import Image
import io

app = Flask(__name__)

# Load text-based question-answering model
qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

# Load image captioning model (BLIP for image-to-text) with safetensors
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base",
    torch_dtype=torch.float32,
    use_safetensors=True
)

def process_text_query(question, context):
    """Process a text-based scientific question."""
    result = qa_pipeline(question=question, context=context)
    return result['answer']

def process_image_query(image):
    """Generate a caption for an uploaded image."""
    inputs = processor(images=image, return_tensors="pt")
    out = model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption

@app.route('/api/chat', methods=['POST'])
def chat():
    """API endpoint to handle text or image queries."""
    try:
        if 'image' in request.files:
            # Handle image input
            image_file = request.files['image']
            image = Image.open(io.BytesIO(image_file.read())).convert("RGB")
            response = process_image_query(image)
            return jsonify({"response": response, "type": "image_caption"})
        else:
            # Handle text input
            data = request.get_json()
            question = data.get('question', '')
            context = data.get('context', 'The universe is vast and contains many galaxies. Black holes are regions with strong gravitational effects.')
            if not question:
                return jsonify({"error": "No question provided"}), 400
            response = process_text_query(question, context)
            return jsonify({"response": response, "type": "text_answer"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/')
def index():
    """Serve a basic HTML interface."""
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Multimodal AI Chatbot</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            .container { max-width: 600px; margin: auto; }
            textarea, input[type="file"] { width: 100%; margin: 10px 0; }
            button { padding: 10px; }
            #response { margin-top: 20px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Multimodal AI Chatbot</h1>
            <h3>Ask a Scientific Question</h3>
            <textarea id="question" placeholder="Enter your question" rows="4"></textarea>
            <textarea id="context" placeholder="Enter context (optional)" rows="4"></textarea>
            <button onclick="sendTextQuery()">Submit Text</button>
            <h3>Upload an Image</h3>
            <input type="file" id="image" accept="image/*">
            <button onclick="sendImageQuery()">Submit Image</button>
            <div id="response"></div>
        </div>
        <script>
            async function sendTextQuery() {
                const question = document.getElementById('question').value;
                const context = document.getElementById('context').value;
                const responseDiv = document.getElementById('response');
                try {
                    const res = await fetch('/api/chat', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ question, context })
                    });
                    const data = await res.json();
                    if (data.error) {
                        responseDiv.innerHTML = `<p style="color: red;">Error: ${data.error}</p>`;
                    } else {
                        responseDiv.innerHTML = `<p><strong>Answer:</strong> ${data.response}</p>`;
                    }
                } catch (e) {
                    responseDiv.innerHTML = `<p style="color: red;">Error: ${e.message}</p>`;
                }
            }

            async function sendImageQuery() {
                const imageInput = document.getElementById('image');
                const responseDiv = document.getElementById('response');
                if (!imageInput.files[0]) {
                    responseDiv.innerHTML = `<p style="color: red;">Please select an image.</p>`;
                    return;
                }
                const formData = new FormData();
                formData.append('image', imageInput.files[0]);
                try {
                    const res = await fetch('/api/chat', {
                        method: 'POST',
                        body: formData
                    });
                    const data = await res.json();
                    if (data.error) {
                        responseDiv.innerHTML = `<p style="color: red;">Error: ${data.error}</p>`;
                    } else {
                        responseDiv.innerHTML = `<p><strong>Image Caption:</strong> ${data.response}</p>`;
                    }
                } catch (e) {
                    responseDiv.innerHTML = `<p style="color: red;">Error: ${e.message}</p>`;
                }
            }
        </script>
    </body>
    </html>
    '''

if __name__ == '__main__':
    app.run(debug=True)