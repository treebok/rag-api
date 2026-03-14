from flask import Flask, request, jsonify
from flask_cors import CORS
from google import genai
from google.genai import types
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI
import os
from dotenv import load_dotenv
import json
from google.cloud import firestore
from google.oauth2 import service_account
from datetime import datetime



load_dotenv()
openai_key = os.getenv('OPENAI_API_KEY')
google_key = os.getenv('GOOGLE_API_KEY')
pinecone_key = os.getenv('PINECONE_API_KEY')

if not openai_key or not google_key or not pinecone_key:
    raise ValueError("One or more environment variables are not set.")

client = genai.Client(api_key=google_key)
clientOAI = OpenAI(api_key=openai_key)

app = Flask(__name__)
CORS(app)

pinecone = Pinecone(
    api_key=pinecone_key,
    environment="us-east-1"
)

# Access the index through the Pinecone instance
index = pinecone.Index(name="rejuvenation")

# get all friends
@app.route("/", methods=["GET"])
def home():
    result = [{"name": "juan pablo", "role": "web developer", "description": "super good"},
              {"name": "maria del pilar", "role": "dibujante arquitectonica", "description": "super good"}]
    return jsonify(result)

# say hello
@app.route("/hello", methods=["POST"])
def say_hello():
    try:
        data = request.json
        name = data.get("name")

        return jsonify({"hello": "hello " + name}), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# create a completion
@app.route("/completion", methods=["POST"])
def create_completion():
    try:
        data = request.json
        question = data.get("question")
        Duda = question
        module = data.get("module")

        # Assign requested_namespace based on the value of module
        if module.upper() == "REJUVENATION_THERAPIES":
            requested_namespace = "ns_stem_cells"
        elif module.upper() == "STEM_CELLS":
            requested_namespace = "ns_stem_cells"
        else:
            return jsonify({"error": "Invalid module value"}), 400

        # Generate embeddings for the question
        resu = clientOAI.embeddings.create(
            input=question,
            model="text-embedding-ada-002"
        )
        question_embedded = resu.data[0].embedding

        # Query Pinecone for the top 10 results
        pinecone_results = index.query(
            vector=question_embedded,
            top_k=10,
            include_metadata=True,
            namespace=requested_namespace,
        )
        
        # Extract relevant information from Pinecone results
        top_results = [result['metadata']['text'] for result in pinecone_results['matches']]

        # Append the top results to the question
        question += "\n\nBasate en este conocimiento para dar tu respuesta: " + "\n".join(top_results)

        system_prompt = """
        "inquietud": Se te indicará un texto con una inquietud de un usuario 

        "Contexto": Tambien se te indicarán 10 textos que son el contexto en que debes basarte para dar tu respuesta.

        Tu respuesta debe consistir en un único objeto JSON con el siguiente campo:  "answer" que es de tipo Text.

        Dicha respuesta debe estar en el mismo idioma en que este la inquietud del usuario.

        Campo "answer": Retorna en una etiqueta <div> HTML formateada de forma moderna, una respuesta completa, y detallada a la inquietud, integrando toda la información pertinente. Utiliza un tono amigable y claro. Si no se te indica un contexto con suficiente información para responder la inquietud, indica en el campo "answer" que no se te dio la información suficiente para responder la inquietud pero que vas a responder con informacion que tu sabes, y dales una respuesta que tu sepas. 

        """

        # Generate a response using the LLM
        response = client.models.generate_content(
            model="gemini-2.5-flash", 
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json"
            )
        )


        # Extract the "text" field from the response
        try:
            response_data = json.loads(response.model_dump_json())
            response_text = response_data["candidates"][0]["content"]["parts"][0]["text"]

        except (KeyError, IndexError) as e:
            return jsonify({"error": "Failed to extract the 'text' field from the response", "details": str(e)}), 500

        # Return only the extracted "text" field
        return response_text, 201

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run()