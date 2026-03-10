from pinecone import Pinecone
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
openai_key = os.getenv('OPENAI_API_KEY')
pinecone_key = os.getenv('PINECONE_API_KEY')

clientOAI = OpenAI(api_key=openai_key)
pinecone = Pinecone(api_key=pinecone_key, environment="us-east-1")
index = pinecone.Index(name="rejuvenation")

question = "what types of stem cells exist?"
resu = clientOAI.embeddings.create(
    input=question,
    model="text-embedding-3-small",
    dimensions=1536
)
question_embedded = resu.data[0].embedding

pinecone_results = index.query(
    vector=question_embedded,
    top_k=10,
    include_metadata=True,
    namespace="ns_stem_cells",
)
print("Results:", pinecone_results)
