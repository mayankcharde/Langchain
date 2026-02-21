from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

# here we are giving our embedding model
embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=300)

# chunks of docs 
documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]
# query or question
query = 'tell me about bumrah'

# here we are creating embeddings of our whole docs and query
doc_embedding= embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

# applying cosine similarity for finding the similar answer from the docs based on the query
scores = cosine_similarity([query_embedding], doc_embedding)[0]

# finding index of docs(answers) and its scores 
index, score = sorted(list(enumerate(scores)), key=lambda x:x[1])[-1]

# printing the socores 
print(query)
print(documents[index])
print("similarity score is:", score)
