from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()
# max_completion_tokens is used to limit the number of tokens in the response, which can help control costs and ensure that the response is concise. The temperature parameter controls the randomness of the output, with higher values (like 1.5) producing more creative and varied responses, while lower values (like 0.2) produce more focused and deterministic responses.
model= ChatOpenAI(model='gpt-4', temperature=1.5, max_completion_tokens=10);

result = model.invoke("what is capital of india?")

print(result.content)