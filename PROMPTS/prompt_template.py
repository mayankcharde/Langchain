from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv


load_dotenv()
model = ChatOpenAI()

# detailed way
template = PromptTemplate(
    template="helllo i am mayank",
    input_variables=['name']
)

prompt = template.invoke({'name':'mayanksss'})

result = model.invoke()

print(result.content)