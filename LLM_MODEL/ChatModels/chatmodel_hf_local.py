from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

import os 

# here we are getting and downloading the model in our local system and giving its path
os.environ['HF_HOME']

llm = HuggingFaceEndpoint.from_model_id(
    model_id = 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    pipeline_kwargs = dict(
        temperature = 0.5,
        max_new_tokens =100
    )
)

model  = ChatHuggingFace(llm=llm)

result = model.invoke("capital of india?")

print(result.content)