from dotenv import load_dotenv
load_dotenv()
#way 1
# from langchain_google_genai import ChatGoogleGenerativeAI

# model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
# response = model.invoke("tell me about virat kholi") 
# # print(response.content[0]["text"])
# print(response.text)

#way2
 
# from langchain.chat_models import init_chat_model
# model = init_chat_model(model="openai/gpt-oss-120b",model_provider="groq")
# response = model.invoke("what are few good places in india to visit") 

# print(response.content)

#Using huggingface server 

# from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace 

# llm = HuggingFaceEndpoint(
#     repo_id="openai/gpt-oss-120b"
# )

# model = ChatHuggingFace(
#     llm=llm

# )
# response = model.invoke("what are few good places in india to visit") 
# print(response)

#using huggingface model locally 
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline

model = HuggingFacePipeline(
    pipeline=pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct"
    )
)

response = model.invoke("tell me about few places to visit in india ") 
print(response)