from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


prompt_template=ChatPromptTemplate.from_template(
    "Expalin {topic} in simple terms"
 )


model=ChatGoogleGenerativeAI(model="gemini-3-flash-preview")
parser=StrOutputParser()
chain=prompt_template|model|parser
result=chain.invoke({"topic":"Langchain"})
print(result)

