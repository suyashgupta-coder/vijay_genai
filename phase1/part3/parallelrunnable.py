from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel


short_prompt=ChatPromptTemplate.from_template(
    "Expalin {topic} in simple terms"
 )


detailed_prompt=ChatPromptTemplate.from_template(
    "Expalin {topic} in detil but is should be in simple terms"
 )


model=ChatGoogleGenerativeAI(model="gemini-3-flash-preview")
parser=StrOutputParser()
chain=RunnableParallel({
    "short":short_prompt|model|parser,
    "detail":detailed_prompt|model|parser

})
result=chain.invoke({"topic":"Langchain"})
print("Short Explanation",result['short'])
print("Detail Explanation",result['detail'])
