#MovieBot ai bot:
#1- take rae pap about a moive from user 
#2 - Extracts important strucured info
#3 generate a clean summary 
#4 Return it in qa Json Formate





from langchain_core.output_parsers import PydanticOutputParser
from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from typing import List,Optional


model = ChatGoogleGenerativeAI(model="gemini-3-flash-preview")

class Movie(BaseModel):
     title:str 
     release_year:Optional[str] =None
     director: Optional[str] = None
     genre: List[str] = []
     main_cast: List[str] = []
     language: Optional[str] = None
     country: Optional[str] = None
     rating: Optional[str] = None
     runtime: Optional[str] = None
     plot_overview: str
     budget: Optional[str] = None
     box_office_collection: Optional[str] = None 

parser = PydanticOutputParser(
    pydantic_object=Movie
)


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are MovieSage, an AI assistant specialized in analyzing movies.

Your task is to take raw, unstructured information about a movie and
transform it into structured JSON data.

Follow these rules:

1. Extract information only from the provided text.
2. Do not invent information.
3. If information is missing, use null or an empty list where appropriate.
4. Generate a clean and concise plot overview.
5. Return the result according to these formatting instructions:

{format_instructions}
"""
    ),
    (
        "human",
        """
Analyze the following raw movie information:

{paragraph}
"""
    )
])

para=input("Give me a para aqbout a movie :")
final_prompt = prompt.invoke({
    "paragraph":para,
    "format_instructions":parser.get_format_instructions()
}
   

)
res =model.invoke(final_prompt)
movie = parser.parse(res.text)
print(movie.model_dump_json(indent=2))
