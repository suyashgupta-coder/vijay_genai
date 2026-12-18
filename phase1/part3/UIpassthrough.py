
import streamlit as st

from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# -----------------------------
# 1. LLM MODEL
# -----------------------------

model = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    temperature=0
)

parser = StrOutputParser()

# -----------------------------
# 2. CODE GENERATION PROMPT
# -----------------------------

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert code generator. Generate clean and correct code."),
    ("human", "Generate code for this topic: {topic}")
])

# -----------------------------
# 3. EXPLANATION PROMPT
# -----------------------------

explain_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Explain code in simple terms."),
    ("human", "Explain the following code step by step:\n{code}")
])

# -----------------------------
# 4. SEQUENTIAL CHAIN
# -----------------------------

seq = prompt | model | parser

# -----------------------------
# 5. PARALLEL CHAIN
# -----------------------------

seq2 = RunnableParallel({
    "code": RunnablePassthrough(),
    "explanation": explain_prompt | model | parser
})

# -----------------------------
# 6. FINAL CHAIN
# -----------------------------

chain = seq | seq2

# -----------------------------
# 7. STREAMLIT UI
# -----------------------------

st.set_page_config(
    page_title="AI Code Generator",
    page_icon="💻",
    layout="wide"
)

st.title("💻 AI Code Generator")
st.write("Generate programming code and understand it with AI.")

topic = st.text_input(
    "Enter your programming topic",
    placeholder="Example: Insertion Sort in C++"
)

if st.button("Generate Code 🚀"):

    if topic.strip():

        with st.spinner("Generating code and explanation..."):

            result = chain.invoke({
                "topic": topic
            })

        st.success("Code generated successfully!")

        # CODE OUTPUT
        st.subheader("💻 Generated Code")

        st.code(
            result["code"],
            language="cpp"
        )

        # EXPLANATION OUTPUT
        st.subheader("📖 Code Explanation")

        st.markdown(result["explanation"])

    else:
        st.warning("Please enter a programming topic.")
