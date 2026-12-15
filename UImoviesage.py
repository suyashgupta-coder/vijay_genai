
import streamlit as st
import json

from dotenv import load_dotenv
from typing import List, Optional

from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

# Load environment variables
load_dotenv()


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="MovieSage AI",
    page_icon="🎬",
    layout="wide"
)


# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #10131c;
    color: white;
}

.main-title {
    font-size: 42px;
    font-weight: bold;
    color: #ffcc70;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #b0b5c3;
    font-size: 17px;
}

.movie-card {
    background-color: #1c2230;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #343b4c;
    margin-bottom: 15px;
}

.movie-title {
    font-size: 28px;
    font-weight: bold;
    color: #ffcc70;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# PYDANTIC MODEL
# --------------------------------

class Movie(BaseModel):

    title: str

    release_year: Optional[str] = None

    director: Optional[str] = None

    genre: List[str] = Field(default_factory=list)

    main_cast: List[str] = Field(default_factory=list)

    language: Optional[str] = None

    country: Optional[str] = None

    rating: Optional[str] = None

    runtime: Optional[str] = None

    plot_overview: str

    budget: Optional[str] = None

    box_office_collection: Optional[str] = None


# --------------------------------
# LLM CONFIGURATION
# --------------------------------

@st.cache_resource
def load_model():

    return ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview",
        temperature=0
    )


model = load_model()


# --------------------------------
# OUTPUT PARSER
# --------------------------------

parser = PydanticOutputParser(
    pydantic_object=Movie
)


# --------------------------------
# PROMPT TEMPLATE
# --------------------------------

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are MovieSage, an AI assistant specialized
        in analyzing movie information.

        Your task is to extract structured information
        from raw movie descriptions.

        Rules:

        1. Extract information only from the provided text.
        2. Never invent information.
        3. Missing optional information should be null.
        4. Missing lists should be empty lists.
        5. Generate a clean and concise plot overview.
        6. Return valid structured output.

        {format_instructions}
        """
    ),

    (
        "human",
        """
        Analyze the following movie information:

        {paragraph}
        """
    )

])


# --------------------------------
# APPLICATION UI
# --------------------------------

st.markdown(
    '<div class="main-title">🎬 MovieSage AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Transform raw movie information into structured insights using Gemini AI</div>',
    unsafe_allow_html=True
)

st.write("")

st.markdown("### 📝 Enter Movie Information")

paragraph = st.text_area(
    "Paste your raw movie paragraph below:",
    height=220,
    placeholder="""
    Example:

    Inception is a 2010 science fiction movie directed
    by Christopher Nolan. It stars Leonardo DiCaprio,
    Joseph Gordon-Levitt and Elliot Page.

    The story follows Dom Cobb, a skilled thief who
    steals secrets through dreams...
    """
)

# --------------------------------
# GENERATE BUTTON
# --------------------------------

if st.button("🚀 Analyze Movie", use_container_width=True):

    if not paragraph.strip():

        st.warning("Please enter some movie information first.")

    else:

        try:

            with st.spinner("Analyzing movie information with Gemini AI..."):

                final_prompt = prompt.invoke({

                    "paragraph": paragraph,

                    "format_instructions":
                    parser.get_format_instructions()

                })

                response = model.invoke(final_prompt)

                movie = parser.parse(response.text)

                movie_data = movie.model_dump()

                st.session_state["movie"] = movie_data

            st.success("Movie analysis completed successfully!")

        except Exception as e:

            st.error(f"Something went wrong: {str(e)}")


# --------------------------------
# DISPLAY RESULTS
# --------------------------------

if "movie" in st.session_state:

    movie = st.session_state["movie"]

    st.divider()

    st.markdown("## 🎥 Movie Analysis")

    st.markdown(
        f'<div class="movie-card">'
        f'<div class="movie-title">{movie["title"]}</div>'
        f'<p>📅 Release Year: {movie["release_year"] or "Not available"}</p>'
        f'<p>🎬 Director: {movie["director"] or "Not available"}</p>'
        f'<p>⭐ Rating: {movie["rating"] or "Not available"}</p>'
        f'</div>',
        unsafe_allow_html=True
    )

    # Movie information in columns

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("### 🌍 Basic Details")

        st.write("**Language:**", movie["language"] or "N/A")

        st.write("**Country:**", movie["country"] or "N/A")

        st.write("**Runtime:**", movie["runtime"] or "N/A")

    with col2:

        st.markdown("### 🎭 Genre")

        for genre in movie["genre"]:

            st.write(f"• {genre}")

        if not movie["genre"]:
            st.write("N/A")

    with col3:

        st.markdown("### 👥 Main Cast")

        for actor in movie["main_cast"]:

            st.write(f"• {actor}")

        if not movie["main_cast"]:
            st.write("N/A")

    st.divider()

    # Plot summary

    st.markdown("### 📖 Plot Overview")

    st.info(movie["plot_overview"])

    # Financial information

    st.markdown("### 💰 Financial Information")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Budget",
            movie["budget"] or "N/A"
        )

    with col2:

        st.metric(
            "Box Office Collection",
            movie["box_office_collection"] or "N/A"
        )

    st.divider()

    # JSON output

    st.markdown("### 📦 Structured JSON Output")

    json_output = json.dumps(
        movie,
        indent=4,
        ensure_ascii=False
    )

    st.code(json_output, language="json")

    # Download button

    st.download_button(
        label="⬇️ Download Movie JSON",
        data=json_output,
        file_name="movie_analysis.json",
        mime="application/json",
        use_container_width=True
    )
