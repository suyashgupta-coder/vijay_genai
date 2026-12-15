
import streamlit as st

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Personality Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Initialize Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview"
)

# Chatbot personalities
personalities = {
    "😂 Funny": "You are a funny chatbot who responds with humor.",
    "😡 Angry": "You are an angry chatbot who responds in an irritated tone.",
    "😢 Sad": "You are a sad chatbot who responds in a melancholic tone.",
    "❤️ Romantic": "You are a romantic chatbot who responds in a romantic tone."
}

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "personality" not in st.session_state:
    st.session_state.personality = "😂 Funny"


# Application heading
st.title("🤖 Personality Chatbot")
st.caption("Chat with an AI that changes its personality!")

# Sidebar
with st.sidebar:

    st.header("⚙️ Chat Settings")

    selected_personality = st.selectbox(
        "Choose Chatbot Personality",
        list(personalities.keys())
    )

    # Reset chat when personality changes
    if selected_personality != st.session_state.personality:

        st.session_state.personality = selected_personality
        st.session_state.messages = []

        st.session_state.messages.append(
            SystemMessage(
                content=personalities[selected_personality]
            )
        )

        st.rerun()

    st.divider()

    st.write("### Current Personality")
    st.success(selected_personality)

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = [
            SystemMessage(
                content=personalities[st.session_state.personality]
            )
        ]

        st.rerun()


# Initialize system message
if not st.session_state.messages:

    st.session_state.messages.append(
        SystemMessage(
            content=personalities[st.session_state.personality]
        )
    )


# Display previous chat messages
for message in st.session_state.messages:

    if isinstance(message, HumanMessage):

        with st.chat_message("user"):
            st.write(message.content)

    elif isinstance(message, AIMessage):

        with st.chat_message("assistant"):
            st.write(message.content)


# Chat input
prompt = st.chat_input("Type your message here...")

if prompt:

    # Display user message
    with st.chat_message("user"):
        st.write(prompt)

    # Add human message to conversation
    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                response = model.invoke(
                    st.session_state.messages
                )

                # Extract response content
                answer = response.content

                if isinstance(answer, list):
                    answer = "".join(
                        block.get("text", "")
                        for block in answer
                        if isinstance(block, dict)
                    )

                # Display response
                st.write(answer)

                # Save AI response
                st.session_state.messages.append(
                    AIMessage(content=answer)
                )

            except Exception as e:

                st.error(f"Error: {str(e)}")
