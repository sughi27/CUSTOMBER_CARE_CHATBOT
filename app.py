
import streamlit as st
from src.hybrid_retrieval import retrieve


# Page Configuration
st.set_page_config(
    page_title="Customer Support Chatbot",
    page_icon="💬",
    layout="centered"
)


# Custom CSS
st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

.title {
    text-align: center;
    font-size: 32px;
    font-weight: bold;
    color: #2563eb;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)


# Header
st.markdown(
    '<div class="title">Customer Support Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">How can we help you today?</div>',
    unsafe_allow_html=True
)

st.divider()


# Welcome Message
st.info(
    "Welcome! Ask me anything related to your account, "
    "orders, payments, shipping, returns and refunds."
)


# Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display Previous Messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# User Input
query = st.chat_input("Type your question here...")


if query:

    # Display User Message
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.write(query)


    # Generate Chatbot Response
    with st.chat_message("assistant"):

        with st.spinner("Searching for an answer..."):

            results, chunks, similarity_scores = retrieve(query)

            if results:

                best_index, rrf_score = results[0]

                similarity = similarity_scores.get(
                    best_index, 0
                )

                threshold = 0.35

                if similarity >= threshold:

                    best_chunk = chunks[best_index]

                    if "Answer:" in best_chunk:
                        answer = best_chunk.split(
                            "Answer:", 1
                        )[1].strip()
                    else:
                        answer = (
                            "Sorry, I couldn't find a relevant answer."
                        )

                else:
                    answer = (
                        "Sorry, I couldn't find a relevant answer "
                        "in our customer support knowledge base."
                    )

            else:
                answer = (
                    "Sorry, I couldn't find a relevant answer."
                )

            st.write(answer)

    # Save Assistant Message
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
