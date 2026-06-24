import streamlit as st
from pdf import pdfchatbot

st.title("PDF ChatBot")

st.write("""
    1. Upload your PDF
    2. Ask questions about the PDF content
""")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask a question about your PDF")

if question:
    if uploaded_file is None:
        st.warning("Please upload a PDF file first.")
    else:
        # Show user message
        with st.chat_message("user"):
            st.write(question)
        st.session_state.messages.append({"role": "user", "content": question})

        # Get response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                chain = pdfchatbot(uploaded_file)
                response = chain.invoke(question)
                st.write(response)
        st.session_state.messages.append({"role": "assistant", "content": response})