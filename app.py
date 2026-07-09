import streamlit as st
import os
from rag_backend import process_pdf, get_rag_response

st.set_page_config(page_title="Doc Intelligence Chatbot", layout="wide")
st.title("📄 Document Intelligence RAG Chatbot")

# Keep memory of the chat history and document index across web page refreshes
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# --- SIDEBAR: Uploading Files ---
with st.sidebar:
    st.header("Upload Documents")
    uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])
    
    if uploaded_file is not None:
        # Save a temporary copy of the file on your computer
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        with st.spinner("Processing and indexing document..."):
            st.session_state.vector_store = process_pdf(temp_path)
        st.success("Document Indexed Successfully!")
        
        # Delete the temporary file
        os.remove(temp_path)

# --- MAIN PAGE: The Chat Interface ---
# Print out all past chat messages on the screen
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Watch for the user typing a question
if user_query := st.chat_input("Ask a question about your document:"):
    # Show user's question immediately
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    # Error checking: Did they upload a file first?
    if st.session_state.vector_store is None:
        with st.chat_message("assistant"):
            st.warning("Please upload a document in the sidebar first!")
    else:
        # Think and generate answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = get_rag_response(user_query, st.session_state.vector_store)
                st.markdown(answer)
                
                # Dropdown menu to show exactly where the answer came from
                with st.expander("📚 View Source References"):
                    for i, doc in enumerate(sources):
                        st.markdown(f"**Source {i+1} (Page {doc.metadata.get('page', 0)+1}):**")
                        st.caption(doc.page_content)
                        st.markdown("---")
                        
        st.session_state.messages.append({"role": "assistant", "content": answer})