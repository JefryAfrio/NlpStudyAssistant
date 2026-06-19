import os
import gradio as gr
from dotenv import load_dotenv
from langsmith import Client, traceable

from src.vector_store import initialize_vector_store, retrieve
from src.graph import build_graph


# ──────────────────────────────────────────────
# Load environment variables
# ──────────────────────────────────────────────
load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise EnvironmentError("GROQ_API_KEY belum diset di file .env")

langsmith_client = None

if os.getenv("LANGCHAIN_API_KEY"):
    langsmith_client = Client()
    print("LangSmith Client berhasil diinisialisasi.")
    print(f"   Project: {os.getenv('LANGCHAIN_PROJECT', 'default')}")
else:
    print("LANGCHAIN_API_KEY tidak ditemukan.")

print("=" * 55)
print("  NLP Study Assistant")
print("=" * 55)


# ──────────────────────────────────────────────
# Vector Store & Graph
# ──────────────────────────────────────────────
print("\n[App] Menginisialisasi vector store...")

embedding_model, faiss_index, chunks = initialize_vector_store()


def retriever_fn(query: str) -> list[str]:
    return retrieve(
        query,
        embedding_model,
        faiss_index,
        chunks,
        top_k=3
    )


print("\n[App] Membangun LangGraph workflow...")

graph = build_graph(retriever_fn)

print("\nSistem siap digunakan!\n")


# ──────────────────────────────────────────────
# Chat Function
# ──────────────────────────────────────────────
@traceable(name="Chat")
def chat(message: str, history: list):

    if not message.strip():
        return "Silakan ketik pertanyaan Anda"

    formatted_history = []

    for msg in history:
        formatted_history.append({
            "role": msg["role"],
            "content": msg["content"]
        })

    initial_state = {
        "question": message,
        "route": "",
        "context": [],
        "answer": "",
        "history": formatted_history,
    }

    result = graph.invoke(initial_state)

    return result["answer"]


# ──────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────
custom_css = """

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root{
    --bg-primary:#0f1117;
    --bg-secondary:#161b27;
    --bg-card:#1e2535;
    --bg-input:#1a2030;

    --accent:#4f8ef7;
    --accent-dark:#2d5fc4;

    --text-primary:#e8edf5;
    --text-secondary:#8b95a8;
    --border:#2a3347;

    --radius:14px;
}

*{
    box-sizing:border-box;
}

html,
body{
    margin:0;
    padding:0;
    width:100%;
    overflow-x:hidden;
    background:var(--bg-primary);
    font-family:'Inter',sans-serif;
}

body,
.gradio-container{
    background:var(--bg-primary)!important;
    color:var(--text-primary)!important;
    font-family:'Inter',sans-serif!important;
}

.gradio-container{
    width:100vw!important;
    max-width:100vw!important;
    min-height:100vh!important;

    margin:0!important;
    padding:20px 30px!important;
}

footer{
    display:none!important;
}

/* HEADER */
.nlp-header{
    text-align:center;
    margin-bottom:30px;
}

.nlp-badge{
    display:inline-block;
    padding:6px 14px;

    border-radius:999px;

    background:rgba(79,142,247,0.1);

    border:1px solid #345ea8;

    color:#79a8ff;

    font-size:12px;
    font-weight:600;

    margin-bottom:16px;
}

.nlp-title{
    font-size:52px;
    font-weight:700;

    margin:0;
}

.nlp-title span{
    color:var(--accent);
}

.nlp-subtitle{
    color:var(--text-secondary);

    margin-top:10px;
}

/* STACK BADGES */
.stack-badges{
    display:flex;
    justify-content:center;
    flex-wrap:wrap;
    gap:10px;

    margin-top:20px;
}

.stack-badge{
    background:var(--bg-card);

    border:1px solid var(--border);

    padding:8px 14px;

    border-radius:10px;

    color:var(--text-secondary);

    font-size:13px;
}

/* CHATBOT */
#nlp-chatbot{
    width:100%!important;

    border:none!important;

    border-radius:18px!important;

    background:var(--bg-secondary)!important;

    padding:10px!important;
}

/* INPUT CONTAINER */
#nlp-input-container{
    margin-top:18px!important;

    gap:12px!important;

    align-items:center!important;
}

/* TEXTBOX */
#nlp-textbox textarea{
    background:var(--bg-input)!important;

    border:1px solid var(--border)!important;

    color:var(--text-primary)!important;

    border-radius:14px!important;

    min-height:55px!important;

    max-height:120px!important;

    padding:14px 18px!important;

    font-size:15px!important;
}

#nlp-textbox textarea:focus{
    border-color:var(--accent)!important;

    box-shadow:0 0 0 3px rgba(79,142,247,0.15)!important;
}

/* BUTTON */
#nlp-send-btn{
    min-width:65px!important;

    height:55px!important;

    border:none!important;

    border-radius:14px!important;

    background:linear-gradient(
        135deg,
        var(--accent),
        var(--accent-dark)
    )!important;

    color:white!important;

    font-size:20px!important;

    font-weight:bold!important;

    cursor:pointer!important;
}

/* EXAMPLES */
.gr-samples-table{
    margin-top:20px!important;
}

.gr-samples-table button{
    background:var(--bg-card)!important;

    border:1px solid var(--border)!important;

    border-radius:12px!important;

    color:var(--text-primary)!important;

    padding:10px 14px!important;

    transition:0.2s!important;
}

.gr-samples-table button:hover{
    border-color:var(--accent)!important;
}

/* FOOTER */
.nlp-footer{
    margin-top:30px;

    display:flex;
    justify-content:center;
    gap:14px;

    flex-wrap:wrap;

    color:var(--text-secondary);

    font-size:13px;
}

"""


# ──────────────────────────────────────────────
# Gradio UI
# ──────────────────────────────────────────────
with gr.Blocks(
    title="NLP Study Assistant",
    theme=gr.themes.Base(),
    css=custom_css,
) as demo:

    # HEADER
    gr.HTML("""
    <div class="nlp-header">

        <div class="nlp-badge">
            ● AI POWERED LEARNING
        </div>

        <h1 class="nlp-title">
            NLP Study <span>Assistant</span>
        </h1>

        <p class="nlp-subtitle">
            Asisten belajar cerdas untuk mata kuliah NLP
        </p>

        <div class="stack-badges">
            <div class="stack-badge">LangChain</div>
            <div class="stack-badge">LangGraph</div>
            <div class="stack-badge">LangSmith</div>
            <div class="stack-badge">FAISS</div>
            <div class="stack-badge">Groq · Llama 3.1</div>
        </div>

    </div>
    """)

    # CHATBOT
    gr.HTML("""
<div class="welcome-card">

    <div class="welcome-icon">
        
    </div>

    <h2>
        Selamat Datang di NLP Study Assistant
    </h2>

    <p>
        Asisten AI untuk membantu memahami konsep-konsep
        Natural Language Processing secara interaktif.
        Anda dapat bertanya tentang teori, algoritma,
        transformer, BERT, GPT, RAG, embedding,
        hingga implementasi menggunakan LangChain dan LangGraph.
    </p>

    <div class="welcome-topics">
        <span>Transformer</span>
        <span>BERT</span>
        <span>GPT</span>
        <span>RAG</span>
        <span>Embedding</span>
        <span>FAISS</span>
        <span>LangGraph</span>
        <span>LangChain</span>
    </div>

</div>
""")
    
    chatbot = gr.Chatbot(
    elem_id="nlp-chatbot",
    height=620,
    type="messages",
    show_label=False,
)

    # INPUT
    with gr.Row(elem_id="nlp-input-container"):

        textbox = gr.Textbox(
            elem_id="nlp-textbox",
            placeholder="Ketik pertanyaan NLP Anda di sini...",
            lines=1,
            scale=20,
            container=False,
        )

        send_btn = gr.Button(
            "➤",
            elem_id="nlp-send-btn",
            scale=1,
        )

    # EXAMPLES
    gr.Examples(
        examples=[
            ["Apa itu Natural Language Processing?"],
            ["Jelaskan konsep TF-IDF dengan contoh"],
            ["Apa perbedaan BERT dan GPT?"],
            ["Bagaimana cara kerja RAG?"],
            ["Apa itu LangGraph dan apa kegunaannya?"],
            ["Jelaskan arsitektur Transformer secara sederhana"],
        ],
        inputs=textbox,
    )

    # RESPONSE FUNCTION
    def respond(message, history):

        if history is None:
            history = []

        bot_message = chat(message, history)

        history.append({
            "role": "user",
            "content": message
        })

        history.append({
            "role": "assistant",
            "content": bot_message
        })

        return "", history

    # ENTER KEY
    textbox.submit(
        fn=respond,
        inputs=[textbox, chatbot],
        outputs=[textbox, chatbot]
    )

    # BUTTON CLICK
    send_btn.click(
        fn=respond,
        inputs=[textbox, chatbot],
        outputs=[textbox, chatbot]
    )

    # FOOTER
    gr.HTML("""
    <div class="nlp-footer">
        <span>🔍 FAISS Retrieval</span>
        <span>🧠 Llama 3.1</span>
        <span>🔗 LangGraph Workflow</span>
        <span>📊 LangSmith Tracing</span>
    </div>
    """)


# ──────────────────────────────────────────────
# RUN APP
# ──────────────────────────────────────────────
if __name__ == "__main__":

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
    )