import os
from typing import TypedDict, Literal
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langsmith import traceable          

load_dotenv()

# ──────────────────────────────────────────────
# State: data yang mengalir antar node
# ──────────────────────────────────────────────
class AssistantState(TypedDict):
    question:      str            
    route:         str            
    context:       list[str]      
    answer:        str            
    history:       list[dict]     


# ──────────────────────────────────────────────
# LLM — Groq 
# ──────────────────────────────────────────────
def get_llm() -> ChatGroq:
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3,
        api_key=os.getenv("GROQ_API_KEY"),
    )


# ──────────────────────────────────────────────
# NODE 1: Router
# Menentukan apakah pertanyaan perlu RAG atau jawaban langsung
# ──────────────────────────────────────────────
@traceable(name="Router Node — Klasifikasi Pertanyaan")
def router_node(state: AssistantState) -> AssistantState:
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", """Kamu adalah router cerdas untuk sistem belajar NLP.
Tugasmu hanya menentukan apakah pertanyaan pengguna membutuhkan pencarian dokumen atau tidak.

Jawab HANYA dengan satu kata:
- "rag"    → jika pertanyaan tentang konsep NLP, definisi, teknik, atau materi kuliah
- "direct" → jika pertanyaan umum, sapaan, atau tidak berkaitan dengan materi NLP

Jangan tambahkan penjelasan apapun. Hanya satu kata."""),
        ("human", "{question}")
    ])

    chain    = prompt | llm
    response = chain.invoke({"question": state["question"]})
    route    = response.content.strip().lower()

   
    if route not in ("rag", "direct"):
        route = "rag"

    print(f"[Router] Pertanyaan: '{state['question']}' → Route: {route}")
    return {**state, "route": route}


# ──────────────────────────────────────────────
# NODE 2: RAG Retrieval
# Mengambil dokumen relevan dari FAISS
# ──────────────────────────────────────────────
@traceable(name="RAG Node — Retrieval FAISS")
def rag_node(state: AssistantState, retriever_fn) -> AssistantState:
    """
    Node kedua dalam graph (hanya dijalankan jika route = 'rag').
    Menggunakan FAISS untuk mencari chunk yang relevan dengan pertanyaan.
    """
    question = state["question"]
    context  = retriever_fn(question)

    print(f"[RAG] Ditemukan {len(context)} chunk relevan.")
    return {**state, "context": context}


# ──────────────────────────────────────────────
# NODE 3: Answer Generator
# Menghasilkan jawaban final menggunakan LangChain
# ──────────────────────────────────────────────
@traceable(name="Answer Node — Generate Jawaban")
def answer_node(state: AssistantState) -> AssistantState:
    """
    Node terakhir dalam graph.
    Menghasilkan jawaban menggunakan LangChain PromptTemplate + LLM.
    Mempertimbangkan konteks RAG (jika ada) dan riwayat percakapan.
    """
    llm      = get_llm()
    question = state["question"]
    context  = state.get("context", [])
    history  = state.get("history", [])

    
    history_str = ""
    if history:
        for msg in history[-6:]:  
            role   = "Pengguna" if msg["role"] == "user" else "Asisten"
            history_str += f"{role}: {msg['content']}\n"

    if context:
        # Mode RAG: jawab berdasarkan dokumen
        context_str = "\n\n---\n\n".join(context)
        prompt = ChatPromptTemplate.from_messages([
            ("system", """Kamu adalah asisten belajar NLP yang cerdas dan ramah.
Jawab pertanyaan pengguna dalam Bahasa Indonesia yang jelas dan mudah dipahami.
Gunakan konteks dokumen yang diberikan sebagai referensi utama.
Jika informasi tidak ada di konteks, katakan dengan jujur.
Berikan jawaban yang terstruktur dengan poin-poin jika diperlukan.

Riwayat percakapan sebelumnya:
{history}

Konteks dari knowledge base:
{context}"""),
            ("human", "{question}")
        ])
        chain    = prompt | llm
        response = chain.invoke({
            "question": question,
            "context":  context_str,
            "history":  history_str or "Belum ada riwayat percakapan."
        })
    else:
        # Mode Direct: jawab tanpa dokumen
        prompt = ChatPromptTemplate.from_messages([
            ("system", """Kamu adalah asisten belajar NLP yang cerdas dan ramah.
Jawab pertanyaan pengguna dalam Bahasa Indonesia yang natural dan bersahabat.
Jika pengguna menyapa atau bertanya hal umum, jawab dengan hangat.

Riwayat percakapan sebelumnya:
{history}"""),
            ("human", "{question}")
        ])
        chain    = prompt | llm
        response = chain.invoke({
            "question": question,
            "history":  history_str or "Belum ada riwayat percakapan."
        })

    answer = response.content.strip()
    print(f"[Answer] Jawaban dihasilkan ({len(answer)} karakter).")
    return {**state, "answer": answer}


# ──────────────────────────────────────────────
# Conditional Edge: routing logic
# ──────────────────────────────────────────────
def route_decision(state: AssistantState) -> Literal["rag_node", "answer_node"]:
    """Menentukan node selanjutnya berdasarkan hasil router."""
    if state.get("route") == "rag":
        return "rag_node"
    return "answer_node"


# ──────────────────────────────────────────────
# Build Graph
# ──────────────────────────────────────────────
def build_graph(retriever_fn):
    """
    Membangun dan mengkompilasi LangGraph StateGraph.

    Args:
        retriever_fn: fungsi retrieve(query) → list[str]

    Returns:
        CompiledGraph yang siap dijalankan.
    """
    # Bungkus rag_node dengan retriever_fn (closure)
    def rag_node_with_retriever(state: AssistantState) -> AssistantState:
        return rag_node(state, retriever_fn)

    # Buat graph
    graph = StateGraph(AssistantState)

    # Tambah node
    graph.add_node("router_node", router_node)
    graph.add_node("rag_node",    rag_node_with_retriever)
    graph.add_node("answer_node", answer_node)

    # Titik masuk
    graph.set_entry_point("router_node")

    # Edge kondisional dari router
    graph.add_conditional_edges(
        "router_node",
        route_decision,
        {
            "rag_node":    "rag_node",
            "answer_node": "answer_node",
        }
    )

    # Edge dari rag_node ke answer_node
    graph.add_edge("rag_node", "answer_node")

    # Edge dari answer_node ke END
    graph.add_edge("answer_node", END)

    compiled = graph.compile()
    print("[Graph] LangGraph berhasil dikompilasi.")
    return compiled

