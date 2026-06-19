# 📚 NLP Study Assistant

> Asisten belajar personal berbasis AI untuk mata kuliah **Natural Language Processing (NLP)** — dibangun dengan **LangChain**, **LangGraph**, **LangSmith**, dan **RAG (Retrieval-Augmented Generation)**.

---

##  Deskripsi Proyek

**NLP Study Assistant** adalah chatbot edukatif yang membantu mahasiswa memahami materi kuliah NLP secara interaktif. Pengguna dapat bertanya seputar konsep NLP — seperti Transformer, BERT, GPT, RAG, Word Embedding, TF-IDF, dan lainnya — dan sistem akan menjawab berdasarkan knowledge base yang sudah disiapkan, lengkap dengan kemampuan menjawab pertanyaan umum di luar materi.

Sistem ini mengimplementasikan arsitektur **RAG (Retrieval-Augmented Generation)** dengan alur kerja berbasis graph menggunakan **LangGraph**, di mana setiap pertanyaan akan melalui proses *routing* otomatis untuk menentukan apakah perlu mengambil dokumen referensi (FAISS) atau bisa langsung dijawab oleh LLM. Seluruh proses dipantau secara real-time melalui **LangSmith**, dan antarmuka pengguna dibangun menggunakan **Gradio**.

### Alur Kerja Sistem

```
Pertanyaan Pengguna
        │
        ▼
┌──────────────────┐
│   Router Node    │  ← Menentukan apakah butuh RAG atau jawaban langsung
└────────┬─────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
  "rag"    "direct"
    │         │
    ▼         │
┌──────────────┐  │
│   RAG Node   │  │  ← Mencari dokumen relevan di FAISS
└──────┬───────┘  │
       │          │
       └────┬─────┘
            ▼
   ┌──────────────────┐
   │   Answer Node     │  ← Menghasilkan jawaban final via LLM (Groq)
   └────────┬──────────┘
            ▼
     Jawaban ke Pengguna
       (+ LangSmith Trace)
```

###  Fitur Utama

-  **Chat interaktif** dengan antarmuka web modern (Gradio)
-  **Smart routing**  otomatis membedakan pertanyaan materi NLP vs. percakapan umum
-  **Retrieval-Augmented Generation (RAG)** menggunakan FAISS untuk pencarian dokumen yang relevan
-  **Riwayat percakapan** yang ikut dipertimbangkan dalam menjawab (contextual memory)
-  **Monitoring & tracing** setiap proses melalui LangSmith
-  **Respons cepat & gratis** menggunakan LLM Llama 3.1 8B via Groq

---

##  Teknologi yang Digunakan

|          Komponen     |           Teknologi         |                             Keterangan                    |
|-----------------------|---------------------------- |-----------------------------------------------------------|
| **LLM Orchestration** | LangChain                   | `ChatPromptTemplate`, `ChatGroq`, Chain (`prompt \| llm`) |
| **Workflow Engine**   | LangGraph                   | `StateGraph`, Node, Conditional Edge                      |
| **Monitoring**        | LangSmith                   | Tracing & Observability (`@traceable`)                    |
| **LLM**               | Groq — Llama 3.1 8B Instant | Gratis dan sangat cepat                                   |
| **Embedding**         | Sentence Transformers       | `paraphrase-multilingual-MiniLM-L12-v2`                   |
| **Vector Store**      | FAISS                       | Pencarian similarity lokal, gratis, efisien               |
| **Antarmuka**         | Gradio                      | Web UI berbasis chatbot                                   |

---

##  Struktur Proyek

```
NlpStudyAssistant/
├── app.py                      # Entry point — Gradio UI & inisialisasi sistem
├── requirements.txt            # Daftar dependencies
├── .env.example                # Template environment variables
├── docs/
│   ├── nlp_knowledge_base.txt  # Sumber pengetahuan materi NLP
│   ├── faiss_index.bin         # FAISS index (auto-generated)
│   └── chunks.pkl              # Chunk teks hasil split (auto-generated)
└── src/
    ├── vector_store.py         # Pembuatan index & retrieval FAISS
    └── graph.py                # LangGraph StateGraph & seluruh node (router, rag, answer)
```

---

## Cara Menjalankan

### 1. Clone / Salin Repository

```bash
git clone https://github.com/JefryAfrio/NlpStudyAssistant.git
cd NlpStudyAssistant
```

### 2. Buat Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Konfigurasi API Keys

Salin file `.env.example` menjadi `.env`:

```bash
cp .env.example .env
```

Lalu isi `.env` dengan API key milik Anda:

```env
GROQ_API_KEY=your_groq_api_key_here         # Daftar gratis di console.groq.com
LANGCHAIN_API_KEY=your_langsmith_key_here   # Daftar gratis di smith.langchain.com
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=nlp-study-assistant
```

### 5. Jalankan Aplikasi

```bash
python app.py
```

Aplikasi akan otomatis terbuka di browser pada alamat `http://localhost:7860`.

> **Catatan:** Saat pertama kali dijalankan, sistem akan mengunduh model embedding (± 90 MB) dan membangun FAISS index secara otomatis dari `docs/nlp_knowledge_base.txt`. Proses ini hanya berjalan sekali; index akan disimpan dan dimuat kembali pada eksekusi berikutnya.

---

## 💡 Contoh Pertanyaan

- *"Apa itu Natural Language Processing?"*
- *"Jelaskan konsep TF-IDF dengan contoh"*
- *"Apa perbedaan BERT dan GPT?"*
- *"Bagaimana cara kerja RAG?"*
- *"Apa itu LangGraph dan apa kegunaannya?"*
- *"Jelaskan arsitektur Transformer secara sederhana"*

---

## Screenshot

> Tambahkan tangkapan layar aplikasi pada folder `screenshots/` lalu sesuaikan nama file di bawah ini.

**Halaman Utama / Tampilan Chat**
![Halaman Utama](screenshots/home.png)

**Contoh Hasil Jawaban Rag Sistem dan Terminal**

![Contoh Hasil Jawaban Sistem](screenshots/jawabanRAGsistem.png)
![Contoh Hasil Jawaban Terminal](screenshots/jawabanRAGterminal.png)


**Contoh Hasil Jawaban Transformer Sistem dan Terminal**
![Contoh Hasil Jawaban Sistem](screenshots/jawabanTransformersistem.png)
![Contoh Hasil Jawaban Terminal](screenshots/jawabanTransformerterminal.png)

---

##  Implementasi Library Utama

### LangChain
Digunakan di `src/graph.py` untuk:
- `ChatGroq` — koneksi ke LLM Groq
- `ChatPromptTemplate` — membuat prompt terstruktur untuk setiap node
- Chain (`prompt | llm`) — menghubungkan prompt dengan LLM

### LangGraph
Digunakan di `src/graph.py` untuk:
- `StateGraph` — mendefinisikan alur kerja berbasis graph (`AssistantState`)
- Node (`router_node`, `rag_node`, `answer_node`) — setiap tahap pemrosesan pertanyaan
- `add_conditional_edges` — routing dinamis berdasarkan hasil klasifikasi pertanyaan

### LangSmith
Digunakan di `app.py` dan `src/graph.py` untuk:
- `Client` — inisialisasi client untuk monitoring
- `@traceable` — decorator pada setiap node LangGraph dan fungsi chat
- Seluruh trace eksekusi dapat dilihat langsung di [smith.langchain.com](https://smith.langchain.com)

---

##  Informasi

**Mata Kuliah:** Natural Language Processing (NLP)
**Jenis Proyek:** Tugas / Ujian Akhir Semester (UAS)
