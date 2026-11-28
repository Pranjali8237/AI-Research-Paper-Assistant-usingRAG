# 📚 AI Research Paper Assistant using RAG and LLM

<p align="center">
  <strong>An AI-powered assistant to understand, summarize, and analyze research papers.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/RAG-Enabled-green" alt="RAG">
  <img src="https://img.shields.io/badge/FAISS-Vector%20Search-orange" alt="FAISS">
  <img src="https://img.shields.io/badge/Llama%203.2-LLM-purple" alt="Llama 3.2">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
</p>

<p align="center">
  <a href="https://ai-research-paper-assistant-usingrag-7ik3u6rgj54cxsj2jmbkjo.streamlit.app/">
    🚀 Live Demo
  </a>
  |
  <a href="https://github.com/Pranjali8237/AI-Research-Paper-Assistant-usingRAG">
    💻 GitHub Repository
  </a>
</p>

---

## 📌 About the Project

The **AI Research Paper Assistant using RAG and LLM** is an AI-powered application designed to make research papers easier to read, understand, and analyze.

Research papers often contain lengthy content and complex technical information. Finding specific details or understanding a paper manually can take a lot of time.

This application works like a personal assistant for research papers. Users can upload one or multiple PDF documents and interact with their content through simple questions.

The application extracts text from uploaded PDFs, divides it into smaller chunks, converts the text into embeddings, and stores them using FAISS. When a user asks a question, the system retrieves the most relevant information and sends it to the Llama 3.2 language model through Ollama to generate an answer.

Along with question answering, the application also provides research paper summarization and comparison features.

**In simple words:** This project helps students and researchers find information, understand important concepts, summarize documents, and compare research papers without reading every page manually.

## 🎯 Why I Started This Project

I wanted to build a practical AI/ML project that could solve a real-world problem.

While working with research papers, I realized that reading long documents and finding specific information manually can be time-consuming.

So, I decided to create an AI-based assistant that allows users to get information directly from their uploaded research papers.

The main goal was to make research paper reading easier and save users' time.

## ✨ Key Features

| Feature | Description |
|---|---|
| 📄 PDF Upload | Upload one or multiple research papers in PDF format. |
| 💬 Question Answering | Ask questions and receive answers based on uploaded documents. |
| 🧠 RAG Pipeline | Retrieve relevant document information before generating answers. |
| 📝 Paper Summarization | Generate summaries to understand the main content of a paper. |
| ⚖️ Paper Comparison | Compare two research papers and understand their differences. |
| 📚 Source Information | Display relevant PDF names and page information when available. |
| 💭 Chat History | View previous questions and answers during the current session. |
| 🧹 Clear Chat | Clear the current conversation and start a new one. |

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Building the web application |
| PyMuPDF | Extracting text from PDF files |
| Regular Expressions | Cleaning extracted text |
| LangChain Text Splitters | Dividing text into chunks |
| Sentence Transformers | Generating text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Storing and searching vector embeddings |
| NumPy | Numerical operations |
| Ollama | Running the language model |
| Llama 3.2 | Generating AI responses |
| Visual Studio Code | Development environment |

## 🏗️ System Architecture

The following diagram explains the overall architecture of the application.

```mermaid
flowchart TD
    A["User uploads PDF"] --> B["PDF Text Extraction"]
    B --> C["Text Cleaning"]
    C --> D["Text Chunking"]
    D --> E["Sentence Transformers"]
    E --> F["Text Embeddings"]
    F --> G["FAISS Vector Index"]

    H["User Question"] --> I["Question Embedding"]
    I --> J["FAISS Similarity Search"]
    G --> J

    J --> K["Top 5 Relevant Chunks"]
    K --> L["Llama 3.2 using Ollama"]
    H --> L
    L --> M["Generated Answer"]
    M --> N["Streamlit Interface"]
    N --> O["Answer and Source Information"]
```

### 🔄 How the RAG Pipeline Works

RAG stands for **Retrieval-Augmented Generation**.

It combines information retrieval with AI-based answer generation.

The application follows these steps:

1. Receive the user's question.
2. Convert the question into an embedding.
3. Search the FAISS vector index.
4. Retrieve the top 5 relevant text chunks.
5. Pass the question and retrieved text to the language model.
6. Generate an answer using the retrieved information.

This allows the application to answer questions using the content of uploaded research papers.

## 🔍 Application Workflow

```mermaid
flowchart TD
    A([Start]) --> B["Open Streamlit Application"]
    B --> C["Upload Research Paper PDF"]
    C --> D["Extract PDF Text"]
    D --> E["Clean and Split Text"]
    E --> F["Generate Embeddings"]
    F --> G["Store Embeddings in FAISS"]

    G --> H["Enter Question"]
    H --> I["Retrieve Relevant Chunks"]
    I --> J["Generate Answer using Llama 3.2"]
    J --> K["Display Answer and Sources"]

    K --> L{"Another Operation?"}
    L -->|Ask Question| H
    L -->|Summary| M["Generate Paper Summary"]
    L -->|Compare Papers| N["Compare Two Papers"]
    L -->|No| O([End])

    M --> O
    N --> O
``'
### 1. Application Home Page

![Application Home Page](assets/screenshots/homepage.png)

### 2. PDF Upload

![PDF Upload](assets/screenshots/pdf-upload.png)

### 3. Question Answering

![Question Answering](assets/screenshots/question-answering.png)

### 4. Research Paper Summary

![Research Paper Summary](assets/screenshots/summary.png)

### 5. Research Paper Comparison

![Research Paper Comparison](assets/screenshots/comparison.png)

> Replace these image placeholders with actual screenshots from the deployed application.

## ⚙️ Project Development Journey

This section explains how I developed the project step by step.

### Step 1: Project Planning and Setup

First, I decided the main purpose of the project and the features I wanted to include.

I planned to build an application with the following features:

- Upload research papers in PDF format.
- Ask questions about uploaded papers.
- Generate research paper summaries.
- Compare two research papers.
- Display relevant source information.

After planning, I created the main project folder named `AI-Research-Paper-Assistant`.

### Step 2: Creating the Project Structure

I created separate folders to keep the project files organized.

- `app` – Contains the Streamlit application.
- `src` – Contains the main RAG implementation.
- `data/papers` – Stores the research papers used for testing.
- `models` – Created for model-related resources.
- `tests` – Created for testing.
- `vectorstore` – Created for vector storage-related resources.

I also created important files such as `requirements.txt`, `.env`, and `README.md`.

### Step 3: Setting Up Python Environment

I created a Python virtual environment to manage project dependencies separately.

```bash
python -m venv venv
```

I activated the environment and installed the required Python libraries:

```bash
pip install -r requirements.txt
```

### Step 4: Extracting Text from PDF Files

I used the PyMuPDF library through its `fitz` module to extract text from PDF documents.

The application reads the pages of a PDF and collects the available text. I also added support for processing multiple research papers.

### Step 5: Cleaning the Extracted Text

After extracting text from PDF files, I used Python regular expressions to clean unnecessary spaces and formatting issues.

This helped prepare the text for further processing.

### Step 6: Dividing Text into Smaller Chunks

I divided the extracted text into smaller parts called chunks.

For this, I used `RecursiveCharacterTextSplitter` from LangChain Text Splitters.

**Chunking settings:**

- Chunk Size: 1000
- Chunk Overlap: 200

Chunk overlap keeps some text common between consecutive chunks so that important context is not lost.

### Step 7: Generating Text Embeddings

I used Sentence Transformers with the model `all-MiniLM-L6-v2`.

This model converts text into numerical vectors of 384 dimensions.

These embeddings help the application find text that has a similar meaning to the user's question.

### Step 8: Creating the FAISS Vector Index

I used FAISS to store and search the generated embeddings.

The index used was:

`IndexFlatL2`

This index performs similarity searches using L2 distance.

When a user asks a question, the application searches the FAISS index and retrieves the top 5 relevant text chunks.

### Step 9: Implementing the RAG Pipeline

I connected the following components to create the RAG pipeline:

1. User question.
2. Question embedding.
3. FAISS similarity search.
4. Retrieval of relevant text chunks.
5. Context passed to the language model.
6. Generated answer displayed to the user.

### Step 10: Integrating Llama 3.2 using Ollama

I integrated the Llama 3.2 language model using Ollama.

The model receives the user's question along with relevant information retrieved from the research papers and generates a response based on the provided context.

### Step 11: Connecting the RAG Engine with Streamlit

I connected the RAG engine with the Streamlit application.

Important files:

- `app/app.py`
- `src/rag_engine.py`

The Streamlit application handles user interaction, while the RAG engine handles document processing and information retrieval.

During development, I also fixed a Python import error:

`ModuleNotFoundError: No module named 'src'`

I corrected the project import path so that the RAG engine could be imported successfully.

### Step 12: Building the Application Interface

I used Streamlit to create the web interface.

The application includes the project title, PDF upload option, question input area, answer display area, source information, summary functionality, paper comparison functionality, chat history, and Clear Chat option.

### Step 13: Implementing Question Answering

Users can enter questions related to uploaded research papers.

The application retrieves relevant chunks from FAISS and sends them to Llama 3.2. The generated answer is displayed in the Streamlit interface.

### Step 14: Adding Multiple PDF Support

Initially, I worked with individual PDF documents. Later, I added support for multiple research papers.

I tested the application using two research papers:

- `Research_on_Machine_Learning_and_Its_Algorithms_an.pdf`
- `An_Interactive_Pedagogical_Framework_for.pdf`

### Step 15: Adding Chat History and Clear Chat

I added chat history so users could view their previous questions and answers during the current application session.

I also implemented the Clear Chat button to allow users to clear the current conversation.

### Step 16: Implementing Research Paper Summarization

I added a research paper summarization feature to help users understand the main content of a paper without reading the entire document.

The application processes the selected paper and uses the language model to generate a summary.

### Step 17: Implementing Research Paper Comparison

I added a feature that allows users to compare two research papers.

Users can select two different uploaded papers. The application uses their extracted text and the language model to generate a comparison.

### Step 18: Testing the Application

I tested the main application features, including:

- Uploading research papers.
- Asking questions about uploaded papers.
- Retrieving relevant information.
- Displaying source information.
- Uploading multiple PDF documents.
- Generating research paper summaries.
- Comparing two research papers.
- Viewing chat history.
- Clearing the chat.

Testing helped me check the main functions of the application.

## 📁 Project Folder Structure

```text
AI-Research-Paper-Assistant/
│
├── app/
│   └── app.py
│
├── src/
│   └── rag_engine.py
│
├── data/
│   └── papers/
│       ├── Research_on_Machine_Learning_and_Its_Algorithms_an.pdf
│       └── An_Interactive_Pedagogical_Framework_for.pdf
│
├── models/
├── tests/
├── vectorstore/
├── assets/
│   └── screenshots/
│
├── venv/
├── .env
├── requirements.txt
└── README.md
```

## 📄 Important Project Files

| File / Folder | Description |
|---|---|
| `app/app.py` | Contains the Streamlit application and user interface. |
| `src/rag_engine.py` | Contains PDF processing, chunking, embedding, FAISS search, and LLM integration. |
| `data/papers/` | Contains research papers used in the application. |
| `requirements.txt` | Contains the Python libraries required to run the project. |
| `.env` | Used for environment configuration and secret values, if required. |
| `assets/screenshots/` | Stores screenshots used in this README. |
| `README.md` | Contains project documentation. |

## 🚀 Installation and Setup

Follow these steps to run the project locally.

### Prerequisites

- Python 3.11
- Visual Studio Code
- Git
- Ollama
- Llama 3.2 model

### Step 1: Clone the Repository

```bash
git clone https://github.com/Pranjali8237/AI-Research-Paper-Assistant-usingRAG.git
```

### Step 2: Open the Project Folder

```bash
cd AI-Research-Paper-Assistant-usingRAG
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Install and Run Ollama

Install Ollama and download the Llama 3.2 model:

```bash
ollama pull llama3.2
```

Make sure the Ollama service is running before starting the application.

### Step 7: Run the Streamlit Application

From the main project folder, execute:

```bash
streamlit run app/app.py
```

The application will open in your web browser.

## 🌐 Live Demo

Try the deployed application:

<p align="center">
  <a href="https://ai-research-paper-assistant-usingrag-7ik3u6rgj54cxsj2jmbkjo.streamlit.app/">
    <strong>🚀 Open AI Research Paper Assistant</strong>
  </a>
</p>
## 🐛 Errors Faced During Development & Their Solutions

During the development of this project, I encountered several technical errors related to Python configuration, dependencies, imports, and deployment.

I debugged these issues step by step to make the application work successfully.

### 1. ModuleNotFoundError: No module named 'src'

**Problem:**

While running the Streamlit application, Python could not find the `src` module.

**Reason:**

The project import path was not configured correctly.

**Solution:**

I corrected the Python import path by adding the project directory to `sys.path`.

This allowed the application to locate and import the RAG engine successfully.

### 2. NumPy Version Compatibility Error

**Problem:**

During deployment, the application faced a dependency compatibility issue related to NumPy.

**Reason:**

The installed NumPy version was not compatible with the Python 3.11 environment and other project dependencies.

**Solution:**

I changed the NumPy version in the project dependencies to:

```text
numpy==2.2.6
```

This helped resolve the version compatibility issue.

### 3. SciPy Version Compatibility Error

**Problem:**

The application encountered a SciPy dependency compatibility issue during deployment.

**Reason:**

The installed package versions were not compatible with the deployment environment.

**Solution:**

I updated the SciPy version configuration in `requirements.txt` and committed the changes to GitHub.

### 4. Streamlit Command / Launcher Error

**Problem:**

The command `streamlit run app/app.py` initially failed because the Streamlit launcher referenced an old project folder path.

**Solution:**

I reinstalled Streamlit using:

```bash
python -m pip install --force-reinstall streamlit
```

Then I started the application using:

```bash
python -m streamlit run app/app.py
```

This helped resolve the launcher issue.

### 5. ImportError: cannot import name 'genai' from 'google'

**Problem:**

The application encountered an import error while importing the Google Generative AI client.

**Reason:**

The required Google Gen AI package was not correctly installed or updated.

**Solution:**

I upgraded the required package using:

```bash
python -m pip install --upgrade google-genai
```

This resolved the package import issue.

### 6. ModuleNotFoundError: No module named 'ollama'

**Problem:**

The deployed application encountered an error because the Ollama Python package was missing.

**Reason:**

The required Ollama dependency was not included in the deployment requirements.

**Solution:**

I added the Ollama package to `requirements.txt` and pushed the dependency changes to GitHub.

### 7. Git Push Rejected Error

**Problem:**

While pushing changes to GitHub, the push operation was rejected because the remote repository contained changes that were not available locally.

**Solution:**

I synchronized the local branch with the remote repository using:

```bash
git pull --rebase origin main
```

After that, I pushed the changes:

```bash
git push origin main
```

This helped synchronize the local and remote repository.

### 8. Streamlit Cloud Deployment Issues

**Problem:**

The application encountered dependency and configuration issues during Streamlit Community Cloud deployment.

**Solution:**

I worked on correcting package versions, updating dependencies, and fixing the application configuration.

After making the required changes, I verified that the deployed application opened successfully and tested PDF upload and question answering.

### Key Learning from Debugging

Solving these errors helped me understand:

- Python module imports and project paths.
- Virtual environments and package installation.
- Dependency and version compatibility.
- Streamlit application execution.
- Git pull, rebase, and push operations.
- Cloud deployment debugging.
- The importance of maintaining a correct `requirements.txt` file.

These debugging experiences improved my practical understanding of Python application development and deployment.


## 📚 What I Learned

While developing this project, I gained practical experience in:

- Python programming.
- Working with PDF documents.
- Text preprocessing.
- Text chunking.
- Understanding embeddings.
- Using Sentence Transformers.
- Working with FAISS.
- Understanding Retrieval-Augmented Generation.
- Integrating Llama 3.2 using Ollama.
- Building applications with Streamlit.
- Connecting different AI technologies in one application.
- Testing and debugging an application.

## 🧩 Challenges Faced During Development

During development, I worked on different parts of the application and fixed issues step by step.

Some of the challenges included:

- Setting up the Python environment and dependencies.
- Fixing Python import errors.
- Extracting and processing text from PDF documents.
- Connecting FAISS search with the language model.
- Supporting multiple PDF documents.
- Improving question-answering and comparison results.
- Testing different features together.

These challenges helped me understand how the different parts of an AI application work together.

## 🔮 Future Improvements

In the future, I would like to improve the application by adding:

- More detailed paper comparison.
- Better source references with page numbers.
- Support for scanned PDF documents using OCR.
- Support for additional language models.
- Downloadable summaries and comparison reports.
- Improved conversation memory.
- Additional document formats.

## 🏁 Conclusion

The AI Research Paper Assistant is a practical project that helps users work with research papers more easily.

It brings together PDF text extraction, text processing, embeddings, FAISS, RAG, and a Large Language Model in one application.

Through this project, I learned how to use different AI technologies together to solve a real-world problem.

It also gave me practical experience in developing, connecting, testing, and debugging an AI-based application.

## 👩‍💻 Project Details

| Detail | Information |
|---|---|
| Project Name | AI Research Paper Assistant using RAG and LLM |
| Domain | Artificial Intelligence and Machine Learning |
| Programming Language | Python |
| Interface | Streamlit |
| Architecture | Retrieval-Augmented Generation (RAG) |
| Vector Database / Index | FAISS |
| Embedding Model | all-MiniLM-L6-v2 |
| Language Model | Llama 3.2 |
| LLM Runtime | Ollama |
| Project Type | AI/ML Portfolio Project |

## 🙌 Acknowledgements

I would like to acknowledge the developers and communities behind Python, Streamlit, LangChain, Sentence Transformers, FAISS, and Ollama for providing tools and resources that helped me build this project.

---

<p align="center">
  <strong>⭐ If you find this project useful, consider giving it a star!</strong>
</p>

<p align="center">
  Made with ❤️ as an AI/ML Portfolio Project
</p>
