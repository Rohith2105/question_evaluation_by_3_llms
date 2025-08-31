# Critical Thinking Question Generator & Evaluator

A Python-based system that uses multiple Large Language Models (LLMs) to generate and evaluate critical thinking questions from PDF documents using Retrieval-Augmented Generation (RAG).

## 🎯 Overview

This system analyzes PDF documents and generates critical thinking questions based on specific topics. It then evaluates the quality of these questions using multiple LLMs to provide comprehensive assessments of their effectiveness in testing critical thinking abilities.

## 🏗️ Architecture

The system follows a multi-stage pipeline:

1.  **Document Processing**: Loads and chunks PDF documents.
2.  **Vector Storage**: Creates embeddings and stores them in FAISS.
3.  **Question Generation**: Three different LLMs generate questions.
4.  **Question Evaluation**: A dedicated LLM evaluates all generated questions.
5.  **Output Processing**: Cleans and formats the results.

## 🔧 Features

-   **Multi-Model Question Generation**: Uses multiple LLMs for diverse question perspectives.
-   **Cross-Model Evaluation**: A single, powerful model evaluates questions from all generators for consistency.
-   **RAG Implementation**: Retrieves relevant context from PDF documents.
-   **External Configuration**: Easily configure models, chunking, and other parameters in a separate `config.py` file.
-   **Secure API Key Management**: Uses a `.env` file to keep your API keys secure.
-   **Command-Line Interface**: Specify the PDF file and topic directly from the command line.

## 📋 Requirements

### Dependencies

```
langchain-community
langchain
langchain-ollama
langchain-groq
faiss-cpu
pypdf
python-dotenv
```

### Installation

```bash
pip install -r requirements.txt
```

### External Requirements

1.  **Ollama**: Install and run locally with the `nomic-embed-text:latest` model.
2.  **Groq API Key**: Obtain from the Groq platform.
3.  **PDF Document**: You will need a PDF file to analyze.

## ⚙️ Configuration

### 1. API Key Setup

1.  In the root directory, create a file named `.env`.
2.  Add your Groq API key to this file as follows:
    ```
    GROQ_API_KEY="your_groq_api_key_here"
    ```
    You can use the `.env.example` file as a template.

### 2. Model and System Configuration

All system configurations are located in the `config.py` file. You can easily customize:
-   `GENERATOR_MODELS`: The list of LLMs used to generate questions.
-   `EVALUATOR_MODEL`: The LLM used to evaluate the questions.
-   `EMBEDDING_MODEL`: The model used for document embeddings.
-   `CHUNK_SIZE` and `CHUNK_OVERLAP`: Parameters for document splitting.

## 🚀 Usage

Run the script from your terminal using the following command:

```bash
python ct_quest_eva.py "path/to/your/document.pdf" "Your Topic"
```

**Example:**

```bash
python ct_quest_eva.py "attention-is-all-you-need-Paper.pdf" "attention mechanisms in neural networks"
```

The system will then:
1.  Process the PDF and create a retriever.
2.  Generate questions using each of the specified generator models.
3.  Evaluate each set of questions using the evaluator model.
4.  Display the formatted results in the console.

## 🎨 Customization

To customize the system, you can:

-   **Add New Models**: Modify the `GENERATOR_MODELS` list in `config.py`.
-   **Change the Evaluator**: Update the `EVALUATOR_MODEL` in `config.py`.
-   **Modify Prompts**: Edit the prompt templates directly in the `ct_quest_eva.py` script.
-   **Adjust Document Processing**: Change the `CHUNK_SIZE` and `CHUNK_OVERLAP` in `config.py`.

## 📁 File Structure

```
project/
├── ct_quest_eva.py             # Main application script
├── config.py                   # System configurations
├── requirements.txt            # Project dependencies
├── .env.example                # Example environment file
└── README.md                   # This file
```

## 🔮 Future Enhancements

-   Web interface for easier interaction.
-   Support for multiple document types.
-   Question difficulty scaling.
-   Student response evaluation.
-   Performance analytics dashboard.
-   Custom evaluation criteria.
