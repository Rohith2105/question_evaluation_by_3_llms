# Critical Thinking Question Generator & Evaluator

A Python-based system that uses multiple Large Language Models (LLMs) to generate and evaluate critical thinking questions from PDF documents using Retrieval-Augmented Generation (RAG).

## 🎯 Overview

This system analyzes PDF documents and generates critical thinking questions based on specific topics. It then evaluates the quality of these questions using multiple LLMs to provide comprehensive assessments of their effectiveness in testing critical thinking abilities.

## 🏗️ Architecture

The system follows a multi-stage pipeline:

1. **Document Processing**: Loads and chunks PDF documents
2. **Vector Storage**: Creates embeddings and stores them in FAISS
3. **Question Generation**: Three different LLMs generate questions
4. **Question Evaluation**: Each LLM evaluates all generated questions
5. **Output Processing**: Cleans and formats the results

## 🔧 Features

- **Multi-Model Question Generation**: Uses 3 different LLMs for diverse question perspectives
- **Cross-Model Evaluation**: Each model evaluates questions from all models
- **RAG Implementation**: Retrieves relevant context from PDF documents
- **Critical Thinking Focus**: Questions target higher-order thinking skills (Analysis, Evaluation, Synthesis)
- **Bloom's Taxonomy Alignment**: Evaluations reference cognitive learning levels
- **Robust Text Processing**: Advanced regex patterns for extracting and cleaning responses

## 📋 Requirements

### Dependencies

```python
langchain-community
langchain
langchain-ollama
langchain-groq
faiss-cpu  # or faiss-gpu for GPU support
PyPDF2
groq
ollama
```

### Installation

```bash
pip install langchain-community langchain langchain-ollama langchain-groq faiss-cpu PyPDF2 groq
```

### External Requirements

1. **Ollama**: Install and run locally with `nomic-embed-text:latest` model
2. **Groq API Key**: Obtain from Groq platform
3. **PDF Document**: Place your PDF file in the specified path

## ⚙️ Configuration

### API Setup

1. Replace `**api_key**` in the `llm()` function with your actual Groq API key
2. Update the PDF file path in the `rag()` function:
   ```python
   loader = PyPDFLoader(r"your/path/to/document.pdf")
   ```

### Model Configuration

The system uses three models by default:
- **DeepSeek R1 Distill Llama 70B**: Primary question generator
- **Gemma2 9B IT**: Alternative question generator  
- **OpenAI OSS 120B**: Third question generator

## 🚀 Usage

### Basic Usage

```bash
python critical_thinking_generator.py
```

1. Enter your topic when prompted
2. The system will:
   - Generate 3 questions from each of the 3 models (9 total questions)
   - Evaluate each set of questions using all 3 models
   - Display formatted results

### Example Workflow

```
HI, KINDLY ENTER THE TOPIC BELOW:
> attention mechanisms in neural networks

[System processes PDF and generates questions...]
[Displays questions from each model...]
[Shows comprehensive evaluations...]
```

## 📊 Output Format

### Generated Questions
```
**Question 1:** [Critical thinking question based on content]
**Question 2:** [Critical thinking question based on content]  
**Question 3:** [Critical thinking question based on content]
```

### Evaluation Results
```
**Question Quality Analysis:**

**Question 1:** [Question text]
- **Quality Rating:** [Excellent/Good/Fair/Poor]
- **Reasoning:** [Detailed explanation]

**Overall Assessment:**
- **Strengths:** [Effectiveness analysis]
- **Weaknesses:** [Limitation identification]
- **Recommendations:** [Improvement suggestions]

**CRITICAL THINKING EFFECTIVENESS SCORE: [X/10]**
```

## 🎨 Customization

### Adding New Models

```python
def add_new_model():
    llm4 = llm("your-model-name")
    # Follow the same pattern as existing models
```

### Modifying Question Criteria

Edit the `question_promtp()` function to adjust:
- Number of questions generated
- Question types and focus areas
- Evaluation criteria
- Output formatting

### Changing Document Processing

Modify the `rag()` function to:
- Adjust chunk size and overlap
- Change embedding model
- Use different vector store backends

## 🔍 Key Functions

### Core Functions

- `rag()`: Sets up document retrieval system
- `llm(Model_name)`: Initializes LLM instances
- `question_promtp()`: Creates question generation prompts
- `evalutaion_prompt()`: Creates evaluation prompts

### Utility Functions

- `extract_questions_only()`: Extracts and formats questions from raw responses
- `clean_evaluation_response()`: Processes evaluation outputs
- `debug_extraction()`: Troubleshoots question extraction issues

## 📈 Evaluation Criteria

The system evaluates questions based on:

1. **Critical Thinking Depth**: Higher-order thinking requirements
2. **Bloom's Taxonomy Levels**: Cognitive complexity assessment
3. **Content Alignment**: Adherence to source material
4. **Question Quality**: Effectiveness in testing critical thinking

## 🛠️ Troubleshooting

### Common Issues

1. **Missing API Key**: Ensure Groq API key is properly set
2. **PDF Path Errors**: Verify file path is correct and accessible
3. **Ollama Connection**: Ensure Ollama is running locally
4. **Model Availability**: Confirm all models are accessible via Groq

### Debug Mode

Use the `debug_extraction()` function to troubleshoot question parsing issues:

```python
debug_questions = debug_extraction(response, "model_name")
```

## 📁 File Structure

```
project/
├── critical_thinking_generator.py  # Main application
├── attention-is-all-you-need-Paper.pdf  # Source document
└── README.md  # This file
```

## 🎯 Use Cases

- **Educational Assessment**: Generate questions for student evaluation
- **Content Analysis**: Analyze academic papers and documents
- **Training Development**: Create critical thinking exercises
- **Research Tools**: Evaluate question quality across different models

## 🔮 Future Enhancements

- Web interface for easier interaction
- Support for multiple document types
- Question difficulty scaling
- Student response evaluation
- Performance analytics dashboard
- Custom evaluation criteria

## 📝 Notes

- The system is designed for educational and research purposes
- Question quality may vary between models
- Evaluation scores provide relative comparison metrics
- Results depend heavily on source document quality and relevance

## 🤝 Contributing

To extend the system:
1. Add new evaluation criteria in the evaluation prompt
2. Implement additional text processing functions
3. Integrate new LLM providers
4. Enhance the user interface

## 📄 License

This project is provided as-is for educational and research purposes.
