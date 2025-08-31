
#importing requiring libraries
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
import re

# vectors from the vector stores as retriver
def rag():
    loader = PyPDFLoader(r"Q:\projects\ctp\critical_thinking_user answer evaluation\attention-is-all-you-need-Paper.pdf")
    doc = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap=500)
    splitted = splitter.split_documents(doc)

    embeddings = OllamaEmbeddings(model = "nomic-embed-text:latest")
    vectors = FAISS.from_documents(splitted,embeddings)

    retrivals = vectors.as_retriever()
    return retrivals

#defininf llms
def llm(Model_name):
    llm = ChatGroq(
        model_name = Model_name,
        temperature=0.4,
        api_key="**api_key**"
    )
    return llm

#define question generation prompt
def question_promtp(topic,retriver):

    prompt = ChatPromptTemplate.from_template(
        """

You are a critical thinking question generator. Your task is to analyze the following content and generate exactly 3 questions that test critical thinking ability based STRICTLY on the given content and topic.

**IMPORTANT CONSTRAINTS:**
- Generate questions ONLY from the provided content
- Do NOT introduce external information or examples
- Stay strictly within the boundaries of the given topic and content
- Questions must be answerable using the provided content
- Focus on the specific topic given 

Use the **critical thinking dimensions** (Who, What, Where, When, Why, How) as guidance to create thought-provoking questions that challenge reasoning and analysis.

### Question Types to Consider:
- **Analysis**: Break down components, relationships, causes/effects
- **Evaluation**: Judge quality, effectiveness, importance, validity
- **Synthesis**: Connect ideas, predict outcomes, propose solutions
- **Application**: How concepts apply to scenarios within the context

---

### CONTENT:
{context}

---

### TOPIC:
{topic}

---

### TASK:
Generate exactly **3 critical thinking questions** based strictly on the above content and the topic given . Each question should:
- Be open-ended and thought-provoking
- Require analysis, evaluation, or synthesis of the given information
- Be answerable using only the provided context
- Test different aspects of critical thinking

### FORMAT:
**Question 1:** [Your question here]

**Question 2:** [Your question here]

**Question 3:** [Your question here]

        """
    )
    return prompt

# defining evaluation prompt
def evalutaion_prompt(questions,retriver):

    prompts = ChatPromptTemplate.from_template(
        """
        
You are a question quality evaluator for critical thinking assessments. Your task is to evaluate how effectively the given questions test a user's critical thinking capability.

You will be given:
- {questions}: The questions to be evaluated
- {context}: The reference content the questions are based on

**EVALUATION CRITERIA:**

1. **Critical Thinking Depth Assessment:**
   - Do the questions require higher-order thinking skills (Analysis, Evaluation, Synthesis)?
   - Do they go beyond factual recall to test reasoning and judgment?
   - Are they open-ended enough to allow multiple valid approaches?

2. **Bloom's Taxonomy Level Analysis:**
   Identify which cognitive levels each question targets:
   - **Remember**: Recall facts, definitions, basic concepts
   - **Understand**: Explain ideas, summarize, interpret
   - **Apply**: Use information in new situations
   - **Analyze**: Break down information, identify relationships, examine components
   - **Evaluate**: Make judgments, critique, assess value/quality
   - **Create**: Generate new ideas, synthesize information, propose solutions

3. **Content Alignment:**
   - Are questions strictly based on the provided content?
   - Do they focus on the specific topic without introducing external information?
   - Can they be answered using only the given material?

4. **Question Quality Indicators:**
   - **Excellent**: Requires synthesis, evaluation, or analysis; promotes deep thinking
   - **Good**: Encourages application and understanding; some analytical elements
   - **Fair**: Mostly comprehension-based; limited critical thinking required
   - **Poor**: Factual recall only; no critical thinking challenged

**OUTPUT FORMAT:**

**Question Quality Analysis:**

**Question 1:** [Restate the question]
- **Quality Rating:** [Excellent/Good/Fair/Poor]
- **Reasoning:** [Brief explanation of why this quality rating was assigned]

**Question 2:** [Restate the question]
- **Quality Rating:** [Excellent/Good/Fair/Poor]
- **Reasoning:** [Brief explanation of why this quality rating was assigned]

**Question 3:** [Restate the question]
- **Quality Rating:** [Excellent/Good/Fair/Poor]
- **Reasoning:** [Brief explanation of why this quality rating was assigned]

**Overall Assessment:**
- **Strengths:** [What makes these questions effective for testing critical thinking?]
- **Weaknesses:** [What limitations exist in testing critical thinking capability?]
- **Recommendations:** [How could the questions be improved?]

**CRITICAL THINKING EFFECTIVENESS SCORE: [X/10]**
[Provide reasoning for the score based on how well the questions collectively test critical thinking ability]

---

Now evaluate the given {questions} based on the {context} and provide your assessment in the specified format only.

        """
    )
    return prompts

# cleaning the llms's response
def extract_questions_only(response):
    """
    Extract exactly 3 questions from model response with improved pattern matching
    """
    answer = response['answer']

    # Remove <think> tags if present
    answer = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL)

    # Clean up the response - remove common intro patterns
    intro_patterns = [
        r'^.*?(?=\*\*Question 1:\*\*)',
        r'^.*?(?=Question 1:)',
        r'^.*?(?=1\.)',
        r'Here are.*?questions.*?:?\s*',
        r'Based on.*?:?\s*',
        r'The following.*?:?\s*',
    ]

    for pattern in intro_patterns:
        answer = re.sub(pattern, '', answer, flags=re.DOTALL | re.IGNORECASE)

    question_blocks = []

    # Method 1: Extract **Question X:** format
    pattern1 = r'\*\*Question (\d+):\*\*\s*(.*?)(?=\n\s*\*\*Question \d+:|\n\s*\*\*|\Z)'
    matches1 = re.findall(pattern1, answer, re.DOTALL)

    if len(matches1) >= 3:
        for num, content in matches1[:3]:
            clean_content = content.strip().replace('\n', ' ').strip()
            question_blocks.append(f"**Question {num}:** {clean_content}")

    # Method 2: Extract Question X: format (without bold)
    elif re.search(r'Question \d+:', answer):
        pattern2 = r'Question (\d+):\s*(.*?)(?=\nQuestion \d+:|\n\n|\Z)'
        matches2 = re.findall(pattern2, answer, re.DOTALL)
        for num, content in matches2[:3]:
            clean_content = content.strip().replace('\n', ' ').strip()
            question_blocks.append(f"**Question {num}:** {clean_content}")

    # Method 3: Extract numbered list format
    elif re.search(r'^\d+\.', answer, re.MULTILINE):
        pattern3 = r'^(\d+)\.\s*(.*?)(?=^\d+\.|\Z)'
        matches3 = re.findall(pattern3, answer, re.DOTALL | re.MULTILINE)
        for num, content in matches3[:3]:
            clean_content = content.strip().replace('\n', ' ').strip()
            question_blocks.append(f"**Question {num}:** {clean_content}")

    # Method 4: Line-by-line parsing (most robust)
    if len(question_blocks) < 3:
        question_blocks = []
        lines = answer.split('\n')
        current_question = ""
        question_num = 0

        for line in lines:
            line = line.strip()

            # Check if line starts a new question
            if (re.match(r'\*\*Question \d+:', line) or
                    re.match(r'Question \d+:', line) or
                    re.match(r'\d+\.', line)):

                # Save previous question if exists
                if current_question and question_num > 0:
                    question_blocks.append(f"**Question {question_num}:** {current_question.strip()}")

                # Start new question
                question_num += 1
                # Extract question text after the numbering
                current_question = re.sub(r'^\*\*Question \d+:\*\*\s*', '', line)
                current_question = re.sub(r'^Question \d+:\s*', '', current_question)
                current_question = re.sub(r'^\d+\.\s*', '', current_question)

            elif line and question_num > 0 and not line.startswith('**') and line != '':
                # Continue previous question if not empty and not a new section
                current_question += " " + line

            # Stop after collecting 3 questions
            if question_num >= 3 and current_question:
                question_blocks.append(f"**Question {question_num}:** {current_question.strip()}")
                break

        # Don't forget the last question if we didn't reach 3 yet
        if current_question and question_num > 0 and len(question_blocks) < 3:
            question_blocks.append(f"**Question {question_num}:** {current_question.strip()}")

    # Ensure we have exactly 3 questions, pad with placeholder if needed
    while len(question_blocks) < 3:
        question_blocks.append(f"**Question {len(question_blocks) + 1}:** [Question not generated properly]")

    # Return only first 3 questions
    return '\n\n'.join(question_blocks[:3])

# Debug function to troubleshoot
def debug_extraction(response, model_name):
    """
    Debug function to see what's happening with question extraction
    """
    answer = response['answer']
    print(f"\n=== DEBUG for {model_name} ===")
    print(f"Raw answer length: {len(answer)}")
    print(f"Raw answer:\n{repr(answer[:500])}...")

    # Count different question patterns
    patterns = {
        "**Question X:**": len(re.findall(r'\*\*Question \d+:', answer)),
        "Question X:": len(re.findall(r'Question \d+:', answer)),
        "Number.": len(re.findall(r'^\d+\.', answer, re.MULTILINE))
    }

    for pattern_name, count in patterns.items():
        print(f"Found {count} matches for pattern '{pattern_name}'")

    print("=== END DEBUG ===\n")

    return extract_questions_only(response)


# Function to clean evaluation responses
def clean_evaluation_response(response):
    """
    Clean the evaluation response to remove thinking tags and extract only the structured evaluation
    """
    answer = response['answer']

    # Remove <think> tags and their content
    answer = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL)

    # Remove any leading/trailing whitespace
    answer = answer.strip()

    # If the response starts with unwanted text before "Question Quality Analysis", extract from there
    quality_analysis_match = re.search(r'\*\*Question Quality Analysis:\*\*', answer)
    if quality_analysis_match:
        answer = answer[quality_analysis_match.start():]

    # Clean up extra newlines
    answer = re.sub(r'\n\s*\n\s*\n', '\n\n', answer)

    return answer

# main work
if __name__ == "__main__":

    print("HI, KINDLY ENTER THE TOPIC BELOW:\n")
    topic = input()

    retriver = rag()

    ques_prompt = question_promtp(topic,retriver)

    #question_generation
    llm1 = llm("deepseek-r1-distill-llama-70b")
    llm2 = llm("gemma2-9b-it")
    llm3 = llm("openai/gpt-oss-120b")

    document_chain_1 = create_stuff_documents_chain(llm1,ques_prompt)
    document_chain_2 = create_stuff_documents_chain(llm2,ques_prompt)
    document_chain_3 = create_stuff_documents_chain(llm3,ques_prompt)

    retrival_chain_1 = create_retrieval_chain(retriver,document_chain_1)
    retrival_chain_2 = create_retrieval_chain(retriver,document_chain_2)
    retrival_chain_3 = create_retrieval_chain(retriver,document_chain_3)

    response_llm1 = retrival_chain_1.invoke({"input":topic,"topic":topic})
    response_llm2 = retrival_chain_2.invoke({"input":topic,"topic":topic})
    response_llm3 = retrival_chain_3.invoke({"input":topic,"topic":topic})

    questions_llm1 = extract_questions_only(response_llm1)
    questions_llm2 = extract_questions_only(response_llm2)
    questions_llm3 = extract_questions_only(response_llm3)

    #questions = [questions_llm1,questions_llm2,questions_llm3]

    print("="*40)
    print("\nQUESTIONS GENERATED BY THE MODEL DEEPSEEK....\n")
    print(extract_questions_only(response_llm1))


    print("=" * 40)
    print("\nQUESTIONS GENERATED BY THE MODEL GOOGLE GEMMA 2....\n")
    print(extract_questions_only(response_llm2))


    print("=" * 40)
    print("\nQUESTIONS GENERATED BY THE MODEL OPENAI/OSS....\n")
    print(extract_questions_only(response_llm3))

    # questions evaluation

    ques_prompt_llm1 = evalutaion_prompt(questions_llm1,retriver)
    ques_prompt_llm2 = evalutaion_prompt(questions_llm2,retriver)
    ques_prompt_llm3 = evalutaion_prompt(questions_llm3,retriver)

    #eval_ques_prompts = [ques_prompt_llm1,ques_prompt_llm2,ques_prompt_llm3]

    #eval_model_1

    # eval_document_chains_llm1 = []
    #
    # for ques_prompt in eval_ques_prompts:
    #     eval_doc_chain = create_stuff_documents_chain(llm1, ques_prompt)
    #     eval_document_chains_llm1.append(eval_doc_chain)

    # eval_retrival_chains_llm1 = []
    #
    # for eval_doc_chain in eval_document_chains_llm1:
    #     eval_retrival_chain = create_retrieval_chain(retriver, eval_doc_chain)
    #     eval_retrival_chains_llm1.append(eval_retrival_chain)

    # answers = []
    # i=0
    # for retrival_chain in eval_retrival_chains_llm1:
    #     response_llm1 = retrival_chain.invoke({"input":f"Evaluate these questions:{questions[i]}","questions": questions[i]})
    #     answers.append(response_llm1)

#-----------------------------------------------------------------------------------------------------------------------
    eval_document_chain_1_llm1 = create_stuff_documents_chain(llm1,ques_prompt_llm1)
    eval_document_chain_2_llm1 = create_stuff_documents_chain(llm1,ques_prompt_llm2)
    eval_document_chain_3_llm1 = create_stuff_documents_chain(llm1,ques_prompt_llm3)

    eval_retrival_chain_1_llm1 = create_retrieval_chain(retriver,eval_document_chain_1_llm1)
    eval_retrival_chain_2_llm1 = create_retrieval_chain(retriver,eval_document_chain_2_llm1)
    eval_retrival_chain_3_llm1 = create_retrieval_chain(retriver,eval_document_chain_3_llm1)

    eval_response_llm1_1 = eval_retrival_chain_1_llm1.invoke({"input":f"Evaluate these questions: {questions_llm1}", "questions": questions_llm1})
    eval_response_llm1_2 = eval_retrival_chain_2_llm1.invoke({"input":f"Evaluate these questions: {questions_llm2}", "questions": questions_llm2})
    eval_response_llm1_3 = eval_retrival_chain_3_llm1.invoke({"input":f"Evaluate these questions: {questions_llm3}", "questions": questions_llm3})

    answers_llm1 = [eval_response_llm1_1, eval_response_llm1_2, eval_response_llm1_3]
    print("|||||"*40)
    print("\n EVALUATION DONE BY THE MODEL DEEPSEEK....\n")

    for ans in answers_llm1:
        print(clean_evaluation_response(ans))
        print("--" * 40)

#-----------------------------------------------------------------------------------------------------------------------

    eval_document_chain_1_llm2 = create_stuff_documents_chain(llm2, ques_prompt_llm1)
    eval_document_chain_2_llm2 = create_stuff_documents_chain(llm2, ques_prompt_llm2)
    eval_document_chain_3_llm2 = create_stuff_documents_chain(llm2, ques_prompt_llm3)

    eval_retrival_chain_1_llm2 = create_retrieval_chain(retriver, eval_document_chain_1_llm2)
    eval_retrival_chain_2_llm2 = create_retrieval_chain(retriver, eval_document_chain_2_llm2)
    eval_retrival_chain_3_llm2 = create_retrieval_chain(retriver, eval_document_chain_3_llm2)

    eval_response_llm2_1 = eval_retrival_chain_1_llm2.invoke(
        {"input": f"Evaluate these questions: {questions_llm1}", "questions": questions_llm1})
    eval_response_llm2_2 = eval_retrival_chain_2_llm2.invoke(
        {"input": f"Evaluate these questions: {questions_llm2}", "questions": questions_llm2})
    eval_response_llm2_3 = eval_retrival_chain_3_llm2.invoke(
        {"input": f"Evaluate these questions: {questions_llm3}", "questions": questions_llm3})

    answers_llm2 = [eval_response_llm2_1, eval_response_llm2_2, eval_response_llm2_3]
    print("|||||" * 40)
    print("\n EVALUATION DONE BY THE MODEL GOOGLW GEMMA 2....\n")

    for ans in answers_llm2:
        print(clean_evaluation_response(ans))
        print("--" * 40)

#-----------------------------------------------------------------------------------------------------------------------

    eval_document_chain_1_llm3 = create_stuff_documents_chain(llm3,ques_prompt_llm1)
    eval_document_chain_2_llm3 = create_stuff_documents_chain(llm3,ques_prompt_llm2)
    eval_document_chain_3_llm3 = create_stuff_documents_chain(llm3,ques_prompt_llm3)

    eval_retrival_chain_1_llm3 = create_retrieval_chain(retriver,eval_document_chain_1_llm3)
    eval_retrival_chain_2_llm3 = create_retrieval_chain(retriver,eval_document_chain_2_llm3)
    eval_retrival_chain_3_llm3 = create_retrieval_chain(retriver,eval_document_chain_3_llm3)

    eval_response_llm3_1 = eval_retrival_chain_1_llm3.invoke({"input":f"Evaluate these questions: {questions_llm1}", "questions": questions_llm1})
    eval_response_llm3_2 = eval_retrival_chain_2_llm3.invoke({"input":f"Evaluate these questions: {questions_llm2}", "questions": questions_llm2})
    eval_response_llm3_3 = eval_retrival_chain_3_llm3.invoke({"input":f"Evaluate these questions: {questions_llm3}", "questions": questions_llm3})

    answers_llm3 = [eval_response_llm3_1, eval_response_llm3_2, eval_response_llm3_3]
    print("|||||"*40)
    print("\n EVALUATION DONE BY THE MODEL OPENAI\OSS ....\n")

    for ans in answers_llm3:
        print(clean_evaluation_response(ans))
        print("--" * 40)



    # print("--" * 40)
    # print("\n EVALUATION DONE BY THE MODEL GOOGLE GEMMA 2....\n")
    # print(eval_response_llm2['answer'])
    #
    # print("--" * 40)
    # print("\n EVALUATION DONE BY THE MODEL OPENAI-OSS....\n")
    # print(eval_response_llm3['answer'])











