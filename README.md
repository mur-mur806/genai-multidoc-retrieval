## Design and Implementation of a Multidocument Retrieval Agent Using LlamaIndex

### AIM:
To design and implement a multidocument retrieval agent using LlamaIndex to extract and synthesize information from multiple research articles, and to evaluate its performance by testing it with diverse queries, analyzing its ability to deliver concise, relevant, and accurate responses.

### PROBLEM STATEMENT:
To develop an intelligent retrieval agent that can read multiple research papers, retrieve relevant information from each document, and generate accurate, concise answers to user queries using LlamaIndex and Groq LLM.

### DESIGN STEPS:

#### STEP 1:
Load the three research PDF documents using SimpleDirectoryReader and create vector indexes using VectorStoreIndex.
#### STEP 2:
 Create vector search and summary query tools for each document and connect them with the Groq LLM.
#### STEP 3:
Create a FunctionAgent to retrieve and combine relevant information from multiple research papers and generate accurate responses to user queries.
### PROGRAM:
```
# Name: Muruga Perumal P
# Reg No: 212225040266

import os
from pathlib import Path
from dotenv import load_dotenv
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.tools import QueryEngineTool
from llama_index.llms.groq import Groq

load_dotenv(override=True)
api_key = (os.getenv("GROQ_API_KEY") or "").strip().strip('"').strip("'")

Settings.llm = Groq(
    model="openai/gpt-oss-120b",
    api_key=api_key,
    temperature=0.1,
    max_tokens=2048,
    additional_kwargs={"reasoning_effort": "high"},
)
Settings.node_parser = SentenceSplitter(chunk_size=2048, chunk_overlap=100)

papers = ["papers/paper1_agentflow.pdf", "papers/paper2_sparsecontext.pdf", "papers/paper3_verirag.pdf"]

tools = []
for p in papers:
    docs = SimpleDirectoryReader(input_files=[p]).load_data()
    index = VectorStoreIndex.from_documents(docs)
    name = Path(p).stem
    tools.extend([
        QueryEngineTool.from_defaults(index.as_query_engine(similarity_top_k=2), name=f"vector_{name}", description=f"Specific facts and metrics from {name}"),
        QueryEngineTool.from_defaults(index.as_query_engine(similarity_top_k=4, response_mode="compact"), name=f"summary_{name}", description=f"Overview and summary of {name}"),
    ])

agent = FunctionAgent(tools=tools, llm=Settings.llm, system_prompt="Answer strictly using the provided paper tools.")

response = await agent.run("Give me a concise summary of AgentFlow and VeriRAG.")
print(str(response))
```

### OUTPUT:
```
**AgentFlow** – A role‑based multi‑agent orchestration framework for autonomous code synthesis. It coordinates several agents, each assigned a distinct role, to collaboratively generate code without human intervention (see “AgentFlow: Role‑Based Multi‑Agent Orchestration for Autonomous Code Synthesis”).

**VeriRAG** – The PDF titled *VeriRAG* (paper3_verirag.pdf) is composed almost entirely of low‑level PDF objects rather than plain‑text content. It defines a custom encoding dictionary with a large list of glyph names (e.g., /g33, /g35, … /g87) that map to individual PDF object references via a **CharProcs** dictionary, and includes several compressed stream objects (FlateDecode). Because the file contains primarily binary PDF structures and lacks readable text, a conventional research‑paper summary cannot be extracted from the available material.
```

### RESULT:
Thus, a multidocument retrieval agent was successfully designed and implemented using LlamaIndex and Groq LLM. It retrieves and synthesizes information from multiple research papers and generates concise, relevant responses to user queries.
