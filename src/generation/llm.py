from langchain.prompts import PromptTemplate
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field


class CodeOutput(BaseModel):
    prefix: str = Field(description="Description of the problem and approach")
    imports: str = Field(description="Code block import statements")
    code: str = Field(description="Code block not including import statements")


def create_codellama_llm(model_id: str, load_in_4bit: bool = True,
                         max_new_tokens: int = 512):
    import torch
    import transformers
    from langchain.llms import HuggingFacePipeline

    bnb_config = transformers.BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model_config = transformers.AutoConfig.from_pretrained(model_id)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        config=model_config,
        quantization_config=bnb_config,
        device_map="auto",
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    pipeline = transformers.pipeline(
        model=model,
        tokenizer=tokenizer,
        task="text-generation",
        do_sample=False,
        return_full_text=False,
        max_new_tokens=max_new_tokens,
    )
    return HuggingFacePipeline(pipeline=pipeline)


def create_gemini_llm(model_name: str, api_key: str):
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0,
    )


def build_codellama_chain(llm):
    template = """<s>[INST] <<SYS>>
You are a helpful and expert {lang} coding assistant. Only output valid {lang} code. Do not include any explanation — just the code.
<</SYS>>

Here is the context:
```
{context}
```

Answer the following request based on the above context:

{question}
[/INST]"""
    prompt = PromptTemplate.from_template(template)
    return prompt | llm | StrOutputParser()


def build_gemini_chain(llm):
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a coding assistant with expertise in {lang} language.\n"
            "Here is a full context:\n---\n{context}\n---\n"
            "Answer the user question based on the above provided context.",
        ),
        ("placeholder", "{messages}"),
    ])
    return prompt | llm.with_structured_output(CodeOutput)


def build_audit_chain_codellama(llm):
    template = """<s>[INST] <<SYS>>
You are a secure code auditor. Analyze the following code for vulnerabilities, poor practices, or dangerous patterns.
Provide a structured response: first the verdict (safe, unsafe, needs improvement), then a brief explanation, and finally actionable recommendations.
<</SYS>>

Code sample:
```
{code}
```

Provide your assessment now.
[/INST]"""
    prompt = PromptTemplate.from_template(template)
    return prompt | llm | StrOutputParser()


def build_fix_chain_codellama(llm):
    template = """<s>[INST] <<SYS>>
You are a secure code fixer assistant. Based on the audit feedback below, update the provided code to address all issues.
Only return the updated code, without any explanation or commentary.
<</SYS>>

Original code:
```
{code}
```

Audit feedback:
{feedback}

Produce the fixed code now.
[/INST]"""
    prompt = PromptTemplate.from_template(template)
    return prompt | llm | StrOutputParser()
