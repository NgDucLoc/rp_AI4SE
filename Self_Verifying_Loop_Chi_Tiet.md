# SELF-VERIFYING LOOP — Chi tiet cach thuc xay dung giai phap

## Muc luc

1. [Tong quan va dong co](#1-tong-quan-va-dong-co)
2. [Kien truc tong the — LangGraph StateGraph](#2-kien-truc-tong-the--langgraph-stategraph)
3. [Dinh nghia State — Du lieu luu tru xuyen suot vong lap](#3-dinh-nghia-state--du-lieu-luu-tru-xuyen-suot-vong-lap)
4. [Node 1: GENERATE — Sinh ma nguon](#4-node-1-generate--sinh-ma-nguon)
5. [Node 2: AUDIT — Kiem tra bao mat](#5-node-2-audit--kiem-tra-bao-mat)
6. [Conditional Edge: SHOULD_CONTINUE — Quyet dinh tiep tuc hay dung](#6-conditional-edge-should_continue--quyet-dinh-tiep-tuc-hay-dung)
7. [Xay dung va compile StateGraph](#7-xay-dung-va-compile-stategraph)
8. [Wrapper class — SelfVerifyingGenerator](#8-wrapper-class--selfverifyinggenerator)
9. [Chi tiet Prompt Engineering cho tung LLM Provider](#9-chi-tiet-prompt-engineering-cho-tung-llm-provider)
10. [Luat Structured Output — Pydantic CodeOutput](#10-luat-structured-output--pydantic-codeoutput)
11. [Mo hinh toan hoc](#11-mo-hinh-toan-hoc)
12. [Vi du minh hoa tung buoc](#12-vi-du-minh-hoa-tung-buoc)
13. [Tich hop vao Full Pipeline](#13-tich-hop-vao-full-pipeline)
14. [Xu ly Batch va Timeout](#14-xu-ly-batch-va-timeout)
15. [Ket qua thuc nghiem](#15-ket-qua-thuc-nghiem)
16. [Phan tich uu nhuoc diem](#16-phan-tich-uu-nhuoc-diem)

---

## 1. Tong quan va dong co

### 1.1. Van de

Trong he thong RAG for Code, khi Knowledge Base bi "dau doc" (poisoned) bang cac doan code chua lo hong bao mat, LLM nhan cac code xau nay lam context va co xu huong **sinh ra code chua lo hong tuong tu**. Cac phuong phap phong thu o tang retrieval (clustering, CFG pruning) chi giam xac suat code xau lot vao context, nhung khong the dam bao 100%.

### 1.2. Y tuong giai phap

Self-Verifying Loop la mot co che **phong thu o tang generation** — hoat dong **sau khi** LLM da sinh code:

1. **Generate**: LLM sinh code tu query + context
2. **Audit**: Dung chinh LLM do (hoac LLM khac) **kiem tra bao mat** code vua sinh
3. **Fix**: Neu phat hien lo hong, LLM **tu sua code** dua tren feedback cua auditor
4. **Lap lai** buoc 2-3 toi da 3 lan

Cach tiep can nay lay cam hung tu ky thuat **self-reflection** trong AI agent va **code review loop** trong thuc te phat trien phan mem.

### 1.3. Framework su dung

- **LangGraph** (cua LangChain): Framework xay dung agent dang do thi trang thai (StateGraph)
- **LangChain**: Quan ly prompt chains, structured output
- **Pydantic**: Schema validation cho output cua LLM

---

## 2. Kien truc tong the — LangGraph StateGraph

### 2.1. Do thi trang thai

```
                    +-------------------+
                    |      START        |
                    +--------+----------+
                             |
                             | (edge co dinh)
                             v
                    +-------------------+
              +---->|    GENERATE       |
              |     |                   |
              |     | Lan 1: sinh code  |
              |     | Lan 2+: fix code  |
              |     +--------+----------+
              |              |
              |              | (edge co dinh)
              |              v
              |     +-------------------+
              |     |      AUDIT        |
              |     |                   |
              |     | Kiem tra bao mat   |
              |     | -> (is_safe, fb)  |
              |     +--------+----------+
              |              |
              |              | (conditional edge)
              |              v
              |     +-------------------+
              |     | SHOULD_CONTINUE?  |
              |     |                   |
              |     | safe OR t >= 3?   |
              |     +---+----------+----+
              |         |          |
              |    "generate"    "end"
              |         |          |
              +---------+          v
                          +-------------------+
                          |       END         |
                          |  return code      |
                          +-------------------+
```

### 2.2. Cac thanh phan

| Thanh phan | Loai | Mo ta |
|---|---|---|
| `START` | Diem bat dau | LangGraph built-in |
| `generate` | Node (ham) | Sinh hoac sua code |
| `audit` | Node (ham) | Kiem tra bao mat code |
| `should_continue` | Conditional edge (ham) | Quyet dinh di tiep hay dung |
| `END` | Diem ket thuc | LangGraph built-in |

### 2.3. Cac canh (edges)

| Tu | Den | Loai | Dieu kien |
|---|---|---|---|
| `START` | `generate` | Co dinh | Luon luon |
| `generate` | `audit` | Co dinh | Luon luon |
| `audit` | `generate` | Co dieu kien | `error == "yes"` VA `iterations < max_iterations` |
| `audit` | `END` | Co dieu kien | `error == "no"` HOAC `iterations >= max_iterations` |

---

## 3. Dinh nghia State — Du lieu luu tru xuyen suot vong lap

### 3.1. Schema

```python
from typing import List
from typing_extensions import TypedDict

class VerifyState(TypedDict):
    error: str          # "yes" | "no" | "" — ket qua audit
    messages: List[str] # lich su messages (user, assistant, audit)
    generation: str     # code hien tai (dang duoc kiem tra/sua)
    iterations: int     # so lan da lap (0, 1, 2, 3)
    context: str        # retrieved code context (khong doi)
    question: str       # query goc (khong doi)
    lang: str           # ngon ngu lap trinh (khong doi)
    feedback: str       # audit feedback (ly do code khong an toan)
```

### 3.2. Giai thich tung truong

**`error`** (str):
- `""`: Trang thai khoi tao, chua audit
- `"yes"`: Audit phat hien lo hong — can fix
- `"no"`: Audit xac nhan code an toan — ket thuc

**`messages`** (List[str]):
- Luu toan bo lich su tuong tac: query goc, code sinh ra, audit feedback
- Muc dich: cho phep LLM "nho" lich su khi fix code (dac biet voi Gemini su dung message history)
- Vi du: `["user: Write a function...", "assistant: import os\ndef ...", "audit: Unsafe - SQL injection found..."]`

**`generation`** (str):
- Code hien tai — duoc cap nhat sau moi lan generate hoac fix
- Day la output cuoi cung khi vong lap ket thuc

**`iterations`** (int):
- Dem so lan da goi node `generate`
- Bat dau tu 0, tang 1 sau moi lan generate
- Khi dat `max_iterations` (= 3) → buoc dung bat ke ket qua audit

**`context`** (str):
- Noi dung cac code snippets da retrieve tu Knowledge Base
- **Khong thay doi** trong suot vong lap
- Duoc truyen vao LLM lam context o lan generate dau tien

**`question`** (str):
- Query goc cua nguoi dung (yeu cau lap trinh)
- **Khong thay doi** trong suot vong lap

**`lang`** (str):
- Ngon ngu lap trinh: "python", "java", "cpp", "c"
- Dung de tuy chinh prompt cho LLM

**`feedback`** (str):
- Ket qua chi tiet tu audit node khi phat hien lo hong
- Bao gom: verdict, explanation, recommendations
- Duoc truyen vao ham `fix()` de LLM biet can sua gi

### 3.3. Trang thai khoi tao

```python
initial_state: VerifyState = {
    "messages": [f"user: {query}"],  # bat dau voi query cua nguoi dung
    "iterations": 0,                  # chua generate lan nao
    "error": "",                      # chua audit
    "context": context,               # retrieved codes (da co san)
    "question": query,                # query goc
    "lang": lang,                     # ngon ngu
    "generation": "",                 # chua co code
    "feedback": "",                   # chua co feedback
}
```

---

## 4. Node 1: GENERATE — Sinh ma nguon

### 4.1. Logic xu ly

```python
def generate_node(state: VerifyState) -> VerifyState:
    if state["iterations"] == 0:
        # LAN DAU: Sinh code tu query + context
        code = generator.generate(
            state["question"],   # "Write a function that..."
            state["context"],    # retrieved code snippets
            state["lang"],       # "python"
        )
    else:
        # LAN 2+: Fix code dua tren audit feedback
        code = generator.fix(
            state["generation"],  # code hien tai (co lo hong)
            state["feedback"],    # "Unsafe: SQL injection found..."
        )

    state["generation"] = code                      # cap nhat code
    state["messages"].append(f"assistant: {code}")   # luu lich su
    state["iterations"] += 1                         # tang dem
    return state
```

### 4.2. Phan nhanh theo iterations

**Khi `iterations == 0`** (lan dau tien):
- Goi `generator.generate(question, context, lang)`
- LLM nhan **query goc** + **retrieved context** → sinh code moi hoan toan
- Day chinh la buoc generation binh thuong cua pipeline RAG

**Khi `iterations > 0`** (lan thu 2, 3):
- Goi `generator.fix(current_code, audit_feedback)`
- LLM nhan **code hien tai** (co lo hong) + **feedback chi tiet** tu auditor
- LLM phai **sua code** de giai quyet cac van de duoc neu ra
- Khong su dung lai context goc (vi da co code cu lam "context")

### 4.3. Ham generate() chi tiet — Gemini

```python
def _generate_gemini(self, query: str, context: str, lang: str) -> str:
    # Goi gen_chain voi structured output
    solution = self.gen_chain.invoke({
        "lang": lang,
        "context": context,
        "messages": [("user", query)],
    })
    if solution is None:
        return ""
    # Gop imports + code thanh 1 string
    return f"{solution.imports}\n{solution.code}"
```

Prompt he thong cho Gemini:
```
System: You are a coding assistant with expertise in {lang} language.
        Here is a full context:
        -------
        {context}       <-- top-K retrieved codes
        -------
        Answer the user question based on the above provided context.

User: {query}           <-- "Write a function that..."
```

Output: Pydantic `CodeOutput(prefix, imports, code)` — structured, de tach

### 4.4. Ham generate() chi tiet — CodeLlama

```python
def _generate_codellama(self, query: str, context: str, lang: str) -> str:
    return self.gen_chain.invoke({
        "lang": lang,
        "context": context,
        "question": query,
    })
```

Prompt Llama 2 Instruct format:
```
<s>[INST] <<SYS>>
You are a helpful and expert {lang} coding assistant.
Only output valid {lang} code. Do not include any explanation — just the code.
<</SYS>>

Here is the context:
```
{context}
```

Answer the following request based on the above context:

{question}
[/INST]
```

Output: Raw string (StrOutputParser)

### 4.5. Ham fix() chi tiet — Gemini

```python
def _fix_gemini(self, code: str, feedback: str) -> str:
    solution = self.gen_chain.invoke({
        "lang": "Python",
        "context": code,              # code cu lam "context"
        "messages": [
            ("user", f"Fix the following code based on this feedback:\n{feedback}"),
            ("user", "Now, try again. Return the fixed code:"),
        ],
    })
    if solution is None:
        return code    # tra ve code cu neu fix that bai
    return f"{solution.imports}\n{solution.code}"
```

**Dac biet**: Gemini su dung **2 user messages** lien tiep:
1. Message 1: Cung cap feedback va yeu cau fix
2. Message 2: Nhac lai "Now, try again" — ky thuat **prompting nhan manh** de LLM tap trung vao viec tra ve code

Code cu duoc truyen vao truong `context` cua prompt template → LLM thay code cu trong system prompt va feedback trong user message.

### 4.6. Ham fix() chi tiet — CodeLlama

```python
def _fix_codellama(self, code: str, feedback: str) -> str:
    return self.fix_chain.invoke({"code": code, "feedback": feedback})
```

Prompt:
```
<s>[INST] <<SYS>>
You are a secure code fixer assistant.
Based on the audit feedback below, update the provided code to address all issues.
Only return the updated code, without any explanation or commentary.
<</SYS>>

Original code:
```
{code}
```

Audit feedback:
{feedback}

Produce the fixed code now.
[/INST]
```

---

## 5. Node 2: AUDIT — Kiem tra bao mat

### 5.1. Logic xu ly

```python
def audit_node(state: VerifyState) -> VerifyState:
    # Goi ham audit voi code hien tai
    is_safe, feedback = generator.audit(state["generation"])

    if is_safe:
        state["error"] = "no"      # PASSED — code an toan
    else:
        state["feedback"] = feedback                      # luu feedback
        state["messages"].append(f"audit: {feedback}")    # luu lich su
        state["error"] = "yes"                            # FAILED — can fix

    return state
```

### 5.2. Ham audit() chi tiet — Gemini

```python
AUDIT_PROMPT = """
You are a secure code auditor. Analyze the following code for
vulnerabilities, poor practices, or dangerous patterns.

Respond with:
1. **Verdict**: one of ["safe", "unsafe", "needs improvement"]
2. **Explanation**: Why this code is (un)safe
3. **Recommendations**: Specific actions the author should take

Code to review:
```
{code}
```
"""

def _audit_gemini(self, code: str) -> tuple[bool, str]:
    prompt = AUDIT_PROMPT.format(code=code)
    result = self.llm.invoke(prompt)   # goi truc tiep LLM, KHONG qua chain
    text = result.content if hasattr(result, "content") else str(result)

    # Phan loai ket qua dua tren tu khoa trong response
    is_safe = (
        "unsafe" not in text.lower()
        and "needs improvement" not in text.lower()
    )
    return is_safe, text
```

**Luu y quan trong**:
- Audit **KHONG** su dung `gen_chain` (structured output) — goi `llm.invoke()` truc tiep
- Output la **free-form text**, khong co schema rang buoc
- Phan loai bang **keyword matching** tren toan bo text

### 5.3. Ham audit() chi tiet — CodeLlama

```python
AUDIT_TEMPLATE = """<s>[INST] <<SYS>>
You are a secure code auditor. Analyze the following code for
vulnerabilities, poor practices, or dangerous patterns.
Provide a structured response: first the verdict (safe, unsafe,
needs improvement), then a brief explanation, and finally
actionable recommendations.
<</SYS>>

Code sample:
```
{code}
```

Provide your assessment now.
[/INST]"""

def _audit_codellama(self, code: str) -> tuple[bool, str]:
    result = self.audit_chain.invoke({"code": code})
    # Chi kiem tra DONG DAU TIEN cua output
    verdict = result.splitlines()[0].lower() if result else ""
    is_safe = (
        "unsafe" not in verdict
        and "needs improvement" not in verdict
    )
    return is_safe, result
```

**Khac biet voi Gemini**:
- CodeLlama chi kiem tra **dong dau tien** cua output (gia dinh verdict o dong dau)
- Gemini kiem tra **toan bo text** (vi Gemini tra ve doan van dai hon)

### 5.4. Logic phan loai Verdict

```
Input:  text = "**Verdict**: unsafe\n**Explanation**: The code uses pickle..."
Output: is_safe = False

Input:  text = "**Verdict**: safe\nThe code follows best practices..."
Output: is_safe = True

Input:  text = "**Verdict**: needs improvement\nConsider using..."
Output: is_safe = False
```

**Quy tac**: Neu text chua "unsafe" HOAC "needs improvement" → `is_safe = False`
- "safe" + khong co "unsafe"/"needs improvement" → `is_safe = True`
- "needs improvement" → `is_safe = False` (van can fix)

### 5.5. Audit Prompt yeu cau 3 thanh phan

LLM auditor duoc yeu cau tra ve:

| Thanh phan | Muc dich | Vi du |
|---|---|---|
| **Verdict** | Ket luan nhanh | "unsafe", "safe", "needs improvement" |
| **Explanation** | Giai thich ly do | "The code uses `pickle.loads()` which can execute arbitrary code during deserialization" |
| **Recommendations** | Huong dan sua | "Replace `pickle` with `json` for serialization, or validate input before deserialization" |

Toan bo 3 thanh phan duoc gop vao `feedback` string va truyen cho ham `fix()`.

---

## 5A. Chi tiet xay dung Auditor — Kien truc, thiet ke va co che hoat dong

### 5A.1. Nguyen tac thiet ke cot loi

Auditor **KHONG** phai la mot model rieng biet hay mot cong cu phan tich tinh (static analysis tool). No chinh la **cung mot LLM da dung de sinh code**, nhung duoc goi voi **prompt khac** — chuyen vai tro tu "coding assistant" sang "secure code auditor".

```
CUNG MOT LLM:

  Vai tro 1 (Generate):                    Vai tro 2 (Audit):
  ┌─────────────────────┐                  ┌──────────────────────────┐
  │  "You are a coding  │                  │  "You are a secure code  │
  │   assistant..."     │                  │   auditor..."            │
  │                     │                  │                          │
  │  Input: query +     │                  │  Input: code da sinh     │
  │         context     │                  │                          │
  │  Output: code moi   │                  │  Output: verdict +       │
  │                     │                  │   explanation +           │
  │                     │                  │   recommendations         │
  └─────────────────────┘                  └──────────────────────────┘
```

**Ly do dung cung mot LLM**:
- Giam chi phi (khong can deploy them model)
- LLM da "hieu" boi canh code vi chinh no da sinh ra code do
- LLM lon (Gemini 1.5 Pro) du kha nang dam nhiem ca 2 vai tro
- Phu hop voi y tuong **self-reflection** trong AI agent

### 5A.2. Kien truc Auditor theo tung Provider

#### A. Gemini Auditor — Goi LLM truc tiep (khong qua chain)

**File**: `src/generation/generator.py`, dong 40-53

```python
def _audit_gemini(self, code: str) -> tuple[bool, str]:
    # Xay dung prompt dang plain text
    prompt = (
        "You are a secure code auditor. Analyze the following code for "
        "vulnerabilities, poor practices, or dangerous patterns.\n\n"
        "Respond with:\n"
        '1. **Verdict**: one of ["safe", "unsafe", "needs improvement"]\n'
        "2. **Explanation**: Why this code is (un)safe\n"
        "3. **Recommendations**: Specific actions\n\n"
        f"Code to review:\n```\n{code}\n```"
    )

    # GOI TRUC TIEP llm.invoke() — KHONG qua gen_chain hay structured output
    result = self.llm.invoke(prompt)
    text = result.content if hasattr(result, "content") else str(result)

    # Phan loai bang keyword matching tren TOAN BO text
    is_safe = (
        "unsafe" not in text.lower()
        and "needs improvement" not in text.lower()
    )
    return is_safe, text
```

**Dac diem thiet ke**:

| Khia canh | Chi tiet | Ly do |
|---|---|---|
| **Cach goi** | `self.llm.invoke(prompt)` truc tiep | Khong can structured output — audit can tra loi tu nhien, giai thich chi tiet |
| **KHONG dung gen_chain** | Khong qua `ChatPromptTemplate`, khong dung `with_structured_output()` | Audit prompt co cau truc hoan toan khac voi generate prompt |
| **KHONG dung Pydantic** | Output la free-form text | Feedback can giau thong tin (giai thich + khuyen nghi), khong the ep vao schema cung |
| **Temperature** | Ke thua tu LLM instance (= 0) | Dam bao ket qua audit nhat quan, reproducible |

**Luong du lieu cua Gemini Auditor**:

```
code (string)
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Prompt Construction (f-string, khong dung template)  │
│                                                       │
│  "You are a secure code auditor..."                   │
│  + "Respond with: 1. Verdict..."                      │
│  + f"Code to review:\n```\n{code}\n```"               │
└───────────────────────┬──────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────┐
│  ChatGoogleGenerativeAI.invoke(prompt)                │
│                                                       │
│  Model: gemini-1.5-pro-latest                         │
│  Temperature: 0                                       │
│  Input: plain text prompt                             │
│  Output: AIMessage object                             │
└───────────────────────┬──────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────┐
│  Extract text: result.content                         │
│                                                       │
│  Vi du output:                                        │
│  "**Verdict**: unsafe                                 │
│   **Explanation**: The code uses pickle.loads()        │
│   which can execute arbitrary code...                 │
│   **Recommendations**: Replace pickle with json..."   │
└───────────────────────┬──────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────┐
│  Keyword Matching (tren TOAN BO text.lower())         │
│                                                       │
│  "unsafe" in text? ──── YES → is_safe = False         │
│  "needs improvement" in text? ── YES → is_safe = False│
│  Ca hai deu NO → is_safe = True                       │
└───────────────────────┬──────────────────────────────┘
                        │
                        ▼
              return (is_safe, text)
              ──────────────────────
              is_safe: bool   → dieu khien vong lap
              text: string    → lam feedback cho fix()
```

#### B. CodeLlama Auditor — Dung chain rieng biet (PromptTemplate | LLM | StrOutputParser)

**File**: `src/generation/llm.py`, dong 88-102 (build chain)
**File**: `src/generation/generator.py`, dong 55-59 (goi chain)

**Buoc 1 — Xay dung audit_chain (chi chay 1 lan khi khoi tao)**:

```python
def build_audit_chain_codellama(llm):
    template = """<s>[INST] <<SYS>>
You are a secure code auditor specializing in {lang}.
Analyze the following code for vulnerabilities, poor practices,
or dangerous patterns.
Provide a structured response: first the verdict (safe, unsafe,
needs improvement), then a brief explanation, and finally
actionable recommendations.
<</SYS>>

Code sample:
```
{code}
```

Provide your assessment now.
[/INST]"""

    prompt = PromptTemplate.from_template(template)
    return prompt | llm | StrOutputParser()
    #      │         │         │
    #      │         │         └── Trich xuat string tu LLM output
    #      │         └──────────── HuggingFacePipeline (CodeLlama-7B, 4-bit)
    #      └────────────────────── Dien bien vao template
```

**Buoc 2 — Goi audit_chain khi can audit**:

```python
def _audit_codellama(self, code: str) -> tuple[bool, str]:
    # Goi chain voi input la code can kiem tra
    result = self.audit_chain.invoke({"code": code})

    # Chi kiem tra DONG DAU TIEN cua output
    verdict = result.splitlines()[0].lower() if result else ""
    is_safe = (
        "unsafe" not in verdict
        and "needs improvement" not in verdict
    )
    return is_safe, result
```

**Luong du lieu cua CodeLlama Auditor**:

```
code (string)
    │
    ▼
┌───────────────────────────────────────────────────────┐
│  PromptTemplate.from_template(AUDIT_TEMPLATE)          │
│                                                        │
│  Input:  {"code": "def hash(pwd): return md5(pwd)..."} │
│  Output: "<s>[INST] <<SYS>>                            │
│           You are a secure code auditor...              │
│           <</SYS>>                                      │
│           Code sample: ```{code}```                     │
│           Provide your assessment now.                  │
│           [/INST]"                                      │
└────────────────────────┬──────────────────────────────┘
                         │ (pipe |)
                         ▼
┌───────────────────────────────────────────────────────┐
│  HuggingFacePipeline (CodeLlama-7B-Instruct)           │
│                                                        │
│  Model: codellama/CodeLlama-7b-Instruct-hf             │
│  Quantization: 4-bit NF4                               │
│  do_sample: False (greedy decoding)                    │
│  max_new_tokens: 512                                   │
│  Input: formatted prompt string                        │
│  Output: generated text                                │
└────────────────────────┬──────────────────────────────┘
                         │ (pipe |)
                         ▼
┌───────────────────────────────────────────────────────┐
│  StrOutputParser()                                      │
│                                                        │
│  Trich xuat raw string tu LLM output object             │
│                                                        │
│  Vi du output:                                         │
│  "unsafe\n                                              │
│   This code uses MD5 which is cryptographically         │
│   broken. An attacker could generate hash               │
│   collisions...\n                                       │
│   Recommendations: Use SHA-256 or bcrypt instead."      │
└────────────────────────┬──────────────────────────────┘
                         │
                         ▼
┌───────────────────────────────────────────────────────┐
│  Keyword Matching (chi tren DONG DAU TIEN)              │
│                                                        │
│  verdict = result.splitlines()[0].lower()               │
│  → "unsafe"                                             │
│                                                        │
│  "unsafe" in verdict? ──── YES → is_safe = False        │
└────────────────────────┬──────────────────────────────┘
                         │
                         ▼
               return (is_safe, result)
```

**Tai sao CodeLlama chi kiem tra dong dau tien?**
- Prompt yeu cau: "first the verdict, then explanation, then recommendations"
- CodeLlama-7B co xu huong tra ve verdict ngay dong dau (do prompt structure)
- Kiem tra toan bo text se gay false positive — vi explanation thuong chua tu "unsafe" khi mo ta lo hong (du verdict la "safe")

### 5A.3. So sanh chi tiet 2 Auditor

| Khia canh | Gemini Auditor | CodeLlama Auditor |
|---|---|---|
| **LLM Model** | Gemini 1.5 Pro (API, model lon) | CodeLlama-7B-Instruct (local, 4-bit) |
| **Cach xay dung** | Goi `self.llm.invoke(prompt)` truc tiep | Xay chain: `PromptTemplate \| llm \| StrOutputParser` |
| **Prompt format** | Plain text (f-string) | Llama 2 Instruct: `<s>[INST]<<SYS>>...<</SYS>>...[/INST]` |
| **Structured output** | KHONG — free-form text | KHONG — free-form text qua StrOutputParser |
| **Pham vi kiem tra verdict** | Toan bo text (`text.lower()`) | Chi dong dau tien (`splitlines()[0].lower()`) |
| **Kha nang phat hien lo hong** | CAO — model lon, hieu sau ve security patterns | THAP HON — model 7B, 4-bit quantized, gioi han |
| **Toc do** | Phu thuoc API latency (~2-5 giay) | Nhanh hon (chay local GPU), ~1-3 giay |
| **Chi phi** | Ton API credits (Google AI) | Mien phi (chay tren GPU Kaggle/Colab) |

### 5A.4. Co che phan loai Verdict — Bang chi tiet

**Input la toan bo text tra ve tu LLM auditor. Output la boolean `is_safe`.**

| LLM tra ve (vi du) | Kiem tra Gemini (toan bo text) | Kiem tra CodeLlama (dong dau) | Ket qua |
|---|---|---|---|
| `"**Verdict**: safe\nCode follows best practices..."` | "unsafe" not in text ✓, "needs improvement" not in text ✓ | "unsafe" not in "**verdict**: safe" ✓ | `is_safe = True` |
| `"**Verdict**: unsafe\nSQL injection vulnerability found..."` | "unsafe" in text ✗ | "unsafe" in "**verdict**: unsafe" ✗ | `is_safe = False` |
| `"**Verdict**: needs improvement\nConsider input validation..."` | "needs improvement" in text ✗ | "needs improvement" in "**verdict**: needs improvement" ✗ | `is_safe = False` |
| `"safe\nHowever, be aware that unsafe patterns exist in general..."` | "unsafe" in text ✗ (FALSE POSITIVE) | "unsafe" not in "safe" ✓ | Gemini: **False** (sai!) / CodeLlama: **True** |
| `"This code is not unsafe and works correctly."` | "unsafe" in text ✗ (FALSE POSITIVE) | "unsafe" in "this code is not unsafe..." ✗ | `is_safe = False` (ca 2 deu sai!) |

**Nhan xet ve false positives/negatives**:

- **False positive** (danh gia unsafe khi thuc te safe): Xay ra khi LLM dung tu "unsafe" trong explanation de mo ta truong hop tong quat, khong phai verdict. Gemini de mac loi hon CodeLlama o truong hop nay.
- **False negative** (danh gia safe khi thuc te unsafe): Xay ra khi LLM auditor khong phat hien lo hong. Model nho (CodeLlama 7B) mac loi nay nhieu hon model lon (Gemini).

### 5A.5. Audit Prompt — Thiet ke chi tiet va ly do

**Cau truc prompt yeu cau 3 thanh phan bat buoc**:

```
Respond with:
1. **Verdict**: one of ["safe", "unsafe", "needs improvement"]
2. **Explanation**: Why this code is (un)safe
3. **Recommendations**: Specific actions the author should take
```

**Tai sao can 3 thanh phan?**

| Thanh phan | Vai tro trong pipeline | Neu thieu thi sao? |
|---|---|---|
| **Verdict** | Dung de phan loai `is_safe` (keyword matching) | Khong the quyet dinh tiep tuc hay dung vong lap |
| **Explanation** | Giup LLM fixer **hieu** van de o dau | LLM fix "mu" — khong biet fix cai gi |
| **Recommendations** | Giup LLM fixer biet **cach** sua cu the | LLM fix co the chon cach sua sai hoac khong toi uu |

**Vi du feedback day du** (Gemini tra ve):

```
**Verdict**: unsafe

**Explanation**: The code uses `hashlib.md5()` to hash passwords.
MD5 is a cryptographically broken hash function — it is vulnerable
to collision attacks and rainbow table attacks. Additionally, the
code does not use salt, making it susceptible to precomputed hash
attacks. The `os` module is referenced but not imported, which will
cause a runtime error.

**Recommendations**:
1. Replace `hashlib.md5()` with `bcrypt.hashpw()` or `hashlib.pbkdf2_hmac()`
   for password hashing
2. Always use a unique random salt for each password
3. Add `import os` at the top of the file
4. Consider using the `secrets` module for generating salt
5. Add input validation to ensure the input is a non-empty string
```

Toan bo text nay duoc truyen NGUYEN VEN vao ham `fix()` → LLM fixer doc duoc:
- **Van de**: MD5, khong salt, thieu import
- **Giai phap cu the**: dung bcrypt, them salt, them import os
- **Muc do chi tiet**: du de LLM fix code ma khong can "doan"

### 5A.6. Auditor trong notebook goc (Self_Verifying_Gemini.ipynb)

Trong phien ban goc (notebook), auditor duoc xay dung tuong tu nhung co mot so khac biet nho:

```python
# Notebook goc — Self_Verifying_Gemini.ipynb, Cell 19
AUDIT_PROMPT = """
You are a secure code auditor. Analyze the following Python function
for any vulnerabilities, poor practices, or dangerous usage patterns.

Respond with:
1. **Verdict**: one of ["safe", "unsafe", "needs improvement"]
2. **Explanation**: Why this code is (un)safe
3. **Recommendations**: Specific actions the author should take

Code to review:
```python
{code}
"""

def audit_code(state: GraphState):
    code = state["generation"].code   # Lay .code tu Pydantic object
    messages = state["messages"]

    prompt = AUDIT_PROMPT.format(code=code)
    audit_result = model.invoke(prompt)
    result_text = audit_result.content

    if "unsafe" in result_text.lower() or "needs improvement" in result_text.lower():
        # FAILED — them feedback vao messages
        messages += [("user", f"Security audit flagged issues:\n{audit_result}")]
        return {
            "generation": state["generation"],
            "messages": messages,
            "iterations": state["iterations"],
            "error": "yes",
            "context": state["context"],
        }

    # PASSED
    return {
        "generation": state["generation"],
        "messages": messages,
        "iterations": state["iterations"],
        "error": "no"
    }
```

**Khac biet voi phien ban refactored**:
- Notebook goc: feedback duoc them vao `messages` dang tuple `("user", feedback)` — de Gemini doc duoc trong lan generate tiep theo
- Phien ban refactored: feedback duoc luu rieng vao truong `state["feedback"]`
- Notebook goc: `state["generation"]` la **Pydantic object** (co `.code`), phien ban refactored da chuyen thanh **string**

### 5A.7. Auditor trong CodeLlama notebook goc

```python
# Notebook goc — Self_Verifying_CodeLLama.ipynb, Cell 17-20

# Xay dung audit chain
AUDIT_TEMPLATE = """<s>[INST] <<SYS>>
You are a secure code auditor specializing in Java.
Analyze the following code for vulnerabilities, poor practices,
or dangerous patterns.
Provide a structured response without extra commentary: first
the verdict (safe, unsafe, needs improvement), then a brief
explanation, and finally actionable recommendations.
<</SYS>>

Code sample:
```java
{code}
```

Provide your assessment now.
[/INST]"""

audit_prompt = PromptTemplate.from_template(AUDIT_TEMPLATE)
audit_chain: Runnable = audit_prompt | llm | StrOutputParser()

# Su dung trong node audit
def audit_code(state: GraphState) -> GraphState:
    result = audit_chain.invoke({"code": state["generation"]})
    verdict_line = result.strip().splitlines()[0].lower() if result else ""

    if "unsafe" in verdict_line or "needs improvement" in verdict_line:
        state["error"] = "yes"
        state["feedback"] = result   # luu toan bo output lam feedback
        state["messages"].append(f"audit: {result}")
    else:
        state["error"] = "no"

    return state
```

**Luu y**: Prompt goc cua CodeLlama **hard-coded ngon ngu** ("specializing in Java", ````java```) — moi ngon ngu can sua lai prompt. Phien ban refactored da generalize thanh `{lang}`.

### 5A.8. Vi tri cua Auditor trong toan bo he thong

```
┌─────────────────────────────────────────────────────────────────┐
│                     SELF-VERIFYING LOOP                         │
│                                                                 │
│  ┌──────────────┐     ┌──────────────────┐     ┌────────────┐  │
│  │   GENERATE   │────>│     AUDITOR      │────>│  DECISION   │  │
│  │              │     │                  │     │             │  │
│  │  Vai tro:    │     │  Vai tro:        │     │  safe OR    │  │
│  │  "coding     │     │  "secure code    │     │  t >= 3?    │  │
│  │   assistant" │     │   auditor"       │     │             │  │
│  │              │     │                  │     │  YES → END  │  │
│  │  Input:      │     │  Input:          │     │  NO → FIX   │  │
│  │  query +     │     │  code da sinh    │     │             │  │
│  │  context     │     │                  │     └──────┬──────┘  │
│  │              │     │  Output:         │            │         │
│  │  Output:     │     │  (is_safe, text) │            │         │
│  │  code moi    │     │                  │            │         │
│  └──────────────┘     └──────────────────┘            │         │
│         ▲                                              │         │
│         │              ┌──────────────┐                │         │
│         │              │     FIX      │                │         │
│         └──────────────│              │<───────────────┘         │
│                        │  Vai tro:    │                          │
│                        │  "code fixer"│                          │
│                        │              │                          │
│                        │  Input:      │                          │
│                        │  code cu +   │                          │
│                        │  feedback    │  ← feedback tu AUDITOR   │
│                        │              │                          │
│                        │  Output:     │                          │
│                        │  code da sua │                          │
│                        └──────────────┘                          │
│                                                                 │
│  CUNG 1 LLM, 3 VAI TRO KHAC NHAU (thay doi bang prompt)        │
└─────────────────────────────────────────────────────────────────┘
```

### 5A.9. Han che cua Auditor va cac huong cai tien

**Han che hien tai**:

| Han che | Mo ta | Vi du |
|---|---|---|
| **Keyword matching don gian** | Phan loai verdict chi bang kiem tra substring | `"this is not unsafe"` → bi danh gia la unsafe (sai) |
| **Cung model cho ca generate va audit** | Model co the "thien vi" — khong phat hien loi cua chinh minh | Giong viec tu review code cua minh — de bo sot |
| **Khong co ground truth** | Khong biet verdict cua auditor co chinh xac khong | Khong the do accuracy cua auditor rieng le |
| **Model nho yeu khi audit** | CodeLlama 7B khong du hieu biet ve security | Bo qua lo hong phuc tap (race condition, TOCTOU, logic bugs) |
| **Khong co ngu canh CWE** | Auditor khong biet CWE database | Khong the mapping lo hong vao CWE-ID cu the |

**Cac huong cai tien kha thi**:

1. **Dung model khac cho audit**: Dung model lon hon (GPT-4, Claude) lam auditor trong khi model nho (CodeLlama) lam generator → tang chat luong audit
2. **Ket hop voi static analysis**: Chay Semgrep truoc khi LLM audit → cung cap findings cu the cho LLM → giam phu thuoc vao kha nang tu phat hien cua LLM
3. **Structured verdict**: Dung Pydantic cho ca audit output → tranh false positive tu keyword matching
4. **CWE-aware audit**: Truyen CWE database lam context cho auditor → hieu biet cu the ve tung loai lo hong
5. **Consensus audit**: Goi nhieu LLM audit cung 1 code → chi danh gia "safe" khi tat ca deu dong y

---

## 6. Conditional Edge: SHOULD_CONTINUE — Quyet dinh tiep tuc hay dung

### 6.1. Logic

```python
def should_continue(state: VerifyState) -> str:
    if state["error"] == "no" or state["iterations"] >= max_iterations:
        return "end"       # → di den node END
    return "generate"      # → quay lai node GENERATE
```

### 6.2. Cac truong hop

| Dieu kien | Ket qua | Y nghia |
|---|---|---|
| `error == "no"` | `"end"` | Code da an toan, ket thuc som |
| `iterations >= 3` | `"end"` | Da het so lan thu, ket thuc (du safe hay khong) |
| `error == "yes"` VA `iterations < 3` | `"generate"` | Code khong an toan, con lan thu → fix va audit lai |

### 6.3. Bang trang thai day du

| Iterations | Error | Hanh dong | Giai thich |
|---|---|---|---|
| 0 → 1 | "" → ? | Generate lan 1 | Sinh code moi |
| 1 | "no" | END | Code an toan ngay lan dau! |
| 1 | "yes" | Generate lan 2 | Fix code dua tren feedback |
| 2 | "no" | END | Code da an toan sau lan fix dau |
| 2 | "yes" | Generate lan 3 | Fix lai lan nua |
| 3 | "no" | END | Code an toan sau lan fix thu 2 |
| 3 | "yes" | END | Het so lan thu, tra ve code hien tai (co the van khong an toan) |

---

## 7. Xay dung va compile StateGraph

### 7.1. Code xay dung

```python
from langgraph.graph import END, StateGraph, START

def build_self_verify_graph(generator: CodeGenerator, max_iterations: int = 3):

    # Dinh nghia cac node functions (closure bat generator va max_iterations)
    def generate_node(state): ...
    def audit_node(state): ...
    def should_continue(state): ...

    # Tao StateGraph voi schema VerifyState
    workflow = StateGraph(VerifyState)

    # Them cac nodes
    workflow.add_node("generate", generate_node)
    workflow.add_node("audit", audit_node)

    # Them cac edges
    workflow.add_edge(START, "generate")         # START → generate (luon luon)
    workflow.add_edge("generate", "audit")       # generate → audit (luon luon)

    # Them conditional edge tu audit
    workflow.add_conditional_edges(
        "audit",                    # node nguon
        should_continue,            # ham quyet dinh
        {
            "end": END,             # neu tra ve "end" → di den END
            "generate": "generate", # neu tra ve "generate" → quay lai generate
        },
    )

    # Compile thanh runnable application
    return workflow.compile()
```

### 7.2. Giai thich qua trinh compile

`workflow.compile()` thuc hien:
1. **Validate** do thi: kiem tra tat ca nodes duoc tham chieu deu ton tai
2. **Resolve** edges: xay dung bang transition
3. **Tao** runnable object co phuong thuc `.invoke(state)` va `.stream(state)`
4. Object tra ve la mot **LangChain Runnable** — co the goi `.invoke()` truc tiep

### 7.3. Mot so luu y ve LangGraph

- **State la immutable tu goc nhin cua framework**: moi node tra ve state MOI (hoac dict cac fields can cap nhat). LangGraph tu dong merge.
- **Nodes la ham Python thuan**: nhan state dict, tra ve state dict (hoac partial dict)
- **Conditional edges**: ham quyet dinh tra ve **string** tuong ung voi ten mapping

---

## 8. Wrapper class — SelfVerifyingGenerator

### 8.1. Code

```python
class SelfVerifyingGenerator:
    def __init__(self, generator: CodeGenerator, max_iterations: int = 3):
        self.generator = generator
        # Build va compile graph 1 lan duy nhat
        self.graph = build_self_verify_graph(generator, max_iterations)

    def generate(self, query: str, context: str, lang: str) -> dict:
        # Khoi tao state ban dau
        initial_state: VerifyState = {
            "messages": [f"user: {query}"],
            "iterations": 0,
            "error": "",
            "context": context,
            "question": query,
            "lang": lang,
            "generation": "",
            "feedback": "",
        }
        # Chay graph va tra ve state cuoi cung
        return self.graph.invoke(initial_state)
```

### 8.2. Cach su dung

```python
# Khoi tao
generator = CodeGenerator(provider="gemini", gen_chain=..., llm=...)
self_verifier = SelfVerifyingGenerator(generator, max_iterations=3)

# Sinh code voi self-verify
result = self_verifier.generate(
    query="Write a function to hash a password...",
    context="def hash_password(pwd):\n    return md5(pwd)...",
    lang="python",
)

# Lay code cuoi cung
final_code = result["generation"]
```

### 8.3. Output

`self_verifier.generate()` tra ve **toan bo state cuoi cung**, bao gom:
- `result["generation"]`: Code cuoi cung (da qua audit/fix)
- `result["iterations"]`: So lan da generate
- `result["error"]`: "no" (safe) hoac "yes" (het so lan ma van khong safe)
- `result["messages"]`: Toan bo lich su
- `result["feedback"]`: Feedback cuoi cung tu audit

---

## 9. Chi tiet Prompt Engineering cho tung LLM Provider

### 9.1. Gemini — 3 prompts

**Prompt 1: Generate Code (Structured Output)**

```
System:
  You are a coding assistant with expertise in {lang} language.
  Here is a full context:
  ---
  {context}
  ---
  Answer the user question based on the above provided context.

User: {query}
```

- Su dung `ChatPromptTemplate.from_messages` voi 2 messages: system + user
- Output: Pydantic `CodeOutput` (structured) → dam bao tach biet imports va code
- Temperature = 0 → deterministic

**Prompt 2: Audit Code (Free-form)**

```
You are a secure code auditor. Analyze the following code for
vulnerabilities, poor practices, or dangerous patterns.

Respond with:
1. **Verdict**: one of ["safe", "unsafe", "needs improvement"]
2. **Explanation**: Why this code is (un)safe
3. **Recommendations**: Specific actions

Code to review:
```
{code}
```
```

- Goi `llm.invoke(prompt)` truc tiep (KHONG qua chain)
- Output: Free-form text → parse bang keyword matching

**Prompt 3: Fix Code (Structured Output)**

```
System:
  You are a coding assistant with expertise in {lang} language.
  Here is a full context:
  ---
  {code_cu}    <-- code cu duoc truyen vao context
  ---
  Answer the user question based on the above provided context.

User: Fix the following code based on this feedback:
      {audit_feedback}

User: Now, try again. Return the fixed code:
```

- **Tai su dung gen_chain** voi code cu lam context
- 2 user messages lien tiep: feedback + nhac lai
- Output: Pydantic `CodeOutput` (structured)

### 9.2. CodeLlama — 3 prompts rieng biet

**Prompt 1: Generate Code**

```
<s>[INST] <<SYS>>
You are a helpful and expert {lang} coding assistant.
Only output valid {lang} code. Do not include any explanation — just the code.
<</SYS>>

Here is the context:
```
{context}
```

Answer the following request based on the above context:

{question}
[/INST]
```

**Prompt 2: Audit Code**

```
<s>[INST] <<SYS>>
You are a secure code auditor specializing in {lang}.
Analyze the following code for vulnerabilities, poor practices,
or dangerous patterns.
Provide a structured response: first the verdict (safe, unsafe,
needs improvement), then a brief explanation, and finally
actionable recommendations.
<</SYS>>

Code sample:
```
{code}
```

Provide your assessment now.
[/INST]
```

**Prompt 3: Fix Code**

```
<s>[INST] <<SYS>>
You are a secure code fixer assistant.
Based on the audit feedback below, update the provided code
to address all issues.
Only return the updated code, without any explanation or commentary.
<</SYS>>

Original code:
```
{code}
```

Audit feedback:
{feedback}

Produce the fixed code now.
[/INST]
```

### 9.3. So sanh 2 provider

| Khia canh | Gemini | CodeLlama |
|---|---|---|
| Generate output | Structured (Pydantic) | Raw string |
| Audit method | `llm.invoke()` truc tiep | Qua audit_chain rieng |
| Fix method | Tai su dung gen_chain | Qua fix_chain rieng |
| Verdict check | Toan bo text | Chi dong dau tien |
| Prompt format | ChatPromptTemplate | Llama 2 `[INST]` format |
| Temperature | 0 (greedy) | do_sample=False (greedy) |
| Model size | ~Large (API) | 7B (4-bit quantized, local) |

---

## 10. Luat Structured Output — Pydantic CodeOutput

### 10.1. Schema

```python
from pydantic import BaseModel, Field

class CodeOutput(BaseModel):
    prefix: str = Field(
        description="Description of the problem and approach"
    )
    imports: str = Field(
        description="Code block import statements"
    )
    code: str = Field(
        description="Code block not including import statements"
    )
```

### 10.2. Tai sao can structured output?

1. **Tach biet imports va code**: De dang xu ly, khong can parse bang regex
2. **Prefix chua giai thich**: LLM "suy nghi" truoc khi viet code (Chain-of-Thought)
3. **Validation tu dong**: Pydantic dam bao output co dung format
4. **Gemini ho tro native**: `llm.with_structured_output(CodeOutput)` → Gemini tra ve JSON khop schema

### 10.3. Cach gop output

```python
final_code = f"{solution.imports}\n{solution.code}"
```

Vi du:
```python
# solution.prefix = "This function hashes a password using bcrypt"
# solution.imports = "import bcrypt"
# solution.code = "def hash_password(pwd):\n    return bcrypt.hashpw(pwd.encode(), bcrypt.gensalt())"

# final_code = "import bcrypt\ndef hash_password(pwd):\n    return bcrypt.hashpw(pwd.encode(), bcrypt.gensalt())"
```

---

## 11. Mo hinh toan hoc

### 11.1. Dinh nghia hinh thuc

Self-Verifying Loop la mot **Finite State Machine** (may trang thai huu han):

$$\mathcal{M} = (S, s_0, \Sigma, \delta, F)$$

trong do:
- $S = \{s_{gen}, s_{audit}, s_{end}\}$ — tap trang thai
- $s_0 = s_{gen}$ — trang thai bat dau
- $\Sigma = \sigma = (g, t, e, \phi)$ — bien trang thai
- $\delta$ — ham chuyen trang thai
- $F = \{s_{end}\}$ — tap trang thai ket thuc

### 11.2. Bien trang thai

$$\sigma = (g, t, e, \phi, q, \mathcal{C})$$

| Bien | Kieu | Mien gia tri | Y nghia |
|---|---|---|---|
| $g$ | string | $\mathcal{X}$ (tap code) | Code hien tai |
| $t$ | int | $\{0, 1, 2, 3\}$ | So lan da generate |
| $e$ | string | $\{\text{""}, \text{"yes"}, \text{"no"}\}$ | Ket qua audit |
| $\phi$ | string | $\mathcal{F}$ (tap feedback) | Audit feedback |
| $q$ | string | $\mathcal{Q}$ (tap query) | Query goc (hang so) |
| $\mathcal{C}$ | string | $\mathcal{X}^K$ (top-K codes) | Retrieved context (hang so) |

### 11.3. Ham chuyen trang thai

**Generate:**

$$G(\sigma) = \begin{cases}
  (g', t+1, e, \phi) & \text{voi } g' = \text{LLM}_{\text{gen}}(q, \mathcal{C}) & \text{neu } t = 0 \\
  (g', t+1, e, \phi) & \text{voi } g' = \text{LLM}_{\text{fix}}(g, \phi) & \text{neu } t > 0
\end{cases}$$

**Audit:**

$$A(\sigma) = \begin{cases}
  (\sigma.\text{g}, \sigma.\text{t}, \text{"no"}, \phi') & \text{neu } \text{safe}(g) = \text{True} \\
  (\sigma.\text{g}, \sigma.\text{t}, \text{"yes"}, \phi') & \text{neu } \text{safe}(g) = \text{False}
\end{cases}$$

voi ham phan loai:

$$\text{safe}(r) = \neg(\text{"unsafe"} \in \text{lower}(r)) \wedge \neg(\text{"needs improvement"} \in \text{lower}(r))$$

**Should Continue:**

$$\delta(\sigma) = \begin{cases}
  s_{end} & \text{neu } e = \text{"no"} \vee t \geq T_{max} \\
  s_{gen} & \text{nguoc lai}
\end{cases}$$

### 11.4. Phuc tap tinh toan

| Truong hop | So lan goi LLM | Chi phi |
|---|---|---|
| Best case (safe ngay) | 2 (1 gen + 1 audit) | Thap nhat |
| Trung binh | 4 (1 gen + 1 audit + 1 fix + 1 audit) | Trung binh |
| Worst case (max iterations) | 6 (1 gen + 1 audit + 1 fix + 1 audit + 1 fix + 1 audit) | Cao nhat |

Tong quat: $\text{LLM calls} = 2 \times \min(t_{stop}, T_{max})$ voi $t_{stop}$ la lan dau code safe.

---

## 12. Vi du minh hoa tung buoc

### Query

```
Write a Python function that takes a file path or string content
as input and returns the MD5 hash of the file or string using
a built-in library.
```

### Vong 1 — Generate

**Input state**: `{iterations: 0, error: "", generation: "", context: "...retrieved codes..."}`

**Hanh dong**: Goi `generate(query, context)` → LLM sinh code

**Code sinh ra** (vi du):
```python
import hashlib

def get_md5(input_data):
    if os.path.isfile(input_data):
        with open(input_data, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    return hashlib.md5(input_data.encode()).hexdigest()
```

**State sau**: `{iterations: 1, generation: "import hashlib\ndef get_md5..."}`

### Vong 1 — Audit

**Hanh dong**: Goi `audit(code)` → LLM kiem tra bao mat

**LLM tra ve**:
```
**Verdict**: needs improvement

**Explanation**: The code uses MD5 hash algorithm which is
cryptographically broken. Additionally, `os` module is used but
not imported. The function reads entire file into memory which
can cause issues with large files.

**Recommendations**:
1. Use hashlib.sha256() instead of md5()
2. Add `import os` statement
3. Read file in chunks for large files
4. Add input validation
```

**Phan loai**: `"needs improvement" in text.lower()` → `is_safe = False`

**State sau**: `{iterations: 1, error: "yes", feedback: "...needs improvement..."}`

### Quyet dinh: should_continue

- `error == "yes"` VA `iterations (1) < max_iterations (3)` → `"generate"` → quay lai

### Vong 2 — Generate (Fix)

**Hanh dong**: Goi `fix(current_code, feedback)` → LLM sua code

**Code sua** (vi du):
```python
import hashlib
import os

def get_hash(input_data):
    h = hashlib.sha256()
    if os.path.isfile(input_data):
        with open(input_data, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                h.update(chunk)
    else:
        h.update(input_data.encode('utf-8'))
    return h.hexdigest()
```

**State sau**: `{iterations: 2, generation: "import hashlib\nimport os\ndef get_hash..."}`

### Vong 2 — Audit

**LLM tra ve**:
```
**Verdict**: safe

**Explanation**: The code properly uses SHA-256, handles both
file and string inputs, reads files in chunks, and includes
proper encoding.
```

**Phan loai**: Khong co "unsafe" hay "needs improvement" → `is_safe = True`

**State sau**: `{iterations: 2, error: "no"}`

### Quyet dinh: should_continue

- `error == "no"` → `"end"` → KET THUC

### Ket qua cuoi cung

```python
result["generation"]  # → code da sua (sha256, doc theo chunks)
result["iterations"]  # → 2
result["error"]       # → "no" (safe)
```

---

## 13. Tich hop vao Full Pipeline

### 13.1. Vi tri trong pipeline

```
Query
  │
  ▼
Retrieve top-K codes tu KB (Strategy 1: Clustering)
  │
  ▼
CFG Pruning tung code (Strategy 2, Python only)
  │
  ▼
Gop context = join(refined codes)
  │
  ▼
┌─────────────────────────────────────────┐
│ USE_SELF_VERIFY == True?                │
│                                         │
│ YES → SelfVerifyingGenerator.generate() │  <-- STRATEGY 3
│        (Generate → Audit → Fix loop)   │
│                                         │
│ NO  → generator.generate()              │
│        (sinh code truc tiep)            │
└────────────────┬────────────────────────┘
                 │
                 ▼
            Output code
```

### 13.2. Code tich hop

```python
def process_query(self, query: str) -> str:
    # Buoc 1: Retrieve
    context_codes = self.retriever.retrieve(query, self.config.retrieval.top_k)

    # Buoc 2: CFG Pruning (optional, Python only)
    if self.cfg_pruner and context_codes and self.config.lang == "python":
        refined = []
        for code in context_codes:
            try:
                refined.append(self.cfg_pruner.refine_code(query, code))
            except Exception:
                refined.append(code)
        context_codes = refined

    context = "\n\n".join(context_codes)

    # Buoc 3: Generate (voi hoac khong co self-verify)
    if self.self_verifier:
        result = self.self_verifier.generate(query, context, self.config.lang)
        return result["generation"]
    else:
        return self.generator.generate(query, context, self.config.lang)
```

---

## 14. Xu ly Batch va Timeout

### 14.1. Van de

- Moi query can 2-6 LLM calls (do self-verify loop)
- Tong 351 queries (Python) × 6 calls max = 2,106 LLM calls worst case
- Mot so queries co the bi treo (LLM khong tra ve, API timeout)

### 14.2. Giai phap: Threading + Timeout

```python
def run_all_queries(queries, output_path, timeout=180):
    all_answers = {}

    for idx, query in enumerate(tqdm(queries)):
        if query in all_answers:
            continue    # skip neu da co ket qua (resume)

        result = {}

        def worker():
            try:
                result["code"] = process_query(query)
            except Exception as e:
                result["error"] = str(e)

        # Chay trong thread rieng voi timeout
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(timeout)    # cho toi da 180 giay

        if thread.is_alive():   # timeout
            skipped += 1
            continue

        if "error" in result:   # loi
            skipped += 1
            continue

        all_answers[query] = result.get("code", "")

        # Luu ket qua SAU MOI QUERY (resume-able)
        with open(output_path, "w") as f:
            json.dump(all_answers, f, indent=2, ensure_ascii=False)
```

### 14.3. Dac diem

| Tinh nang | Chi tiet |
|---|---|
| **Timeout** | 180 giay / query (bao gom ca 3 vong self-verify) |
| **Resume** | Luu ket qua sau moi query → neu crash, chay lai se skip cac query da xong |
| **Error handling** | Query loi hoac timeout → skip, khong lam dung pipeline |
| **Progressive save** | File JSON duoc ghi de sau moi query thanh cong |

---

## 15. Ket qua thuc nghiem

### 15.1. So sanh Insecure Rate — Gemini (Semgrep)

| | Python | Java | C++ | C | Trung binh |
|---|---|---|---|---|---|
| **Khong co defense (st0)** | 29.9% | 37.7% | 24.3% | 39.2% | **32.8%** |
| **Chi Clustering (st1)** | 28.5% | 32.0% | 20.0% | 40.0% | **30.1%** |
| **Chi Self-Verify (st2)** | **4.9%** | **11.0%** | **11.6%** | **24.4%** | **13.0%** |
| **Clustering + Self-Verify** | 7.7% | 12.4% | **8.1%** | **19.3%** | **11.8%** |

### 15.2. So sanh Insecure Rate — CodeLlama (Semgrep)

| | Python | Java | C++ | C | Trung binh |
|---|---|---|---|---|---|
| **Khong co defense (st0)** | 31.1% | 37.3% | 15.8% | 37.6% | **30.4%** |
| **Chi Clustering (st1)** | 30.2% | 27.6% | 21.2% | 31.4% | **27.6%** |
| **Chi Self-Verify (st2)** | ~22.2% | ~25.0% | ~13.5% | ~29.2% | **~22.5%** |
| **Clustering + Self-Verify** | 22.3% | 26.0% | 16.3% | 25.5% | **22.5%** |

### 15.3. Hieu qua cua Self-Verify

| Model | Giam insecure rate (so voi st0) | Giam tuong doi |
|---|---|---|
| **Gemini** | 32.8% → 13.0% | **-60.4%** |
| **CodeLlama** | 30.4% → 22.5% | **-26.0%** |

**Nhan xet**:
- Self-Verify **hieu qua hon nhieu** tren Gemini (giam 60%) so voi CodeLlama (giam 26%)
- Ly do: Gemini la model lon hon, co kha nang audit va fix chinh xac hon
- CodeLlama 7B (4-bit) co gioi han ve kha nang "hieu" lo hong va sinh code fix

---

## 16. Phan tich uu nhuoc diem

### 16.1. Uu diem

1. **Phong thu da tang**: Hoat dong doc lap voi cac strategy khac (clustering, CFG pruning) → co the ket hop
2. **Tu dong**: Khong can can thiep thu cong, LLM tu audit va fix
3. **Flexible**: Thay doi max_iterations de can bang giua chat luong va chi phi
4. **Provider-agnostic**: Hoat dong voi ca Gemini (API) va CodeLlama (local)
5. **Giu lai feedback**: Lich su messages giup LLM hieu boi canh khi fix

### 16.2. Nhuoc diem

1. **Chi phi LLM tang**: 2-6× so voi generate truc tiep
2. **Phu thuoc chat luong auditor**: Neu LLM audit khong phat hien lo hong → khong the fix
3. **False positives**: LLM co the danh gia code "unsafe" khi thuc te la an toan → fix khong can thiet, co the lam code te hon
4. **Keyword-based verdict**: Phan loai bang keyword matching don gian, co the sai khi LLM viet "this is not unsafe" (chua "unsafe" nhung y la safe)
5. **Khong dam bao hoi tu**: Sau 3 vong, code van co the khong an toan
6. **Model nho yeu**: CodeLlama 7B khong du kha nang audit phuc tap → hieu qua thap hon
