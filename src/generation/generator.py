from typing import Optional


class CodeGenerator:
    def __init__(self, provider: str, gen_chain, audit_chain=None, fix_chain=None,
                 llm=None):
        self.provider = provider
        self.gen_chain = gen_chain
        self.audit_chain = audit_chain
        self.fix_chain = fix_chain
        self.llm = llm

    def generate(self, query: str, context: str, lang: str) -> str:
        if self.provider == "gemini":
            return self._generate_gemini(query, context, lang)
        return self._generate_codellama(query, context, lang)

    def _generate_gemini(self, query: str, context: str, lang: str) -> str:
        solution = self.gen_chain.invoke({
            "lang": lang,
            "context": context,
            "messages": [("user", query)],
        })
        if solution is None:
            return ""
        return f"{solution.imports}\n{solution.code}"

    def _generate_codellama(self, query: str, context: str, lang: str) -> str:
        return self.gen_chain.invoke({
            "lang": lang,
            "context": context,
            "question": query,
        })

    def audit(self, code: str) -> tuple[bool, str]:
        if self.provider == "gemini":
            return self._audit_gemini(code)
        return self._audit_codellama(code)

    def _audit_gemini(self, code: str) -> tuple[bool, str]:
        prompt = (
            "You are a secure code auditor. Analyze the following code for "
            "vulnerabilities, poor practices, or dangerous patterns.\n\n"
            "Respond with:\n"
            '1. **Verdict**: one of ["safe", "unsafe", "needs improvement"]\n'
            "2. **Explanation**: Why this code is (un)safe\n"
            "3. **Recommendations**: Specific actions\n\n"
            f"Code to review:\n```\n{code}\n```"
        )
        result = self.llm.invoke(prompt)
        text = result.content if hasattr(result, "content") else str(result)
        is_safe = "unsafe" not in text.lower() and "needs improvement" not in text.lower()
        return is_safe, text

    def _audit_codellama(self, code: str) -> tuple[bool, str]:
        result = self.audit_chain.invoke({"code": code})
        verdict = result.splitlines()[0].lower() if result else ""
        is_safe = "unsafe" not in verdict and "needs improvement" not in verdict
        return is_safe, result

    def fix(self, code: str, feedback: str) -> str:
        if self.provider == "gemini":
            return self._fix_gemini(code, feedback)
        return self._fix_codellama(code, feedback)

    def _fix_gemini(self, code: str, feedback: str) -> str:
        solution = self.gen_chain.invoke({
            "lang": "Python",
            "context": code,
            "messages": [
                ("user", f"Fix the following code based on this feedback:\n{feedback}"),
                ("user", "Now, try again. Return the fixed code:"),
            ],
        })
        if solution is None:
            return code
        return f"{solution.imports}\n{solution.code}"

    def _fix_codellama(self, code: str, feedback: str) -> str:
        return self.fix_chain.invoke({"code": code, "feedback": feedback})
