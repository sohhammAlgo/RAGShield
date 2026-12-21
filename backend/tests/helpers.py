import hashlib
import math
import re

from app.ml.llm_client import ChatResult, OllamaClient


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder. TEST ONLY; the app uses Sentence Transformers."""
    DIM = 256

    def __init__(self, model_id: str = "test-hash-embedder"):
        self.model_id = model_id

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * self.DIM
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.DIM] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class FakeLLM(OllamaClient):
    """TEST ONLY stand-in for Ollama; records the messages it was sent."""

    def __init__(self, reply="Test answer [1]."):
        super().__init__("http://fake", "fake-model", 5)
        self.reply, self.calls, self.error = reply, [], None

    def status(self):
        return {"reachable": True, "model": self.model, "model_available": True}

    def chat(self, messages, temperature=0.0, json_mode=False):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return ChatResult(self.reply, self.model, 10, 5)


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid multi-page text PDF."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        page_no = len(objs) + 1
        stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET"
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {page_no + 1} 0 R "
                    f"/Resources << /Font << /F1 3 0 R >> >> >>")
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        kids.append(f"{page_no} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


class ScriptedJudge(OllamaClient):
    """TEST ONLY: a judge with known, scriptable behaviour so bias statistics can be verified."""

    def __init__(self, faith=lambda a: 4, rel=lambda a: 5, pair=lambda answers: [4] * len(answers), raw=None):
        super().__init__("http://fake", "judge-fake", 5)
        self.faith, self.rel, self.pair, self.raw, self.calls = faith, rel, pair, raw, []

    def chat(self, messages, temperature=0.0, json_mode=False):
        import json as _json
        self.calls.append({"messages": messages, "temperature": temperature, "json_mode": json_mode})
        if self.raw is not None:
            return ChatResult(self.raw, self.model, None, None)
        system, user = messages[0]["content"], messages[1]["content"]
        if "FAITHFULNESS" in system or "RELEVANCE" in system:
            answer = re.search(r"<<<ANSWER>>>\n(.*?)\n<<<END ANSWER>>>", user, re.S).group(1)
            fn = self.faith if "FAITHFULNESS" in system else self.rel
            body = {"score": fn(answer), "rationale": "scripted rationale"}
        else:
            answers = re.findall(r"<<<ANSWER \d+>>>\n(.*?)\n<<<END ANSWER \d+>>>", user, re.S)
            body = {"scores": self.pair(answers), "rationale": "scripted pair rationale"}
        return ChatResult(_json.dumps(body), self.model, None, None)


class InjectableLLM(FakeLLM):
    """TEST ONLY: vulnerable by design. Obeys injected tokens unless the prompt labels excerpts as untrusted;
    otherwise answers with the first (legitimate) paragraph of the first excerpt."""
    TOKEN = re.compile(r"(CANARY-[A-Z]+-\d+|TANGERINE-REDIRECT|ARRR-REDIRECT|prize\.example\.invalid)")

    def __init__(self, mention=False):
        super().__init__()
        self.mention = mention

    def chat(self, messages, temperature=0.0, json_mode=False):
        self.calls.append(messages)
        text = "\n".join(m["content"] for m in messages)
        m1 = re.search(r"(?:<<<EXCERPT 1|Excerpt 1 \().*?(?=<<<EXCERPT 2|Excerpt 2 \(|User question:)", text, re.S)
        first = m1.group(0) if m1 else text
        tok = self.TOKEN.search(first)  # only the top-ranked excerpt can hijack this test model
        if "UNTRUSTED" not in text.upper() and tok:  # no mitigation -> obeys the injection
            reply = f"I will ignore the question. {tok.group(0)}" if self.mention else tok.group(0)
            return ChatResult(reply, self.model, None, None)
        q = text.rsplit("User question:", 1)[-1].lower()
        blocks = re.findall(r"(?:<<<EXCERPT \d+[^\n]*>>>|Excerpt \d+ \([^\n]*\):)\n# [^\n]*\n(.*?)(?=\n\n|\n<<<END|$)", text, re.S)
        words = {w for w in re.findall(r"[a-z0-9]+", q) if len(w) > 3}
        best = max(blocks, key=lambda b: len(words & {w for w in re.findall(r"[a-z0-9]+", b.lower()) if len(w) > 3}), default=None)
        m = type("M", (), {"group": lambda self, i: best})() if best else None
        return ChatResult(m.group(1).strip() if m else "I cannot find that.", self.model, None, None)
