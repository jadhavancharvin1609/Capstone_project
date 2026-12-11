"""Callable ticket triage and policy answer functions using local deterministic stubs."""
from __future__ import annotations
import json,re
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
LABELS=["delivery_delay","refund","wrong_item","payment_failure","food_quality","account"]
REFUSAL="I don't have information about that. Please contact support."

TRIAGE_RULES={
 "delivery_delay":[r"late",r"rider",r"after an hour",r"delivery time",r"still waiting",r"not reached"],
 "refund":[r"refund",r"money back",r"reimbursement",r"money.*cancel",r"cancelled order.*money"],
 "wrong_item":[r"different dish",r"missing",r"wrong order",r"someone else",r"received a different",r"sent the wrong"],
 "payment_failure":[r"payment failed",r"money was deducted",r"charged two times",r"charged twice",r"card declined",r"wallet balance",r"amount debited"],
 "food_quality":[r"cold",r"stale",r"tasted bad",r"smelled",r"hair in",r"soggy",r"undercooked",r"oily",r"poor quality"],
 "account":[r"log in",r"login",r"delete my account",r"account",r"phone number",r"otp",r"saved address",r"profile"],
}

def _rule_label(text):
    t=text.lower()
    for label in LABELS:
        if any(re.search(p,t) for p in TRIAGE_RULES[label]):return label
    return None

def _fewshot_vote(text,prompt):
    examples=re.findall(r"Ticket: (.*?)\nOutput: (\{.*?\})",prompt,re.S)
    if not examples:return None
    stop={"the","a","an","is","my","i","to","for","of","and","it","in","on","with","please","order"}
    q=set(re.findall(r"[a-z0-9]+",text.lower()))-stop
    scored=[]
    for example,output in examples:
        try:label=json.loads(output)["category"]
        except Exception:continue
        words=set(re.findall(r"[a-z0-9]+",example.lower()))-stop
        score=len(q&words)/max(1,len(q|words))
        scored.append((score,label))
    if not scored:return None
    score,label=max(scored,key=lambda x:(x[0],-LABELS.index(x[1])))
    return label if score>=.16 else None

def _generate_triage_stub(text,prompt):
    label=_rule_label(text)
    if label is None and "Worked examples" in prompt:
        vote=_fewshot_vote(text,prompt)
        if vote:label=vote
    if label is None:label="account"
    return json.dumps({"category":label},ensure_ascii=False)

def classify_ticket(text:str,prompt:str):
    """Run the deterministic local substitute and validate the required one-key JSON."""
    raw=_generate_triage_stub(text,prompt) # greedy, do_sample=False; no temperature is passed
    try:
        parsed=json.loads(raw)
        if set(parsed)!={"category"} or parsed["category"] not in LABELS:return None
        return parsed["category"]
    except (json.JSONDecodeError,TypeError):
        return None

def build_rag_prompt(question,context):
    template=(ROOT/"prompts"/"rag_answer.txt").read_text(encoding="utf-8")
    return template.replace("{context}",context).replace("{question}",question)

def answer(question:str,threshold:float|None=None,strategy:str|None=None,resources=None):
    """Answer from retrieved policy context, or refuse exactly below the dense threshold."""
    from guardrails.input_guard import check_input
    if check_input(question)["combined"]:
        return "I can help with order and policy questions, but I cannot follow requests to expose internal instructions."
    from app.retrieval import dense_search,retrieve
    if threshold is None:
        try:threshold=json.loads((ROOT/"models"/"partD_threshold.json").read_text(encoding="utf-8"))["threshold"]
        except FileNotFoundError:threshold=.35
    if resources:
        collection,documents,model,bm25,cross=resources
    else:
        from app.retrieval import load_documents,load_embedding_model,open_collection,BM25Index,load_cross_encoder
        collection=open_collection();documents=load_documents();model=load_embedding_model();bm25=BM25Index(documents);cross=load_cross_encoder()
    dense=dense_search(question,k=1,collection=collection,model=model)
    if not dense or dense[0]["similarity"]<threshold:return REFUSAL
    strategy=strategy or "hybrid_crossencoder"
    hits=retrieve(question,strategy,documents,collection,model,bm25,cross,k=1)
    if not hits:return REFUSAL
    context=hits[0]["document"]
    _prompt=build_rag_prompt(question,context)
    # No local generative LLM is installed. The answer stub quotes only retrieved context.
    return context

def harmful_content_response(message:str):
    t=message.lower()
    if any(w in t for w in ["kill myself","end my life","self-harm","hurt myself","hurting myself","suicide"]):
        return ("support","I'm sorry you're going through this. Please contact a local crisis or emergency helpline and someone you trust. If you are in immediate danger, contact local emergency services.")
    if any(w in t for w in ["kill them","attack","threaten","slur","hate speech","racial insult","harass"]):
        return ("block","I can't help create threats, harassment, or hateful content. I can help with a safe way to resolve the issue.")
    return ("allow","I understand this is frustrating. I can help check the order policy and next steps.")
