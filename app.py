import streamlit as st
import torch, re
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "khaled-rahma21/qwen2.5-0.5b-pubmedqa-grpo"

SYSTEM = ("You are a biomedical expert. Read the context and answer the question. "
          "Write one short sentence of reasoning, then the final answer exactly as "
          "<answer>yes</answer>, <answer>no</answer> or <answer>maybe</answer>.")

@st.cache_resource
def load():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    return tok, model.eval()

st.set_page_config(page_title="PubMedQA GRPO", page_icon="🩺")
st.title("🩺 PubMedQA – yes / no / maybe")
st.caption("Qwen2.5-0.5B fine-tuned with GRPO (reinforcement learning). Not medical advice.")

question = st.text_input("Medical question")
context = st.text_area("Context (abstract / paper excerpt)", height=200)

if st.button("Answer", type="primary"):
    if not question or not context:
        st.warning("Please fill in both the question and the context.")
    else:
        tok, model = load()
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Context: {context[:3000]}\n\nQuestion: {question}"}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt")
        with st.spinner("Thinking..."), torch.no_grad():
            out = model.generate(**enc, max_new_tokens=64, do_sample=False)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

        m = re.findall(r"<answer>\s*(yes|no|maybe)\s*</answer>", text.lower())
        answer = m[-1] if m else None
        reasoning = re.sub(r"<answer>.*?</answer>", "", text, flags=re.S | re.I)
        reasoning = re.sub(r"^\s*Reasoning:\s*", "", reasoning.strip(), flags=re.I)

        if answer == "yes":
            st.success("✅ Answer: YES")
        elif answer == "no":
            st.error("❌ Answer: NO")
        elif answer == "maybe":
            st.warning("🤔 Answer: MAYBE")
        else:
            st.info("No clear answer was produced.")

        st.markdown("**Model reasoning:**")
        st.write(reasoning)
        with st.expander("Raw model output"):
            st.code(text)