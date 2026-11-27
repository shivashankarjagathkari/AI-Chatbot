import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "microsoft/DialoGPT-small"

st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")
st.title("🤖 AI Chatbot")
st.caption("A conversational chatbot powered by Microsoft's DialoGPT-small model.")

@st.cache_resource(show_spinner="Loading the AI model. This may take a few minutes the first time...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model

try:
    tokenizer, model = load_model()
except Exception as exc:
    st.error("The chatbot model could not be loaded. Check the deployment logs and internet/model access.")
    st.exception(exc)
    st.stop()

if "chat_history_ids" not in st.session_state:
    st.session_state.chat_history_ids = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("Chat controls")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.chat_history_ids = None
        st.session_state.messages = []
        st.rerun()
    st.caption("Model: microsoft/DialoGPT-small")
    st.caption("The first response may take longer while the model initializes.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_text = st.chat_input("Type your message...")
if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                new_input_ids = tokenizer.encode(
                    user_text + tokenizer.eos_token,
                    return_tensors="pt"
                )
                if st.session_state.chat_history_ids is not None:
                    bot_input_ids = torch.cat(
                        [st.session_state.chat_history_ids, new_input_ids],
                        dim=-1
                    )
                else:
                    bot_input_ids = new_input_ids

                # Keep the context window bounded for longer conversations.
                bot_input_ids = bot_input_ids[:, -900:]

                with torch.no_grad():
                    output_ids = model.generate(
                        bot_input_ids,
                        max_new_tokens=100,
                        pad_token_id=tokenizer.eos_token_id,
                        do_sample=True,
                        top_k=50,
                        top_p=0.95,
                        temperature=0.75
                    )

                answer = tokenizer.decode(
                    output_ids[:, bot_input_ids.shape[-1]:][0],
                    skip_special_tokens=True
                ).strip()

                if not answer:
                    answer = "I couldn't generate a response. Please try asking in a different way."

                st.session_state.chat_history_ids = output_ids
                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )
            except Exception as exc:
                st.error(f"Sorry, an error occurred while generating a response: {exc}")
