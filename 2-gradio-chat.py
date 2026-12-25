"""Step 2: chat with a local model in the browser."""

import gradio as gr
import openai

MODEL = "phi:latest"
SYSTEM_MESSAGE = {"role": "system", "content": "You are a helpful assistant."}

client = openai.OpenAI(base_url="http://localhost:11434/v1", api_key="nokeyneeded")


def chat_with_model(history, new_message):
    """Add the user's message and the model's reply to the conversation."""
    if not new_message.strip():
        return history, ""

    history = history + [{"role": "user", "content": new_message}]
    messages = [{"role": m["role"], "content": m["content"]} for m in history]
    try:
        response = client.chat.completions.create(
            model=MODEL,
            temperature=0.3,
            messages=[SYSTEM_MESSAGE] + messages,
        )
    except openai.APIConnectionError:
        raise gr.Error("Can't reach Ollama. Start it and try again.")
    except openai.NotFoundError:
        raise gr.Error("The model is missing. Run: ollama pull phi")

    reply = response.choices[0].message.content
    return history + [{"role": "assistant", "content": reply}], ""


def build_app():
    with gr.Blocks(title="Phi Chat") as app:
        gr.Markdown("# Phi Chat\nChat with a model that runs on your own computer.")
        chatbot = gr.Chatbot(label="Conversation")
        user_input = gr.Textbox(label="Your message", placeholder="Type something ...")
        with gr.Row():
            send_button = gr.Button("Send", variant="primary")
            clear_button = gr.Button("Clear chat")

        # Both the button and the Enter key send the message
        gr.on(
            triggers=[send_button.click, user_input.submit],
            fn=chat_with_model,
            inputs=[chatbot, user_input],
            outputs=[chatbot, user_input],
        )
        clear_button.click(fn=lambda: ([], ""), outputs=[chatbot, user_input])
    return app


if __name__ == "__main__":
    build_app().launch()
