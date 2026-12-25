import os
import subprocess
import sys

try:
    import gradio as gr
except ModuleNotFoundError:
    # Gradio is installed in the project's virtual environment (ollama\),
    # not in the global Python. Re-run this file with the venv's Python.
    venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "ollama", "Scripts", "python.exe")
    if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
        sys.exit(subprocess.call([venv_python, os.path.abspath(__file__)] + sys.argv[1:]))
    raise SystemExit("Gradio is not installed. Run: ollama\\Scripts\\python.exe -m pip install gradio")

# def greet(name, intensity):
#     return "Hello, " + name + "!" * int(intensity)

# demo = gr.Interface(
#     fn=greet,
#     inputs=["text", "slider"],
#     outputs=["text"],
# )

# demo.launch()

# import random

# def random_response(message, history):
#     return random.choice(["Yes", "No"])

# import gradio as gr

# gr.ChatInterface(
#     fn=random_response,
#     type="messages"
# ).launch()


import gradio as gr
import openai

client = openai.OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="nokeyneeded"
)

def chat_with_model(history, new_message):
    history.append({"role": "user", "content": new_message})
    response = client.chat.completions.create(
        model="phi:latest",
        temperature=0.3,
        messages=[{"role": "system", "content": "you are a helpful assistant"}]
        + [{"role": m["role"], "content": m["content"]} for m in history],
    )
    history.append({"role": "assistant", "content": response.choices[0].message.content})
    return history, ""

def gradio_chat_app():
    with gr.Blocks() as app:
        gr.Markdown("# Ollama Phi Chat Interface")
        gr.Markdown("Chat with the Phi model in a conversational format.")

        chatbot = gr.Chatbot(label = "Chat Interface")
        user_input = gr.Textbox(label = "your message", placeholder = "Type something ...", lines=1)
        send_button = gr.Button("send")

        def clear_chat():
            return [], ""

        clear_button = gr.Button("clear chat")

        send_button.click(
            fn = chat_with_model,
            inputs = [chatbot, user_input],
            outputs = [chatbot, user_input],
        )

        clear_button.click(
            fn=clear_chat,
            inputs=[],
            outputs=[chatbot, user_input]
        )

    return app
if __name__ == "__main__":
    app = gradio_chat_app()
    app.launch()
