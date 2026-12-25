"""Step 1: send one prompt to a local model through Ollama."""

import openai

MODEL = "phi:latest"

# Ollama offers an OpenAI-compatible API. It ignores the key, but the client needs one.
client = openai.OpenAI(base_url="http://localhost:11434/v1", api_key="nokeyneeded")


def main():
    try:
        response = client.chat.completions.create(
            model=MODEL,
            temperature=0.3,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Write Python code that generates messages."},
            ],
        )
    except openai.APIConnectionError:
        raise SystemExit("Can't reach Ollama. Start it and try again.")
    except openai.NotFoundError:
        raise SystemExit("The model is missing. Run: ollama pull phi")

    print(f"Response: {response.choices[0].message.content}")


if __name__ == "__main__":
    main()
