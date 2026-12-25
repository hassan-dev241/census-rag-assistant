import openai

client = openai.OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="nokeyneeded"  
)

response = client.chat.completions.create(
    model = "phi:latest",
    temperature=0.3,
    messages= [
        {"role" : "system", "content":"you are a helpful assistant"},
        {"role" : "user", "content": "write a code that generates messages"}
    ]
)

print(f'Response: {response.choices[0].message.content}')