from ollama import chat

model_name = "llama3.2:1b"

messages = [
    {"role": "system", "content": "You are a concise helpful assistant."},
]

print(f"Chatting with {model_name} (Ollama). Type 'quit' or 'exit' to stop.")

while True:
    user_input = input("\nYou: ").strip()
    if user_input in ("quit", "exit", "q"):
        break

    messages.append({"role": "user", "content": user_input})

    response = chat(
        model=model_name,
        messages=messages,
        options={
            "temperature": 0.7,
            "top_p": 0.9,
            "num_predict": 256,
        },
    )

    assistant_reply = response["message"]["content"]
    print(f"\nAssistant: {assistant_reply}\n")

    messages.append({"role": "assistant", "content": assistant_reply})