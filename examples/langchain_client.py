from langchain_openai import ChatOpenAI
from pydantic import SecretStr


def main() -> None:
    llm = ChatOpenAI(
        model="switchboard-auto",
        base_url="http://localhost:8000/v1",
        api_key=SecretStr("switchboard-local"),
        temperature=0.2,
    )

    prompts = [
        "What does DNS stand for?",
        "Could you explain what DNS stands for?",
        "Design a distributed rate limiter across 12 stateless nodes using Redis Lua scripts and analyze clock skew.",
    ]

    for prompt in prompts:
        reply = llm.invoke(prompt)
        print(f"Prompt: {prompt}")
        print(f"Model:  {reply.response_metadata.get('model_name')}")
        print(f"Reply:  {reply.content}\n")


if __name__ == "__main__":
    main()
