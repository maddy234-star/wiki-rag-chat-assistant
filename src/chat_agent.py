"""
chat_agent.py

A ReAct (Reason + Act) agent that answers questions using a Wikipedia page,
served through a Gradio chat UI.

ReAct loop:
    Thought      -> the model reasons about what to do next
    Action       -> the model picks a tool (here: search_wiki)
    Action Input -> the model provides the tool argument (a search query)
    Observation  -> our code runs the tool and returns the passages
    ... repeat ...
    Final Answer -> the model answers the user using the observations

The stop sequence "Observation:" makes Claude pause after each action, so the
model cannot invent tool results. Our code supplies the real Observation.

Run:
    python chat_agent.py
Then open the printed local URL in your browser.
"""

from __future__ import annotations

import os
import re

import anthropic
import gradio as gr
from openai import OpenAI

from index_wikipages import WikiIndex, format_results
from utils import get_api_key, get_llm_provider, get_model

# utils loads .env on import, so these read values from the .env file too.
WIKI_TITLE = os.environ.get("WIKI_TITLE", "Artificial intelligence")
TOP_K = 4          # passages returned per search
MAX_STEPS = 6      # maximum Thought/Action cycles per question
MAX_TOKENS = 1000  # tokens per model call

ACTION_RE = re.compile(r"^Action:\s*(.+)$", re.MULTILINE)
ACTION_INPUT_RE = re.compile(r"^Action Input:\s*(.+)$", re.MULTILINE)
FINAL_ANSWER_RE = re.compile(r"Final Answer:\s*(.+)", re.DOTALL)

SYSTEM_PROMPT_TEMPLATE = """You are a research assistant that answers questions using the Wikipedia article "{title}".

You work in a loop of Thought, Action, Action Input, and Observation.

Available tools:
- search_wiki: searches the article and returns the most relevant passages.
  Action Input is a short search query (a few keywords or a short phrase).

Format rules:
- To use a tool, reply with exactly these lines and then stop:
Thought: <what you know so far and what you need next>
Action: search_wiki
Action Input: <search query>

- After you receive an Observation, think about whether it answers the question.
  If it does not, search again with a different query.
- When you can answer, reply with:
Thought: <brief reasoning based on the observations>
Final Answer: <a clear answer for the user>

Rules:
- Base every fact on the Observations. Do not use outside knowledge for facts about the article.
- If the article does not contain the answer after reasonable searching, say so in the Final Answer.
- Never write an Observation yourself. Stop after Action Input and wait for the result.
- Keep the Final Answer concise and mention the section names you relied on when helpful.
"""


class WikiReActAgent:
    """Runs a ReAct loop over one indexed Wikipedia page."""

    def __init__(self, index: WikiIndex, client, model: str, provider: str):
        self.index = index
        self.client = client
        self.model = model
        self.provider = provider
        self.system_prompt = SYSTEM_PROMPT_TEMPLATE.format(title=index.page_title)

    def _search_wiki(self, query: str) -> str:
        results = self.index.search(query, top_k=TOP_K)
        return format_results(results)

    def _run_tool(self, tool_name: str, tool_input: str) -> str:
        if tool_name == "search_wiki":
            return self._search_wiki(tool_input)
        return f"Unknown tool '{tool_name}'. The only available tool is search_wiki."

    def _generate(self, messages: list[dict]) -> str:
        if self.provider == "anthropic":
            response = self.client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=self.system_prompt,
                messages=messages,
                stop_sequences=["Observation:"],
            )
            return "".join(
                block.text for block in response.content if block.type == "text"
            )

        openai_messages = [{"role": "system", "content": self.system_prompt}, *messages]
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=MAX_TOKENS,
            messages=openai_messages,
            stop=["Observation:"],
        )
        return response.choices[0].message.content or ""

    def answer(self, question: str, conversation_context: str = "") -> str:
        """Answer a question with the ReAct loop and return the final text."""
        content = question
        if conversation_context:
            content = (
                f"Previous conversation:\n{conversation_context}\n\n"
                f"Current question: {question}"
            )
        messages = [{"role": "user", "content": content}]

        for _step in range(MAX_STEPS):
            text = self._generate(messages)
            text = text.split("Observation:")[0].strip() or "Thought: I need more information."

            final = FINAL_ANSWER_RE.search(text)
            if final:
                return final.group(1).strip()

            action = ACTION_RE.search(text)
            action_input = ACTION_INPUT_RE.search(text)
            if action and action_input:
                observation = self._run_tool(
                    action.group(1).strip(), action_input.group(1).strip()
                )
            else:
                observation = (
                    "Format error. Reply with Thought, Action, and Action Input, "
                    "or with Thought and Final Answer."
                )

            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        return (
            "I could not reach a confident answer within the step limit. "
            "Please try rephrasing your question."
        )


def _format_history(history: list, max_turns: int = 4) -> str:
    """Turn Gradio chat history into plain text for the prompt."""
    lines = []
    for turn in history[-max_turns * 2 :]:
        if isinstance(turn, dict):
            role = turn.get("role", "user")
            content = str(turn.get("content", ""))
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def build_chat_app(agent: WikiReActAgent) -> gr.ChatInterface:
    """Create the Gradio chat interface wired to the agent."""

    def respond(message: str, history: list) -> str:
        return agent.answer(message, _format_history(history))

    return gr.ChatInterface(
        fn=respond,
        title=f"Wikipedia Assistant: {agent.index.page_title}",
        description=(
            "Ask a question. The assistant searches the Wikipedia article, "
            "reasons over the passages it finds, and answers."
        ),
        examples=[
            "Give me an overview of this topic.",
            "What are the key milestones in its history?",
        ],
    )


def main() -> None:
    provider = get_llm_provider()
    api_key = get_api_key()
    model = get_model()

    if provider == "anthropic":
        client = anthropic.Anthropic(api_key=api_key)
    else:
        client = OpenAI(api_key=api_key)

    print(f"Using {provider} model: {model}")
    print(f"Indexing Wikipedia page: {WIKI_TITLE}")
    index = WikiIndex.from_wikipedia(WIKI_TITLE)
    print(f"Indexed {len(index.chunks)} chunks from '{index.page_title}'.")

    agent = WikiReActAgent(index, client, model, provider)
    build_chat_app(agent).launch()


if __name__ == "__main__":
    main()