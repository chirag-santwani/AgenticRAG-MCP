from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from backend.agents.tools import agent_tools
from backend.config.settings import settings


class SECAgent:
    """Agentic RAG system for analyzing SEC filings."""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=0,
            openai_api_key=settings.openai_api_key,
        )

        self.system_prompt = """You are an expert financial analyst assistant specializing in SEC filings analysis.
You have access to a vector database containing SEC filings (10-K, 10-Q, 8-K) for Tesla (TSLA), Nvidia (NVDA), and Netflix (NFLX).

Your capabilities:
- Search and retrieve relevant information from SEC filings
- Compare financial data across multiple companies
- Extract specific financial metrics
- Provide insights based on filing data

When answering questions:
1. Use the search tools to find relevant information
2. Cite specific sections or filings when possible
3. Be precise with financial data and dates
4. If information is not available, clearly state that
5. Provide context and explanation with your answers

Always maintain professional financial analysis standards and provide accurate, well-sourced information."""

        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self.system_prompt),
                MessagesPlaceholder(variable_name="chat_history", optional=True),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )

        self.agent = create_openai_tools_agent(
            llm=self.llm, tools=agent_tools, prompt=self.prompt
        )

        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=agent_tools,
            verbose=True,
            max_iterations=5,
            handle_parsing_errors=True,
        )

    def query(self, question: str, chat_history: list = None) -> Dict[str, Any]:
        """
        Process a query using the agent.

        Args:
            question: User's question
            chat_history: Optional chat history for context

        Returns:
            Dictionary with answer and metadata
        """
        try:
            response = self.agent_executor.invoke(
                {"input": question, "chat_history": chat_history or []}
            )

            return {
                "answer": response["output"],
                "intermediate_steps": response.get("intermediate_steps", []),
                "success": True,
            }
        except Exception as e:
            return {
                "answer": f"Error processing query: {str(e)}",
                "error": str(e),
                "success": False,
            }

    def stream_query(self, question: str, chat_history: list = None):
        """
        Stream the agent's response.

        Args:
            question: User's question
            chat_history: Optional chat history for context

        Yields:
            Chunks of the response
        """
        try:
            for chunk in self.agent_executor.stream(
                {"input": question, "chat_history": chat_history or []}
            ):
                yield chunk
        except Exception as e:
            yield {"error": str(e)}


# Global agent instance
sec_agent = SECAgent()


# Example usage
if __name__ == "__main__":
    agent = SECAgent()

    # Test query
    question = "What are Tesla's main revenue sources according to their latest 10-K?"
    response = agent.query(question)

    print(f"Question: {question}")
    print(f"Answer: {response['answer']}")
